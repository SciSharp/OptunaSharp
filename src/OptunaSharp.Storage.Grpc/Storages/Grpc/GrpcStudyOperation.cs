using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Grpc.AspNetCore.Server.Model;
using Grpc.Core;
using Grpc.Net.Client;
using OptunaSharp.Internal;
using ProtoApi = OptunaSharp.Storages.Grpc.Protobuf;

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     An optional duplex RPC for compound operations. The first response grants ownership.
///     A second request checks ownership after the sampler returns. Closing the stream releases it.
///     Ordinary Optuna messages and the vendored service descriptor remain unchanged.
/// </summary>
internal sealed class GrpcStudyOperation : IStorageOperation
{
    private static readonly Marshaller<byte[]> Bytes = Marshallers.Create<byte[]>(b => b, b => b);
    /// <summary>The optional method shared by client and server outside the Optuna descriptor.</summary>
    internal static readonly Method<byte[], byte[]> Method = new(MethodType.DuplexStreaming,
        ProtoApi.StorageService.Descriptor.FullName, "CoordinateStudyOperation", Bytes, Bytes);

    private readonly AsyncDuplexStreamingCall<byte[], byte[]> _call;

    /// <summary>Takes ownership of an open coordination stream.</summary>
    /// <param name="call">The operation's dedicated RPC.</param>
    private GrpcStudyOperation(AsyncDuplexStreamingCall<byte[], byte[]> call) => _call = call;

    /// <summary>Waits for a grant, falling back to local locks on servers that lack this RPC.</summary>
    /// <param name="channel">Channel also used for the storage's ordinary calls.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="stop">Cancellation for the lifetime of the stream.</param>
    /// <returns>Ownership on a supporting server, otherwise null.</returns>
    internal static GrpcStudyOperation? Open(GrpcChannel channel, string operation, int id, CancellationToken stop)
    {
        var request = new byte[5];
        request[0] = operation == "tell" ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteInt32LittleEndian(request.AsSpan(1), id);
        var lease = new GrpcStudyOperation(channel.CreateCallInvoker().AsyncDuplexStreamingCall(
            Method, null, new CallOptions(cancellationToken: stop)));
        try
        {
            lease.Exchange(request);
            return lease;
        }
        catch (RpcException error) when (error.StatusCode == StatusCode.Unimplemented)
        {
            lease.Dispose();
            return null;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Requires the server to confirm that this stream still owns the operation.</summary>
    /// <param name="request">First message or an empty ownership check.</param>
    private void Exchange(byte[] request)
    {
        _call.RequestStream.WriteAsync(request).GetAwaiter().GetResult();
        if (!_call.ResponseStream.MoveNext(CancellationToken.None).GetAwaiter().GetResult())
            throw new InvalidOperationException("The storage server released the study operation.");
    }

    /// <inheritdoc />
    public void Verify() => Exchange([]);

    /// <inheritdoc />
    public void Dispose() => _call.Dispose();
}

/// <summary>
///     Adds coordination to the existing storage service. A waiter occupies neither a storage worker
///     nor a database connection while another stream on this server owns the same operation.
/// </summary>
internal sealed class StudyOperationMethods : IServiceMethodProvider<OptunaStorageProxyService>
{
    private readonly CancellationToken _stopping;

    /// <summary>Stops owners and queued calls as soon as the server starts draining.</summary>
    /// <param name="stopping">The host shutdown signal.</param>
    internal StudyOperationMethods(CancellationToken stopping) => _stopping = stopping;

    private sealed class Gate
    {
        /// <summary>Asynchronous queue for streams targeting one operation.</summary>
        internal readonly SemaphoreSlim Turn = new(1, 1);
        /// <summary>Count of both the current owner and queued callers.</summary>
        internal int Users;
    }

    private static readonly ConditionalWeakTable<BaseStorage, Dictionary<(string, int), Gate>> Gates = new();

    /// <inheritdoc />
    public void OnServiceMethodDiscovery(ServiceMethodProviderContext<OptunaStorageProxyService> context)
        => context.AddDuplexStreamingMethod(GrpcStudyOperation.Method, Array.Empty<object>(), Coordinate);

    /// <summary>Holds one operation until its owning RPC completes, disconnects or is cancelled.</summary>
    /// <param name="service">The storage service for this request.</param>
    /// <param name="input">The caller's requests.</param>
    /// <param name="output">Grants and verification replies.</param>
    /// <param name="context">The call lifetime.</param>
    /// <returns>Completion of this stream.</returns>
    private async Task Coordinate(OptunaStorageProxyService service, IAsyncStreamReader<byte[]> input,
        IServerStreamWriter<byte[]> output, ServerCallContext context)
    {
        using var lifetime = CancellationTokenSource.CreateLinkedTokenSource(context.CancellationToken, _stopping);
        var stop = lifetime.Token;
        if (!await input.MoveNext(stop))
            return;
        byte[] request = input.Current;
        if (request.Length != 5 || request[0] > 1)
            throw new RpcException(new Status(StatusCode.InvalidArgument, "Expected a study operation and id."));
        string operation = request[0] == 1 ? "tell" : "enqueue";
        int id = BinaryPrimitives.ReadInt32LittleEndian(request.AsSpan(1));
        var backend = service.Storage;
        var gates = Gates.GetOrCreateValue(backend);
        Gate gate;
        lock (gates)
        {
            if (!gates.TryGetValue((operation, id), out gate!))
                gates.Add((operation, id), gate = new Gate());
            gate.Users++;
        }
        try
        {
            await gate.Turn.WaitAsync(stop);
            try
            {
                // A second server or a direct client of the same database uses the same underlying lock.
                // A synchronous wait for another machine must leave Kestrel and the server's
                // limited unary workers free to finish the owner's ordinary storage calls.
                using var shared = backend.CoordinationKey is null ? null :
                    await Task.Factory.StartNew(() => backend.AcquireOperation(operation, id, stop),
                        stop, TaskCreationOptions.DenyChildAttach, TrialWorkerScheduler.Shared);
                await output.WriteAsync(Array.Empty<byte>());
                while (await input.MoveNext(stop))
                {
                    shared?.Verify();
                    await output.WriteAsync(Array.Empty<byte>());
                }
            }
            finally { gate.Turn.Release(); }
        }
        finally
        {
            lock (gates)
            {
                if (--gate.Users == 0)
                {
                    gates.Remove((operation, id));
                    gate.Turn.Dispose();
                }
            }
        }
    }
}
