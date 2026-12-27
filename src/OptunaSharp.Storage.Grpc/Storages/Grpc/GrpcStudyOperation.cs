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
///     A renewed stream protects long callbacks and its grant identifies the final write.
///     Closing or expiring the stream releases it after any admitted write completes.
///     Ordinary Optuna messages and the vendored service descriptor remain unchanged.
/// </summary>
internal sealed class GrpcStudyOperation : IStorageOperation
{
    private static readonly Marshaller<byte[]> Bytes = Marshallers.Create<byte[]>(b => b, b => b);
    /// <summary>The optional method shared by client and server outside the Optuna descriptor.</summary>
    internal static readonly Method<byte[], byte[]> Method = new(MethodType.DuplexStreaming,
        ProtoApi.StorageService.Descriptor.FullName, "CoordinateStudyOperation", Bytes, Bytes);

    /// <summary>Header associating a final unary write with the stream that granted ownership.</summary>
    internal const string GrantHeader = "optunasharp-study-operation";
    private readonly GrpcStorageProxy _owner;
    private readonly string _operation;
    private readonly int _id;
    private readonly AsyncDuplexStreamingCall<byte[], byte[]> _call;
    private readonly string? _grant;
    private readonly OperationHeartbeat? _heartbeat;

    /// <summary>Takes ownership of an open coordination stream.</summary>
    /// <param name="owner">The originating client.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="call">The operation's dedicated RPC.</param>
    /// <param name="grant">Server-issued token, empty on a server supporting only stream checks.</param>
    private GrpcStudyOperation(GrpcStorageProxy owner, string operation, int id,
        AsyncDuplexStreamingCall<byte[], byte[]> call, byte[] grant)
    {
        _owner = owner;
        _operation = operation;
        _id = id;
        _call = call;
        if (grant.Length > 0)
        {
            _grant = Convert.ToHexString(grant);
            _heartbeat = new OperationHeartbeat(Ping);
        }
    }

    /// <summary>Waits for a grant, falling back to local locks on servers that lack this RPC.</summary>
    /// <param name="owner">The client whose writes use this grant.</param>
    /// <param name="channel">Channel also used for the storage's ordinary calls.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="stop">Cancellation for the lifetime of the stream.</param>
    /// <returns>Ownership on a supporting server, otherwise null.</returns>
    internal static GrpcStudyOperation? Open(GrpcStorageProxy owner, GrpcChannel channel, string operation, int id, CancellationToken stop)
    {
        var request = new byte[5];
        request[0] = operation == "tell" ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteInt32LittleEndian(request.AsSpan(1), id);
        var headers = new Metadata { { GrantHeader, "1" } };
        var call = channel.CreateCallInvoker().AsyncDuplexStreamingCall(
            Method, null, new CallOptions(headers, cancellationToken: stop));
        try
        {
            RequestGrant(call, request, stop);
            return new GrpcStudyOperation(owner, operation, id, call, call.ResponseStream.Current);
        }
        catch (RpcException error) when (error.StatusCode == StatusCode.Unimplemented)
        {
            call.Dispose();
            return null;
        }
        catch
        {
            call.Dispose();
            throw;
        }
    }

    /// <summary>Reads the grant or the authoritative status of the coordination RPC.</summary>
    /// <param name="call">The newly opened stream.</param>
    /// <param name="request">The operation and identifier.</param>
    /// <param name="stop">Cancellation of the original caller.</param>
    /// <exception cref="InvalidOperationException">The response ended without an operation grant.</exception>
    internal static void RequestGrant(AsyncDuplexStreamingCall<byte[], byte[]> call, byte[] request, CancellationToken stop)
    {
        try
        {
            call.RequestStream.WriteAsync(request).GetAwaiter().GetResult();
        }
        catch (Exception error) when (!stop.IsCancellationRequested &&
            error is RpcException { StatusCode: StatusCode.Cancelled } or OperationCanceledException)
        {
            // A server may already have rejected the method from the request headers.
            // Its final status distinguishes a legacy server from an outage. Never
            // downgrade on a cancelled send alone or wait indefinitely for a reply.
            using var reply = CancellationTokenSource.CreateLinkedTokenSource(stop);
            reply.CancelAfter(TimeSpan.FromSeconds(OperationHeartbeat.ReplySeconds));
            call.ResponseStream.MoveNext(reply.Token).GetAwaiter().GetResult();
            throw;
        }
        if (!call.ResponseStream.MoveNext(stop).GetAwaiter().GetResult())
            throw new InvalidOperationException("The storage server closed the stream before granting ownership.");
    }

    /// <summary>Attaches a grant only to the matching operation. Retries carry the original grant.</summary>
    /// <param name="owner">Client issuing the write.</param>
    /// <param name="operation">The guarded request type.</param>
    /// <param name="id">The request's storage identifier.</param>
    /// <param name="headers">Headers reused for all attempts of this call.</param>
    internal void Attach(GrpcStorageProxy owner, string operation, int id, Metadata headers)
    {
        if (_grant is not null && _owner == owner && _operation == operation && _id == id)
            headers.Add(GrantHeader, _grant);
    }

    /// <summary>Exchanges a liveness message. Silence in either direction must stop the next renewal.</summary>
    /// <param name="stop">The round-trip deadline.</param>
    /// <returns>Completion after a response from the original server.</returns>
    /// <exception cref="InvalidOperationException">The server ended the stream.</exception>
    private async Task Ping(CancellationToken stop)
    {
        using var cancel = stop.Register(static state => ((IDisposable)state!).Dispose(), _call);
        await _call.RequestStream.WriteAsync([]).ConfigureAwait(false);
        if (!await _call.ResponseStream.MoveNext(stop).ConfigureAwait(false))
            throw new InvalidOperationException("The storage server released the study operation.");
    }

    /// <inheritdoc />
    public void Verify()
    {
        if (_heartbeat is null)
            Ping(CancellationToken.None).GetAwaiter().GetResult();
        else
            _heartbeat.Check(Confirm);
    }

    /// <summary>Requires a fresh reply after the sampler, even on a short call that needed no renewal.</summary>
    private void Confirm()
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(OperationHeartbeat.ReplySeconds));
        Ping(timeout.Token).GetAwaiter().GetResult();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _call.Dispose();
        _heartbeat?.Dispose();
    }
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
        /// <summary>The current grant. Null while changing owners or using the legacy protocol.</summary>
        internal string? Token;
        /// <summary>The backend's lock for this grant.</summary>
        internal IStorageOperation? Shared;
        /// <summary>Signals when a pending mutation has left the storage, including on failure.</summary>
        internal TaskCompletionSource? Writing;
    }

    private static readonly ConditionalWeakTable<BaseStorage, Dictionary<(string, int), Gate>> Gates = new();

    /// <inheritdoc />
    public void OnServiceMethodDiscovery(ServiceMethodProviderContext<OptunaStorageProxyService> context)
        => context.AddDuplexStreamingMethod(GrpcStudyOperation.Method, Array.Empty<object>(), Coordinate);

    /// <summary>
    ///     Admits a write only under its own live grant. A disconnect closes admission immediately,
    ///     then drains an already admitted write before surrendering the underlying lock.
    /// </summary>
    /// <typeparam name="T">The result of the storage mutation.</typeparam>
    /// <param name="backend">Store serving the request.</param>
    /// <param name="context">The RPC containing the original owner's grant.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="write">Synchronous storage mutation.</param>
    /// <returns>The storage result.</returns>
    /// <exception cref="RpcException">The caller's grant cannot authorize a write on this server.</exception>
    internal static T Publish<T>(BaseStorage backend, ServerCallContext context, string operation, int id, Func<T> write)
    {
        string? grant = context.RequestHeaders.GetValue(GrpcStudyOperation.GrantHeader);
        if (grant is null)
            return write(); // ordinary direct writes and clients using the Optuna protocol
        var gates = Gates.GetOrCreateValue(backend);
        Gate gate;
        IStorageOperation? shared;
        lock (gates)
        {
            if (!gates.TryGetValue((operation, id), out gate!) || grant != gate.Token || gate.Writing is not null)
                throw new RpcException(new Status(StatusCode.Aborted, "The study operation grant is no longer active on this server."));
            gate.Writing = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            shared = gate.Shared;
        }
        try
        {
            return StudyOperationScope.Publish(backend, shared, write);
        }
        finally
        {
            lock (gates)
            {
                gate.Writing!.SetResult();
                gate.Writing = null;
            }
        }
    }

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
                bool renewable = context.RequestHeaders.GetValue(GrpcStudyOperation.GrantHeader) == "1";
                byte[] token = renewable ? Guid.NewGuid().ToByteArray() : [];
                lock (gates)
                {
                    gate.Token = renewable ? Convert.ToHexString(token) : null;
                    gate.Shared = shared;
                }
                try
                {
                    do
                    {
                        // Idle time is measured by this server. There is no clock comparison across hosts.
                        if (renewable)
                            lifetime.CancelAfter(TimeSpan.FromSeconds(OperationHeartbeat.IdleSeconds));
                        await output.WriteAsync(token);
                        token = [];
                        if (!await input.MoveNext(stop))
                            break;
                        // New clients are checked at publication. Older clients only have the stream.
                        if (!renewable)
                            shared?.Verify();
                    } while (!stop.IsCancellationRequested);
                }
                finally
                {
                    Task? writing;
                    lock (gates)
                    {
                        gate.Token = null;
                        gate.Shared = null;
                        writing = gate.Writing?.Task;
                    }
                    if (writing is not null)
                        await writing;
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
