using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Grpc.AspNetCore.Server.Model;
using Grpc.Core;
using Grpc.Net.Client;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Internal;
using ProtoApi = OptunaSharp.Storages.Grpc.Protobuf;

namespace OptunaSharp.Storages.Grpc;

/// <summary>Read-only outcome requests on the optional coordination stream. Codes 0 and 1 are reserved for grants.</summary>
internal enum WriteOutcome : byte
{
    /// <summary>Trial id.</summary>
    Create = 2,
    /// <summary>Whether the waiting trial was claimed.</summary>
    Claim = 3,
    /// <summary>Acknowledgment of an attribute, parameter or intermediate value.</summary>
    Setter = 4,
}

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
    private readonly CancellationToken _stop;
    private readonly OperationHeartbeat? _heartbeat;
    private GrpcStudyOperation? _resumed;
    private long _lastReply;

    /// <summary>A tagged grant identifies a server that can confirm an interrupted in-memory tell.</summary>
    internal const int ResumableLength = 17;

    /// <summary>Takes ownership of an open coordination stream.</summary>
    /// <param name="owner">The originating client.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="call">The operation's dedicated RPC.</param>
    /// <param name="grant">Server-issued token, empty on a server supporting only stream checks.</param>
    /// <param name="stop">Cancellation of the original caller, including any conditional resume.</param>
    private GrpcStudyOperation(GrpcStorageProxy owner, string operation, int id,
        AsyncDuplexStreamingCall<byte[], byte[]> call, byte[] grant, CancellationToken stop)
    {
        _owner = owner;
        _operation = operation;
        _id = id;
        _call = call;
        _stop = stop;
        if (grant.Length > 0)
        {
            _grant = Convert.ToHexString(grant);
            _lastReply = Stopwatch.GetTimestamp();
            _heartbeat = new OperationHeartbeat(Ping);
        }
    }

    /// <summary>Waits for a grant, falling back to local locks on servers that lack this RPC.</summary>
    /// <param name="owner">The client whose writes use this grant.</param>
    /// <param name="channel">Channel also used for the storage's ordinary calls.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <param name="stop">Cancellation for the lifetime of the stream.</param>
    /// <param name="previous">For a conditional resume, the original tagged grant.</param>
    /// <returns>Ownership on a supporting server, otherwise null.</returns>
    internal static GrpcStudyOperation? Open(GrpcStorageProxy owner, GrpcChannel channel, string operation, int id,
        CancellationToken stop, byte[]? previous = null)
    {
        var request = new byte[5 + (previous?.Length ?? 0)];
        previous?.CopyTo(request, 5);
        request[0] = operation == "tell" ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteInt32LittleEndian(request.AsSpan(1), id);
        var headers = new Metadata { { GrantHeader, "1" } };
        var call = channel.CreateCallInvoker().AsyncDuplexStreamingCall(
            Method, null, new CallOptions(headers, cancellationToken: stop));
        try
        {
            using var expiry = previous is null ? default
                : OutageWatch.CurrentStop.Register(static state => ((IDisposable)state!).Dispose(), call);
            RequestGrant(call, request, stop);
            var grant = call.ResponseStream.Current;
            if (previous is not null && (grant.Length != ResumableLength || grant[0] != 1))
                throw new InvalidOperationException("The server did not confirm the interrupted tell.");
            return new GrpcStudyOperation(owner, operation, id, call, grant, stop);
        }
        catch (IOException error) when (!stop.IsCancellationRequested)
        {
            call.Dispose();
            throw new RpcException(new Status(StatusCode.Unavailable, "The coordination connection ended.", error));
        }
        catch (RpcException error) when (previous is null && error.StatusCode == StatusCode.Unimplemented)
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

    /// <summary>Read-only recovery for write replies that have no safe public replay.</summary>
    /// <param name="channel">Connection to the storage server.</param>
    /// <param name="headers">Original unary metadata including its unique call id.</param>
    /// <param name="kind">The expected reply type.</param>
    /// <returns>The previously recorded result, without invoking the write.</returns>
    /// <exception cref="RpcException">The server is unreachable or cannot prove the outcome.</exception>
    internal static long Recover(GrpcChannel channel, Metadata headers, WriteOutcome kind)
    {
        var request = new byte[17];
        request[0] = (byte)kind;
        Guid.ParseExact(headers.GetValue(StorageCallInterceptor.CallIdHeader)!, "N").TryWriteBytes(request.AsSpan(1));
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(OutageWatch.CurrentStop);
        timeout.CancelAfter(RetryWindow.Min(TimeSpan.FromSeconds(OperationHeartbeat.ReplySeconds), RetryWindow.Remaining));
        using var call = channel.CreateCallInvoker().AsyncDuplexStreamingCall(
            Method, null, new CallOptions(cancellationToken: timeout.Token));
        try
        {
            RequestGrant(call, request, timeout.Token);
            byte[] reply = call.ResponseStream.Current;
            if (reply.Length == sizeof(long))
                return BinaryPrimitives.ReadInt64LittleEndian(reply);
        }
        catch (RpcException e) when (e.StatusCode is StatusCode.Unimplemented or StatusCode.InvalidArgument)
        {
            // An older server cannot supply proof. Do not send the original mutation again.
        }
        throw UnknownOutcome();
    }

    /// <summary>Describes an unconfirmed, non-replayable write.</summary>
    /// <returns>A terminal error distinct from a missing trial or a retryable transport failure.</returns>
    internal static RpcException UnknownOutcome()
        => new(new Status(StatusCode.Aborted, "The server cannot confirm the previous write. Reload the study before continuing."));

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
            error is RpcException { StatusCode: StatusCode.Cancelled } or OperationCanceledException or IOException)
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
            headers.Add(GrantHeader, _resumed?._grant ?? _grant);
    }

    /// <summary>Exchanges a liveness message. Silence in either direction must stop the next renewal.</summary>
    /// <param name="stop">The round-trip deadline.</param>
    /// <returns>Completion after a response from the original server.</returns>
    /// <exception cref="InvalidOperationException">The server ended the stream.</exception>
    private async Task Ping(CancellationToken stop)
    {
        using var cancel = stop.Register(static state => ((IDisposable)state!).Dispose(), _call);
        try
        {
            await _call.RequestStream.WriteAsync([]).ConfigureAwait(false);
            if (!await _call.ResponseStream.MoveNext(stop).ConfigureAwait(false))
                throw new InvalidOperationException("The storage server released the study operation.");
            _lastReply = Stopwatch.GetTimestamp();
        }
        catch
        {
            // End both halves of the HTTP/2 stream, including when a renewal failed
            // while the sampler was paused and its foreground check has yet to run.
            _call.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Verify()
    {
        if (_resumed is not null)
        {
            _resumed.Verify();
            return;
        }
        if (_heartbeat is null)
        {
            Ping(CancellationToken.None).GetAwaiter().GetResult();
            return;
        }
        try { _heartbeat.Check(Confirm); }
        catch (Exception e) when (_operation == "tell" && _grant?.Length == 2 * ResumableLength
            && _grant.StartsWith("01", StringComparison.Ordinal)
            && !_stop.IsCancellationRequested && _owner.OutageTolerance != TimeSpan.Zero
            && e is RpcException or IOException or InvalidOperationException or OperationCanceledException)
        {
            // Never replay the sampler or ask for an ordinary new grant. Only the same
            // backing store can confirm that no other owner took this trial meanwhile.
            _call.Dispose();
            _heartbeat.Dispose();
            var remaining = TimeSpan.FromSeconds(OperationHeartbeat.IdleSeconds) - Stopwatch.GetElapsedTime(_lastReply);
            _resumed = _owner.ResumeTell(_id, Convert.FromHexString(_grant), _stop, remaining);
        }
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
        if (_resumed is not null)
            _resumed.Dispose();
        else
        {
            _call.Dispose();
            _heartbeat?.Dispose();
        }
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

    private sealed class Gate(bool taken = false)
    {
        /// <summary>Asynchronous queue for streams targeting one operation.</summary>
        internal readonly SemaphoreSlim Turn = new(taken ? 0 : 1, 1);
        /// <summary>Count of both the current owner and queued callers.</summary>
        internal int Users;
        /// <summary>The current grant. Null while changing owners or using the legacy protocol.</summary>
        internal string? Token;
        /// <summary>The backend's lock for this grant.</summary>
        internal IStorageOperation? Shared;
        /// <summary>Signals when a pending mutation has left the storage, including on failure.</summary>
        internal TaskCompletionSource? Writing;
        /// <summary>Once admitted, a write can only use the ordinary call-id reconciliation path.</summary>
        internal bool Admitted;
    }

    // Only this exact in-memory instance knows every grant it issued across server
    // restarts. A shared database can have other proxy processes and direct writers.
    private sealed class OperationGates : Dictionary<(string, int), Gate>
    {
        private readonly Dictionary<int, (string Grant, long Seen)> _interrupted = new();
        private readonly Queue<(int Id, string Grant)> _order = new();

        /// <summary>Retains a bounded, one-use record without holding the operation lock.</summary>
        /// <param name="id">The trial whose stream ended before publication.</param>
        /// <param name="grant">The server's original grant.</param>
        /// <param name="seen">Server time at the last contact.</param>
        internal void Remember(int id, string grant, long seen)
        {
            if (_order.Count == 1024)
            {
                var oldest = _order.Dequeue();
                if (_interrupted.TryGetValue(oldest.Id, out var entry) && entry.Grant == oldest.Grant)
                    _interrupted.Remove(oldest.Id);
            }
            _interrupted[id] = (grant, seen);
            _order.Enqueue((id, grant));
        }

        /// <summary>Any intervening grant, including one without a write, invalidates the old tell.</summary>
        /// <param name="id">The trial being acquired.</param>
        /// <param name="previous">The grant the caller needs confirmed, if resuming.</param>
        /// <exception cref="RpcException">This store cannot confirm uninterrupted ownership.</exception>
        internal void BeginTell(int id, string? previous)
        {
            if (previous is not null && (!_interrupted.TryGetValue(id, out var old) || old.Grant != previous
                || Stopwatch.GetElapsedTime(old.Seen).TotalSeconds >= OperationHeartbeat.IdleSeconds))
                throw new RpcException(new Status(StatusCode.Aborted, "The original tell is no longer resumable."));
            _interrupted.Remove(id);
        }

        /// <summary>Leaves the operation queue under the registry lock, including after a cancelled wait.</summary>
        /// <param name="key">The operation and its id.</param>
        /// <param name="gate">The queue the caller entered.</param>
        internal void Leave((string, int) key, Gate gate)
        {
            if (--gate.Users == 0)
            {
                Remove(key);
                gate.Turn.Dispose();
            }
        }
    }

    private static readonly ConditionalWeakTable<BaseStorage, OperationGates> Gates = new();

    /// <inheritdoc />
    public void OnServiceMethodDiscovery(ServiceMethodProviderContext<OptunaStorageProxyService> context)
        => context.AddDuplexStreamingMethod(GrpcStudyOperation.Method, Array.Empty<object>(), Coordinate);

    /// <summary>
    ///     Verifies the grant before admitting a write. A disconnected tell needs proof of
    ///     uninterrupted ownership. Already admitted writes drain before the next owner enters.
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
        bool finishing = false;
        lock (gates)
        {
            if (!gates.TryGetValue((operation, id), out gate!) && operation == "tell")
            {
                // The last verification succeeded but the stream ended before the unary
                // call arrived. Admit once under the original id, only if still uncontested.
                gates.BeginTell(id, grant);
                gate = new Gate(taken: true) { Users = 1, Token = grant };
                gates.Add((operation, id), gate);
                finishing = true;
            }
            if (gate is null || grant != gate.Token || gate.Writing is not null)
                throw new RpcException(new Status(StatusCode.Aborted, "The study operation grant is no longer active on this server."));
            gate.Admitted = true;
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
                if (finishing)
                {
                    gate.Token = null;
                    gate.Turn.Release();
                    gates.Leave((operation, id), gate);
                }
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
        if (request.Length == 17 && request[0] is 2 or 3 or 4)
        {
            var calls = context.GetHttpContext().RequestServices.GetRequiredService<StorageCallInterceptor>();
            string idOfCall = new Guid(request.AsSpan(1)).ToString("N");
            long result = await calls.RecoverWrite(idOfCall, (WriteOutcome)request[0], stop);
            byte[] reply = new byte[sizeof(long)];
            BinaryPrimitives.WriteInt64LittleEndian(reply, result);
            await output.WriteAsync(reply);
            return;
        }
        bool resume = request.Length == 5 + GrpcStudyOperation.ResumableLength;
        if ((!resume && request.Length != 5) || request[0] > 1)
            throw new RpcException(new Status(StatusCode.InvalidArgument, "Expected a study operation and id."));
        string operation = request[0] == 1 ? "tell" : "enqueue";
        int id = BinaryPrimitives.ReadInt32LittleEndian(request.AsSpan(1));
        var backend = service.Storage;
        bool renewable = context.RequestHeaders.GetValue(GrpcStudyOperation.GrantHeader) == "1";
        bool resumable = renewable && operation == "tell" && backend.GetType() == typeof(InMemoryStorage);
        if (resume && !resumable)
            throw new RpcException(new Status(StatusCode.Aborted, "This backend cannot resume the original tell."));
        string? previous = resume ? Convert.ToHexString(request.AsSpan(5)) : null;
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
            if (resume)
                lifetime.CancelAfter(TimeSpan.FromSeconds(OperationHeartbeat.ReplySeconds));
            await gate.Turn.WaitAsync(stop);
            try
            {
                // A second server or a direct client of the same database uses the same underlying lock.
                // A synchronous wait for another machine must leave Kestrel and the server's
                // limited unary workers free to finish the owner's ordinary storage calls.
                using var shared = backend.CoordinationKey is null ? null :
                    await Task.Factory.StartNew(() => backend.AcquireOperation(operation, id, stop),
                        stop, TaskCreationOptions.DenyChildAttach, TrialWorkerScheduler.Shared);
                byte[] token = renewable ? new byte[resumable ? GrpcStudyOperation.ResumableLength : 16] : [];
                if (renewable)
                {
                    if (resumable)
                        token[0] = 1;
                    Guid.NewGuid().TryWriteBytes(token.AsSpan(token.Length - 16));
                }
                long seen = 0;
                lock (gates)
                {
                    if (operation == "tell")
                        gates.BeginTell(id, previous);
                    gate.Token = renewable ? Convert.ToHexString(token) : null;
                    gate.Admitted = false;
                    gate.Shared = shared;
                }
                try
                {
                    do
                    {
                        // Idle time is measured by this server. There is no clock comparison across hosts.
                        if (renewable)
                            lifetime.CancelAfter(TimeSpan.FromSeconds(OperationHeartbeat.IdleSeconds));
                        if (resumable)
                            seen = Stopwatch.GetTimestamp();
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
                        if (resumable && !gate.Admitted)
                            gates.Remember(id, gate.Token!, seen);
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
                gates.Leave((operation, id), gate);
        }
    }
}
