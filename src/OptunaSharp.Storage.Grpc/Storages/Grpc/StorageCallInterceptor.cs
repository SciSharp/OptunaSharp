using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;
using Grpc.Core.Interceptors;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Internal;             // OutageWatch, IOutageAware, TrialWorkerScheduler
using OptunaSharp.Logging;

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     How a storage server carries out its calls: on a few threads of its own, a repeated write only once, and with an answer
///     that says what went wrong. Added to <see cref="OptunaStorageProxyService" /> by both ways of hosting it, so that the
///     service itself stays the port of Python's servicer.
/// </summary>
/// <remarks>
///     <para>
///         <b>Threads.</b> Python's server runs its calls on ten threads of its own (<c>ThreadPoolExecutor(max_workers=10)</c>).
///         A storage call blocks its thread for as long as its SQL takes. On .NET's thread pool, which starts with one thread per
///         processor and adds one or two per second, forty-eight workers that started together against a server with one
///         processor waited up to a minute for their first trial, and some ended with a time limit of the database's driver.
///         Here the calls wait in order for one of <c>maxWorkers</c> threads, and the pool stays free for the network, so the
///         server also answers a client's pings while it is busy.
///     </para>
///     <para>
///         <b>Once.</b> When an answer is lost on its way, the client has to repeat a write without knowing whether it was
///         carried out. OptunaSharp's client gives such calls an id (<see cref="CallIdHeader" />), and a call whose id is known
///         gets the first one's answer. Without it, a repeated "create a trial" makes a second trial, and the first one stays
///         <c>RUNNING</c> for ever. Python's client sends no id and does not repeat calls.
///     </para>
///     <para>
///         <b>Outages.</b> When the server's database is away, OptunaSharp's client is told so at once (it asks for that with
///         <see cref="ClientWaitsHeader" />), says it in the worker's own log and waits. For Python's client, whose worker would end,
///         the server waits itself. Such a call stops waiting when its client has gone or the server is told to stop; it must
///         not be carried out minutes later, when nobody is there to use the trial it creates.
///     </para>
/// </remarks>
internal sealed class StorageCallInterceptor : Interceptor
{
    /// <summary>The request header with the id of a call that must be carried out only once. Servers that do not know it ignore it.</summary>
    internal const string CallIdHeader = "optunasharp-call";

    /// <summary>The request header by which a client says that it waits for a database that is away, and wants to be told.</summary>
    internal const string ClientWaitsHeader = "optunasharp-waits";

    // Long enough for any client that still waits for its answer to come back with the same id; the count bounds the memory of
    // a server with a great many quick trials to some tens of megabytes.
    private static readonly TimeSpan _rememberFor = TimeSpan.FromMinutes(15);
    private const int MaxRemembered = 100_000;

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._grpc.server");

    // One set of threads for all servers of a process: how many run at once is each server's own business (_workers). They are
    // started when needed, end after half a minute without a call, and never keep the process alive.
    private static readonly TrialWorkerScheduler _threads = new(TimeSpan.FromSeconds(30), "OptunaSharp storage call");

    private readonly SemaphoreSlim _workers;
    private readonly CancellationToken _stopping;
    private readonly ConcurrentDictionary<string, Task<object>> _calls = new(StringComparer.Ordinal);
    private readonly ConcurrentQueue<(string Id, long Answered)> _answered = new();

    /// <summary>Creates the interceptor of one server; it is shared by all of its calls.</summary>
    /// <param name="maxWorkers">How many storage calls run at once; the others wait in the order in which they arrived.</param>
    /// <param name="stopping">Cancelled when the server is told to stop.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxWorkers" /> is below 1.</exception>
    internal StorageCallInterceptor(int maxWorkers, CancellationToken stopping)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxWorkers, 1);
        _workers = new SemaphoreSlim(maxWorkers);
        _stopping = stopping;
    }

    /// <summary>Carries out one call, or answers it with what the same call was answered before.</summary>
    /// <typeparam name="TRequest">The request's message type.</typeparam>
    /// <typeparam name="TResponse">The reply's message type.</typeparam>
    /// <param name="request">The request.</param>
    /// <param name="context">The call.</param>
    /// <param name="continuation">The service's method.</param>
    /// <returns>The reply.</returns>
    /// <exception cref="RpcException">
    ///     The service's own refusals, unchanged; <see cref="StatusCode.Unavailable" /> when the storage's server is away or this one
    ///     is stopping; <see cref="StatusCode.Unknown" /> with the storage's message for every other failure, as Python's server
    ///     answers.
    /// </exception>
    public override async Task<TResponse> UnaryServerHandler<TRequest, TResponse>(
        TRequest request, ServerCallContext context, UnaryServerMethod<TRequest, TResponse> continuation)
    {
        string? id = context.RequestHeaders.GetValue(CallIdHeader);
        if (id is null)
            return await CarryOut(request, context, continuation);

        var answer = new TaskCompletionSource<object>(TaskCreationOptions.RunContinuationsAsynchronously);
        Task<object> first = _calls.GetOrAdd(id, answer.Task);
        if (first != answer.Task)
        {
            // The same call again, while the first one is still at work or after it was answered. When that one fails, so does
            // this one, and the client asks once more.
            try
            {
                return (TResponse)await first.WaitAsync(context.CancellationToken);
            }
            catch (OperationCanceledException)
            {
                throw ClientHasGone();
            }
        }

        try
        {
            TResponse response = await CarryOut(request, context, continuation);
            answer.SetResult(response);
            _answered.Enqueue((id, Stopwatch.GetTimestamp()));
            ForgetOldAnswers();
            return response;
        }
        catch (Exception e)
        {
            // Only what was carried out is remembered: a call that failed is to be tried again.
            _calls.TryRemove(id, out _);
            answer.SetException(e);
            _ = answer.Task.Exception; // seen, also when no second call was waiting for it
            throw;
        }
    }

    /// <summary>Returns an already admitted write, without allocating another worker or trial.</summary>
    /// <param name="id">The id of the interrupted unary call.</param>
    /// <param name="kind">The expected reply type.</param>
    /// <param name="stop">The request lifetime.</param>
    /// <returns>The id of the created trial or the original claim outcome.</returns>
    /// <exception cref="RpcException">The answer is unavailable on this instance.</exception>
    internal async Task<long> RecoverWrite(string id, WriteOutcome kind, CancellationToken stop)
    {
        if (!_calls.TryGetValue(id, out var pending))
            throw GrpcStudyOperation.UnknownOutcome();
        object answer = await pending.WaitAsync(stop).ConfigureAwait(false);
        return answer switch
        {
            Protobuf.CreateNewTrialReply created when kind == WriteOutcome.Create => created.TrialId,
            Protobuf.SetTrialStateValuesReply updated when kind == WriteOutcome.Claim => updated.TrialUpdated ? 1 : 0,
            Protobuf.SetTrialSystemAttributeReply or Protobuf.SetTrialUserAttributeReply
                or Protobuf.SetStudySystemAttributeReply or Protobuf.SetStudyUserAttributeReply
                when kind == WriteOutcome.Setter => 1,
            _ => throw GrpcStudyOperation.UnknownOutcome()
        };
    }

    /// <summary>Runs the service's method on one of the server's threads.</summary>
    /// <typeparam name="TRequest">The request's message type.</typeparam>
    /// <typeparam name="TResponse">The reply's message type.</typeparam>
    /// <param name="request">The request.</param>
    /// <param name="context">The call.</param>
    /// <param name="continuation">The service's method, which does its work before it returns.</param>
    /// <returns>The reply.</returns>
    /// <exception cref="RpcException">See <see cref="UnaryServerHandler{TRequest,TResponse}" />.</exception>
    private async Task<TResponse> CarryOut<TRequest, TResponse>(
        TRequest request, ServerCallContext context, UnaryServerMethod<TRequest, TResponse> continuation)
        where TRequest : class
        where TResponse : class
    {
        CancellationToken gone = context.CancellationToken;
        try
        {
            await _workers.WaitAsync(gone);
        }
        catch (OperationCanceledException)
        {
            throw ClientHasGone(); // while it waited for its turn; nothing has been done
        }
        bool clientWaits = context.RequestHeaders.GetValue(ClientWaitsHeader) is not null;
        try
        {
            return await Task.Factory.StartNew(() =>
            {
                using var stop = CancellationTokenSource.CreateLinkedTokenSource(gone, _stopping);
                using OutageWatch.StopScope stopScope = OutageWatch.UseStopToken(stop.Token);
                using OutageWatch.CallerScope? told = clientWaits ? OutageWatch.LeaveWaitingToCaller() : null;
                try
                {
                    return continuation(request, context).GetAwaiter().GetResult();
                }
                catch (Exception e) when (e is not RpcException && told is { Away: { } database })
                {
                    throw IsAway(database, e);
                }
            }, CancellationToken.None, TaskCreationOptions.DenyChildAttach, _threads);
        }
        catch (Exception e) when (e is not RpcException)
        {
            throw Explain(e, context);
        }
        finally
        {
            _workers.Release();
        }
    }

    /// <summary>
    ///     Turns a failure that the service has no status for into an answer that names it, and into a line in the server's log
    ///     where the person who looks for it will look.
    /// </summary>
    /// <param name="e">The storage's exception.</param>
    /// <param name="context">The call.</param>
    /// <returns>The exception to throw.</returns>
    /// <remarks>
    ///     ASP.NET Core writes such an exception only to its own logging, which <see cref="GrpcProxyServer" /> keeps silent, and tells
    ///     the client "Exception was thrown by handler.": a worker ended, and nobody could find out why. Python's server passes the
    ///     exception's message on in the words used here.
    /// </remarks>
    private RpcException Explain(Exception e, ServerCallContext context)
    {
        if (context.CancellationToken.IsCancellationRequested)
            return ClientHasGone();
        // A client that hears "unavailable" keeps its trial and asks again: this server's successor, another replica, or this one when
        // its database is back. The outage itself is in the log already, once, by the storage. That is the one this call has used,
        // which an application may have registered per request.
        OutageWatch? database = (context.GetHttpContext().RequestServices.GetService<BaseStorage>() as IOutageAware)?.Outages;
        if (database is { IsAway: true })
            return IsAway(database.Server, e);
        if (_stopping.IsCancellationRequested)
            return new RpcException(new Status(StatusCode.Unavailable, "The storage server is shutting down."));

        _logger.Error($"{context.Method[(context.Method.LastIndexOf('/') + 1)..]} failed.", e);
        return new RpcException(new Status(StatusCode.Unknown, $"Exception calling application: {e.Message}"));
    }

    /// <summary>What a client is told when the server's database is away; its worker writes the text into its log.</summary>
    /// <param name="database">What the log calls the database.</param>
    /// <param name="e">The operation's failure.</param>
    /// <returns>The exception to throw.</returns>
    private static RpcException IsAway(string database, Exception e)
        => new(new Status(StatusCode.Unavailable, $"{database} does not answer: {OutageWatch.Reason(e)}"));

    /// <summary>What a call ends with that nobody waits for any more; the client never sees it.</summary>
    /// <returns>The exception to throw.</returns>
    private static RpcException ClientHasGone() => new(new Status(StatusCode.Cancelled, "The client has gone."));

    /// <summary>Drops answers that no client can still be waiting for, the oldest first.</summary>
    private void ForgetOldAnswers()
    {
        while (_answered.TryPeek(out var oldest)
               && (_answered.Count > MaxRemembered || Stopwatch.GetElapsedTime(oldest.Answered) > _rememberFor)
               && _answered.TryDequeue(out oldest)) // possibly the next one, when another call was quicker; that one is as old
            _calls.TryRemove(oldest.Id, out _);
    }
}
