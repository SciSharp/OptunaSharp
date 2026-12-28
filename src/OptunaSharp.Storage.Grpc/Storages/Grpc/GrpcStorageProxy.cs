using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;                    // CallOptions, Metadata, RpcException, StatusCode
using Grpc.Net.Client;              // GrpcChannel, GrpcChannelOptions
using NumSharp;                     // KeyError
using OptunaSharp.Collections;      // OrderedDict<,>
using OptunaSharp.Distributions;    // BaseDistribution, Distribution
using OptunaSharp.Internal;         // PyJson, OutageWatch, MonitorGate
using OptunaSharp.Storages;         // BaseStorage
using ProtoApi = global::OptunaSharp.Storages.Grpc.Protobuf;          // the generated protobuf types

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     gRPC client for <see cref="GrpcProxyServer.RunGrpcProxyServer(BaseStorage, GrpcProxyServerOptions)" /> — the port of
///     <c>optuna/storages/_grpc/client.py: GrpcStorageProxy</c> (experimental since Optuna v4.2.0).
///
///     A <see cref="BaseStorage" /> whose every operation is a gRPC call to a proxy server that fronts a
///     real storage (typically an <c>RDBStorage</c>). Because it speaks Optuna's verbatim
///     <c>api.proto</c>, an OptunaSharp client and a Python <c>run_grpc_proxy_server</c> interoperate on
///     the wire — and vice versa.
///
///     <para>Like Optuna's, this proxy keeps a <b>client-side trial cache</b>
///     (<see cref="GrpcClientCache" />): <see cref="GetAllTrials" /> fetches only the trials that are new
///     or still unfinished on each call (<c>trial_id_greater_than</c> + <c>included_trial_ids</c>), so a
///     growing study is cheap to re-read.</para>
///
///     <para><b>Outages.</b> Transient failures use <see cref="OutageTolerance" /> (five minutes by default).
///     Initial contact also respects <see cref="StorageOutage.StartupTolerance" />. Use <see cref="WaitServerReady" />
///     when the server starts together with its workers.</para>
/// </summary>
/// <remarks>
///     <para>
///         The constructors that build the channel give it what a worker needs that runs for days: replies of any size, a ping
///         every 20 seconds while a call is under way, so that a server whose machine has died is noticed within a minute and not
///         after sixteen, and short waits between attempts to connect. What the caller sets stays as it is; a handler or a channel
///         of the caller's own gets none of it, except that calls are repeated.
///     </para>
///     <para>
///         After a lost reply, a trial allocation without a template, a claim or a setter requires proof from
///         the original server. A restarted or older server may lack that answer. In this case the proxy reports
///         <c>Aborted</c> and the caller should reload the study before deciding how to proceed.
///     </para>
/// </remarks>
/// <example>
///     <code>
///     using var storage = new GrpcStorageProxy(host: "localhost", port: 13000);
///     storage.WaitServerReady(TimeSpan.FromSeconds(10));
///     var study = Optuna.CreateStudy(storage: storage);
///     </code>
/// </example>
public sealed class GrpcStorageProxy : BaseStorage, IOutageAware, IDisposable, IAsyncDisposable
{
    private readonly ProxyConnection _connection;
    private readonly OutageWatch _watch;
    private readonly TimeSpan? _outageTolerance;
    private readonly GrpcClientCache _cache;

    /// <inheritdoc />
    internal override string? CoordinationKey => _connection.CoordinationKey;

    /// <inheritdoc />
    internal override IStorageOperation? AcquireOperation(string operation, int id, CancellationToken stop)
        => Call((_, _, _) => GrpcStudyOperation.Open(this, _connection.Current.Channel, operation, id, stop));

    /// <summary>Resumes only a tell whose original grant the server can still account for.</summary>
    /// <param name="id">The trial identifier.</param>
    /// <param name="previous">The grant issued before the interruption.</param>
    /// <param name="stop">Cancellation of the original caller.</param>
    /// <param name="remaining">Time left since the last successful exchange.</param>
    /// <returns>A replacement stream under the same exclusive ownership.</returns>
    /// <exception cref="InvalidOperationException">The client cannot confirm ownership within the grant lifetime.</exception>
    internal GrpcStudyOperation ResumeTell(int id, byte[] previous, CancellationToken stop, TimeSpan remaining)
    {
        // A long general outage budget must not strand a worker past the last possible
        // renewal. Interrupt both a pending RPC and the outage watch's retry delays.
        if (remaining <= TimeSpan.Zero || _watch.Tolerance <= TimeSpan.Zero)
            throw new InvalidOperationException("The original tell can no longer be confirmed.");
        using var expiry = CancellationTokenSource.CreateLinkedTokenSource(stop, OutageWatch.CurrentStop);
        expiry.CancelAfter(remaining);
        using var scope = OutageWatch.UseStopToken(expiry.Token);
        return Call((_, _, _) =>
        {
            expiry.Token.ThrowIfCancellationRequested();
            return GrpcStudyOperation.Open(this, _connection.Current.Channel, "tell", id, stop, previous)
                ?? throw new InvalidOperationException("The server cannot resume this tell.");
        });
    }

    // Four ways in, from "just give it host+port" (Optuna-identical) to "here is the channel I already
    // built". The richer overloads expose the whole Grpc.Net.Client surface (TLS credentials, a custom
    // HttpHandler, timeouts/retry via GrpcChannelOptions.ServiceConfig, max message sizes, compression,
    // a LoggerFactory, ...); the on-wire protobuf is fixed by api.proto regardless of how you connect,
    // so cross-language byte-compatibility holds however you configure the channel.

    /// <summary>Connect over insecure cleartext HTTP/2 (h2c) to <paramref name="host" />:<paramref name="port" /> — the Optuna-identical entry point.</summary>
    /// <param name="host">The hostname of the gRPC server.</param>
    /// <param name="port">The port of the gRPC server.</param>
    /// <remarks>The connection goes straight to the server; <c>http_proxy</c> does not apply, because .NET cannot speak gRPC without TLS through such a proxy.</remarks>
    public GrpcStorageProxy(string host = "localhost", int port = 13000)
        : this(host, port, configureChannel: null, PingRhythm.Usual)
    {
    }

    /// <summary>
    ///     Connect over insecure h2c to <paramref name="host" />:<paramref name="port" />, then hands you
    ///     the derived <see cref="GrpcChannelOptions" /> to adjust before the channel opens — the easy way
    ///     to keep the familiar host/port yet set Grpc.Net.Client knobs (interceptors via a custom
    ///     <c>HttpHandler</c>, <c>MaxSendMessageSize</c>, a <c>LoggerFactory</c>, ...).
    /// </summary>
    /// <param name="host">The hostname of the gRPC server.</param>
    /// <param name="port">The port of the gRPC server.</param>
    /// <param name="configureChannel">Invoked on the insecure-h2c <see cref="GrpcChannelOptions" /> just
    ///   before the channel is created; mutate it in place. Leave <c>HttpHandler</c> unset to keep the pings; a handler of your
    ///   own should have <c>UseProxy = false</c> where <c>http_proxy</c> is set.</param>
    /// <exception cref="System.ArgumentNullException"><paramref name="configureChannel" /> is null.</exception>
    /// <remarks>A retry policy in <c>ServiceConfig</c> is not needed: calls are repeated anyway, see <see cref="OutageTolerance" />.</remarks>
    public GrpcStorageProxy(string host, int port, Action<GrpcChannelOptions> configureChannel)
        : this(host, port, configureChannel ?? throw new ArgumentNullException(nameof(configureChannel)), PingRhythm.Usual)
    {
    }

    /// <summary>
    ///     Connect to an arbitrary <paramref name="address" /> with fully-specified
    ///     <see cref="GrpcChannelOptions" /> — use an <c>https://</c> address with TLS
    ///     <see cref="GrpcChannelOptions.Credentials" /> for a secure channel, or any Grpc.Net.Client
    ///     configuration you like.
    /// </summary>
    /// <param name="address">The server address, e.g. <c>https://host:443</c> or <c>http://host:13000</c>.</param>
    /// <param name="channelOptions">
    ///     The channel options. The object is not changed. What it leaves at the library's defaults is filled in as for the
    ///     other constructors: above all, replies may have any size, because the library's 4 MB are soon too small for a study's trials.
    /// </param>
    /// <exception cref="System.ArgumentNullException"><paramref name="address" /> or <paramref name="channelOptions" /> is null.</exception>
    /// <remarks>With an <c>https://</c> address the connection goes through <c>https_proxy</c>, unless <c>no_proxy</c> names the server.</remarks>
    public GrpcStorageProxy(string address, GrpcChannelOptions channelOptions)
        : this(ProxyConnection.To(
            address ?? throw new ArgumentNullException(nameof(address)),
            channelOptions ?? throw new ArgumentNullException(nameof(channelOptions))))
    {
    }

    /// <summary>
    ///     Bind to a <see cref="GrpcChannel" /> you already built and own — the full escape hatch
    ///     (connection pooling, TLS, interceptors, a channel shared across your app or managed by DI).
    ///     <b>You own the channel's lifetime</b> — the proxy never disposes a channel it did not create.
    /// </summary>
    /// <param name="channel">A configured <see cref="GrpcChannel" />.</param>
    /// <exception cref="System.ArgumentNullException"><paramref name="channel" /> is null.</exception>
    /// <remarks>
    ///     Set <c>MaxReceiveMessageSize = null</c> in its options, or a study can no longer be opened once its trials exceed 4 MB,
    ///     and <c>KeepAlivePingDelay</c> in its handler, or a server whose machine has died is noticed after sixteen minutes.
    /// </remarks>
    public GrpcStorageProxy(GrpcChannel channel)
        : this(new ProxyConnection(channel ?? throw new ArgumentNullException(nameof(channel))))
    {
    }

    /// <summary>The host-and-port constructors with the pings to choose, which take too long at their usual rhythm for a test.</summary>
    /// <param name="host">The hostname of the gRPC server.</param>
    /// <param name="port">The port of the gRPC server.</param>
    /// <param name="configureChannel">The caller's changes to the options, or null.</param>
    /// <param name="pings">How often to ask whether the server is still there.</param>
    internal GrpcStorageProxy(string host, int port, Action<GrpcChannelOptions>? configureChannel, PingRhythm pings)
        : this(ProxyConnection.Insecure(string.Create(CultureInfo.InvariantCulture, $"http://{host}:{port}"), configureChannel, pings))
    {
    }

    /// <summary>Shared core: every public constructor funnels here.</summary>
    /// <param name="connection">The connection used for remote storage calls; it knows whether its channel is to be closed with it.</param>
    private GrpcStorageProxy(ProxyConnection connection)
    {
        // Optuna decorates GrpcStorageProxy with @experimental_class("4.2.0"), which raises an
        // ExperimentalWarning on construction. OptunaSharp targets the Optuna 5.x surface and treats
        // it as stable, so that warning is intentionally omitted (deliberate divergence).
        _connection = connection;
        _watch = NewWatch(tolerance: null);
        _cache = new GrpcClientCache((request, known) => Call((client, options, attempt) =>
        {
            if (attempt == 0)
                options.Headers!.Add(OptunaStorageProxyService.HistoryHeader, known ?? "initial");
            using var call = client.GetTrialsAsync(request, options);
            var reply = call.ResponseAsync.GetAwaiter().GetResult();
            string? token = call.GetTrailers().GetValue(OptunaStorageProxyService.HistoryHeader);
            if (known is not null && token is null)
            {
                // A proxy without history support took over. Rebuild once with a full
                // standard request, then use Optuna's ordinary incremental protocol.
                reply = client.GetTrials(new ProtoApi.GetTrialsRequest
                {
                    StudyId = request.StudyId, TrialIdGreaterThan = -1
                }, options);
            }
            return (reply, token);
        }));
    }

    /// <summary>
    ///     How long a call waits for a server that does not answer before it fails; <c>null</c>, the default, follows
    ///     <see cref="StorageOutage.DefaultTolerance" />. <see cref="TimeSpan.Zero" /> fails at once, like Python Optuna.
    /// </summary>
    /// <remarks>
    ///     Set it where the proxy is created: <c>new GrpcStorageProxy(host, port) { OutageTolerance = TimeSpan.FromMinutes(30) }</c>.
    ///     It also covers a database that is away behind an OptunaSharp server, which tells its clients at once.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan? OutageTolerance
    {
        get => _outageTolerance;
        init
        {
            _outageTolerance = value;
            _watch = NewWatch(value);
        }
    }

    /// <summary>The watch that decides how long calls wait for the server, for Core's worker loop.</summary>
    OutageWatch? IOutageAware.Outages => _watch;

    /// <summary>The connection, for tests that need to see which channel is in use.</summary>
    internal ProxyConnection Connection => _connection;

    /// <summary>Creates the watch with the shorter retry window for the first call.</summary>
    /// <param name="tolerance">The proxy's own waiting time, or null for the process-wide one.</param>
    /// <returns>The watch.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="tolerance" /> is negative.</exception>
    private OutageWatch NewWatch(TimeSpan? tolerance)
        => new(_connection.Server, tolerance, GrpcFailures.Reason) { Opening = true };

    /// <summary>
    ///     Makes one call to the server, and makes it again as long as the server is away (<see cref="OutageWatch" />).
    /// </summary>
    /// <typeparam name="T">What the operation returns.</typeparam>
    /// <param name="call">
    ///     The call. It gets the client and the options to use, and how many attempts were made before this one. An earlier attempt may
    ///     have been carried out although its answer never came, so a write whose repetition is not the same as the write itself
    ///     has to look first.
    /// </param>
    /// <param name="once">
    ///     Whether the call carries an id by which an OptunaSharp server recognizes it: for writes that must not be done twice.
    /// </param>
    /// <returns>The first answer.</returns>
    /// <exception cref="RpcException">The server refuses the call, or has not answered for as long as calls may wait.</exception>
    /// <exception cref="ObjectDisposedException">The proxy has been closed.</exception>
    private T Call<T>(Func<ProtoApi.StorageService.StorageServiceClient, CallOptions, int, T> call, bool once = false)
    {
        // New for every call, because an interceptor of the application's may add its own entries to it. Python's server ignores them.
        var headers = new Metadata { { StorageCallInterceptor.ClientWaitsHeader, "1" } };
        if (once)
            headers.Add(StorageCallInterceptor.CallIdHeader, Guid.NewGuid().ToString("N"));
        using var startup = _watch.Opening ? new RetryWindow(_watch.Tolerance, opening: true) : default;
        var options = new CallOptions(headers, cancellationToken: OutageWatch.DispatchStop);
        if (_watch.Tolerance > TimeSpan.Zero && _watch.Tolerance < TimeSpan.FromDays(365))
            options = options.WithDeadline(DateTime.UtcNow + _watch.Tolerance);
        return _watch.Run(attempt =>
        {
            OutageWatch.DispatchStop.ThrowIfCancellationRequested();
            if (attempt > 0)
            {
                _connection.Hurry();
                if (RetryWindow.Remaining < TimeSpan.FromDays(365))
                    options = options.WithDeadline(DateTime.UtcNow + RetryWindow.Remaining);
            }
            ProxyConnection.Link link = _connection.Current;
            try
            {
                T answer = call(link.Client, options, attempt);
                _watch.Opening = false;
                return answer;
            }
            catch (RpcException e)
            {
                if (GrpcFailures.IsAnswer(e))
                {
                    // A refusal shows as well as a result that the server is there.
                    _watch.Opening = false;
                    _watch.Answered();
                }
                else if (GrpcFailures.ObjectsToPings(e))
                {
                    _connection.PingLessOften(link);
                }
                throw;
            }
        }, GrpcFailures.Classify);
    }

    /// <summary>Confirms an interrupted setter before another worker's value can be overwritten.</summary>
    /// <param name="send">The original request with its immutable serialized arguments.</param>
    /// <param name="trialId">The trial for an independently verifiable parameter or report.</param>
    /// <param name="confirmed">Checks for exact bytes or rejects a conflicting value. False means the field is absent.</param>
    private void Write(Action<ProtoApi.StorageService.StorageServiceClient, CallOptions> send, int trialId = -1,
        Func<ProtoApi.Trial, bool>? confirmed = null)
    {
        bool uncertain = false;
        Call((client, options, _) =>
        {
            if (uncertain)
            {
                if (confirmed is null)
                    return GrpcStudyOperation.Recover(_connection.Current.Channel, options.Headers!, WriteOutcome.Setter);

                // Read the trial directly. The cache can lag behind an interrupted call.
                var trial = client.GetTrial(new ProtoApi.GetTrialRequest { TrialId = trialId }, options.WithHeaders(null)).Trial;
                if (confirmed(trial))
                    return 1L;
            }
            try { send(client, options); }
            catch (RpcException e) when (GrpcFailures.Uncertain(e))
            {
                uncertain = true;
                throw;
            }
            return 1L;
        }, once: true);
    }

    /// <summary>
    ///     Wait until the gRPC server is ready (Optuna's <c>wait_server_ready</c>).
    /// </summary>
    /// <param name="timeout">The maximum time to wait. If <c>null</c>, wait indefinitely.</param>
    /// <exception cref="TimeoutException">
    ///     If the server is not ready within <paramref name="timeout" />; the inner exception says what the last attempt met.
    /// </exception>
    /// <exception cref="ObjectDisposedException">The proxy has been closed.</exception>
    /// <remarks>
    ///     Ready means that the server has answered a question, not only that something accepts connections: an ingress does that
    ///     also when no server stands behind it.
    /// </remarks>
    public void WaitServerReady(TimeSpan? timeout = null)
    {
        _connection.WaitReady(timeout ?? Timeout.InfiniteTimeSpan);
        _watch.Opening = false; // it has been there, so from now on a call waits for it
    }

    /// <summary>Close the gRPC channel (Optuna's <c>close</c>) — unless it was injected, in which case the caller owns it.</summary>
    public void Close() => _connection.Dispose();

    /// <summary>Releases resources owned by this storage instance; caller-owned connections or channels remain the caller's responsibility.</summary>
    public void Dispose() => Close();

    /// <summary>
    ///     The asynchronous form of <see cref="Dispose" />: closes the gRPC channel this proxy created; an injected
    ///     channel is left open. Lets the proxy be used with <c>await using</c> and disposed by DI scopes that are
    ///     disposed asynchronously.
    /// </summary>
    /// <returns>An already-completed task, or a faulted one when closing the channel failed.</returns>
    /// <remarks>
    ///     <see cref="GrpcChannel" /> has no asynchronous close (it is <see cref="IDisposable" /> only), so the channel
    ///     closes synchronously here, exactly as in <see cref="Dispose" />; this exists so every OptunaSharp storage that
    ///     owns a resource supports both <c>using</c> and <c>await using</c>. A failure is returned through the task
    ///     rather than thrown, as an awaiting caller expects. A second disposal, by either method, does nothing: a
    ///     disposed channel ignores it.
    /// </remarks>
    public ValueTask DisposeAsync()
    {
        try
        {
            Close();
            return default;
        }
        catch (Exception e)
        {
            return ValueTask.FromException(e);
        }
    }

    // ------------------------------------------------------------------ study manipulation

    /// <inheritdoc />
    /// <exception cref="DuplicatedStudyError">Another study already uses the requested name.</exception>
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
    {
        studyName ??= DefaultStudyNamePrefix + Guid.NewGuid();
        var request = new ProtoApi.CreateNewStudyRequest { StudyName = studyName };
        request.Directions.AddRange(directions.Select(GrpcProto.ToProtoDirection));
        try
        {
            return (int)Call((client, options, attempt) =>
            {
                try
                {
                    return client.CreateNewStudy(request, options).StudyId;
                }
                catch (RpcException e) when (attempt > 0 && e.StatusCode == StatusCode.AlreadyExists)
                {
                    // An earlier attempt was carried out after all, most likely. Its study must not be reported as a duplicate.
                    if (CreatedBefore(client, request, options.WithHeaders(null)) is { } studyId)
                        return studyId;
                    throw;
                }
            }, once: true);
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.AlreadyExists)
        {
            throw new DuplicatedStudyError(e.Status.Detail);
        }
    }

    /// <summary>Finds the study that an earlier attempt of the same call has created.</summary>
    /// <param name="client">The client.</param>
    /// <param name="request">The call.</param>
    /// <param name="options">The original deadline and cancellation token, without the mutation id.</param>
    /// <returns>
    ///     Its id, or null when the study of that name is another one: it has other directions, or trials already. A study that somebody
    ///     else created in the same moment, still empty, cannot be told apart, and makes no difference.
    /// </returns>
    /// <exception cref="RpcException">The server does not answer.</exception>
    private static long? CreatedBefore(ProtoApi.StorageService.StorageServiceClient client, ProtoApi.CreateNewStudyRequest request, CallOptions options)
    {
        long studyId = client.GetStudyIdFromName(new ProtoApi.GetStudyIdFromNameRequest { StudyName = request.StudyName }, options).StudyId;
        return client.GetStudyDirections(new ProtoApi.GetStudyDirectionsRequest { StudyId = studyId }, options).Directions.Equals(request.Directions)
               && client.GetTrials(new ProtoApi.GetTrialsRequest { StudyId = studyId, TrialIdGreaterThan = -1 }, options).Trials.Count == 0
            ? studyId
            : null;
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void DeleteStudy(int studyId)
    {
        try
        {
            Call((client, options, attempt) =>
            {
                try
                {
                    return client.DeleteStudy(new ProtoApi.DeleteStudyRequest { StudyId = studyId }, options);
                }
                catch (RpcException e) when (attempt > 0 && e.StatusCode == StatusCode.NotFound)
                {
                    return new ProtoApi.DeleteStudyReply(); // an earlier attempt has deleted it
                }
            }, once: true);
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
        _cache.DeleteStudyCache(studyId);
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetStudyUserAttr(int studyId, string key, object? value)
    {
        var request = new ProtoApi.SetStudyUserAttributeRequest { StudyId = studyId, Key = key, Value = PyJson.Dumps(value) };
        try
        {
            Write((client, options) => client.SetStudyUserAttribute(request, options));
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetStudySystemAttr(int studyId, string key, object? value)
    {
        var request = new ProtoApi.SetStudySystemAttributeRequest { StudyId = studyId, Key = key, Value = PyJson.Dumps(value) };
        try
        {
            Write((client, options) => client.SetStudySystemAttribute(request, options));
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    // ------------------------------------------------------------------ study access

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">No study has the requested name.</exception>
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override int GetStudyIdFromName(string studyName)
    {
        var request = new ProtoApi.GetStudyIdFromNameRequest { StudyName = studyName };
        try
        {
            return (int)Call((client, options, _) => client.GetStudyIdFromName(request, options)).StudyId;
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The study identifier does not exist.</exception>
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override string GetStudyNameFromId(int studyId)
    {
        var request = new ProtoApi.GetStudyNameFromIdRequest { StudyId = studyId };
        try
        {
            return Call((client, options, _) => client.GetStudyNameFromId(request, options)).StudyName;
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override List<StudyDirection> GetStudyDirections(int studyId)
    {
        var request = new ProtoApi.GetStudyDirectionsRequest { StudyId = studyId };
        try
        {
            var response = Call((client, options, _) => client.GetStudyDirections(request, options));
            return response.Directions.Select(GrpcProto.FromProtoDirection).ToList();
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId)
    {
        var request = new ProtoApi.GetStudyUserAttributesRequest { StudyId = studyId };
        try
        {
            var response = Call((client, options, _) => client.GetStudyUserAttributes(request, options));
            var result = new OrderedDict<string, object?>(response.UserAttributes.Count);
            foreach (var (key, value) in response.UserAttributes)
                result[key] = PyJson.Loads(value);
            return result;
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId)
    {
        var request = new ProtoApi.GetStudySystemAttributesRequest { StudyId = studyId };
        try
        {
            var response = Call((client, options, _) => client.GetStudySystemAttributes(request, options));
            var result = new OrderedDict<string, object?>(response.SystemAttributes.Count);
            foreach (var (key, value) in response.SystemAttributes)
                result[key] = PyJson.Loads(value);
            return result;
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override List<FrozenStudy> GetAllStudies()
    {
        var response = Call((client, options, _) => client.GetAllStudies(new ProtoApi.GetAllStudiesRequest(), options));
        var result = new List<FrozenStudy>(response.Studies.Count);
        foreach (var study in response.Studies)
        {
            var userAttrs = new OrderedDict<string, object?>(study.UserAttributes.Count);
            foreach (var (key, value) in study.UserAttributes)
                userAttrs[key] = PyJson.Loads(value);
            var systemAttrs = new OrderedDict<string, object?>(study.SystemAttributes.Count);
            foreach (var (key, value) in study.SystemAttributes)
                systemAttrs[key] = PyJson.Loads(value);
            result.Add(new FrozenStudy(
                studyName: study.StudyName,
                direction: null,
                userAttrs: userAttrs,
                systemAttrs: systemAttrs,
                studyId: (int)study.StudyId,
                directions: study.Directions.Select(GrpcProto.FromProtoDirection).ToList()));
        }
        return result;
    }

    // ------------------------------------------------------------------ trial manipulation

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
    {
        var request = templateTrial is null
            ? new ProtoApi.CreateNewTrialRequest { StudyId = studyId, TemplateTrialIsNone = true }
            : new ProtoApi.CreateNewTrialRequest
            {
                StudyId = studyId,
                TemplateTrial = GrpcProto.ToProtoTrial(templateTrial),
                TemplateTrialIsNone = false,
            };
        // Asked now: once the trial may exist, another thread's read could have brought it into the cache.
        long known = templateTrial is null ? -1 : _cache.GreatestTrialId(studyId);
        bool uncertain = false;
        try
        {
            return (int)Call((client, options, attempt) =>
            {
                // A server that knows the call's id answers a repetition with the first trial. Another one would add the trial
                // again, and an added result would count twice, so it is looked for.
                if (attempt > 0 && templateTrial is not null && CreatedBefore(client, request, known, options.WithHeaders(null)) is { } trialId)
                    return trialId;
                if (attempt == 0 && StudyOperationScope.Current is GrpcStudyOperation grant)
                    grant.Attach(this, "enqueue", studyId, options.Headers!);
                if (uncertain)
                    return GrpcStudyOperation.Recover(_connection.Current.Channel, options.Headers!, WriteOutcome.Create);
                try { return client.CreateNewTrial(request, options).TrialId; }
                catch (RpcException e) when (templateTrial is null && GrpcFailures.Uncertain(e))
                {
                    uncertain = true;
                    throw;
                }
            }, once: true);
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <summary>Finds the trial that an earlier attempt of the same call has created from the same template.</summary>
    /// <param name="client">The client.</param>
    /// <param name="request">The call, with a template.</param>
    /// <param name="known">The greatest trial id of the study that was known before the first attempt.</param>
    /// <param name="options">The original deadline and cancellation token, without the mutation id.</param>
    /// <returns>Its id, or null when no newer trial has the template's content.</returns>
    /// <exception cref="RpcException">The server does not answer, or the study does not exist.</exception>
    private static long? CreatedBefore(
        ProtoApi.StorageService.StorageServiceClient client, ProtoApi.CreateNewTrialRequest request, long known, CallOptions options)
    {
        ProtoApi.Trial template = request.TemplateTrial;
        var newer = client.GetTrials(new ProtoApi.GetTrialsRequest { StudyId = request.StudyId, TrialIdGreaterThan = known }, options);
        foreach (ProtoApi.Trial trial in newer.Trials)
        {
            // MySQL keeps whole seconds of the times, so these are compared apart from the rest.
            var same = new ProtoApi.Trial(trial)
            {
                TrialId = template.TrialId,
                Number = template.Number,
                DatetimeStart = template.DatetimeStart,
                DatetimeComplete = template.DatetimeComplete,
            };
            if (same.Equals(template) && SameMoment(trial.DatetimeStart, template.DatetimeStart)
                                      && SameMoment(trial.DatetimeComplete, template.DatetimeComplete))
                return trial.TrialId;
        }
        return null;

        static bool SameMoment(string stored, string sent)
            => GrpcProto.ParseDatetime(stored) is { } a && GrpcProto.ParseDatetime(sent) is { } b
                ? (a - b).Duration() <= TimeSpan.FromSeconds(1)
                : stored.Length == sent.Length;
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetTrialParam(int trialId, string paramName, double paramValueInternal, BaseDistribution distribution)
    {
        var request = new ProtoApi.SetTrialParameterRequest
        {
            TrialId = trialId,
            ParamName = paramName,
            ParamValueInternal = paramValueInternal,
            Distribution = Distribution.ToJson(distribution),
        };
        try
        {
            Write((client, options) => client.SetTrialParameter(request, options), trialId, stored =>
            {
                if (!stored.Params.TryGetValue(paramName, out double value))
                    return false;
                if (BitConverter.DoubleToInt64Bits(value) != BitConverter.DoubleToInt64Bits(paramValueInternal)
                    || !stored.Distributions.TryGetValue(paramName, out string? json) || json != request.Distribution)
                    throw GrpcStudyOperation.UnknownOutcome();
                return true;
            });
        }
        catch (RpcException e)
        {
            if (e.StatusCode == StatusCode.NotFound)
                throw new KeyError(e.Status.Detail);
            if (e.StatusCode == StatusCode.FailedPrecondition)
                throw new UpdateFinishedTrialError(e.Status.Detail);
            if (e.StatusCode == StatusCode.InvalidArgument)
                throw new ValueError(e.Status.Detail);
            throw;
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
    {
        var request = new ProtoApi.SetTrialStateValuesRequest
        {
            TrialId = trialId,
            State = GrpcProto.ToProtoTrialState(state),
        };
        if (values is not null)
            request.Values.AddRange(values);
        bool uncertainClaim = false;
        try
        {
            return Call((client, options, attempt) =>
            {
                try
                {
                    if (attempt == 0 && StudyOperationScope.Current is GrpcStudyOperation grant)
                        grant.Attach(this, "tell", trialId, options.Headers!);
                    if (uncertainClaim)
                        return GrpcStudyOperation.Recover(_connection.Current.Channel, options.Headers!, WriteOutcome.Claim) != 0;
                    return client.SetTrialStateValues(request, options).TrialUpdated;
                }
                catch (RpcException e) when (state == TrialState.Running && GrpcFailures.Uncertain(e))
                {
                    uncertainClaim = true;
                    throw;
                }
                catch (RpcException e) when (attempt > 0 && e.StatusCode == StatusCode.FailedPrecondition)
                {
                    // The trial is finished. When it holds what this call wrote, an earlier attempt was carried out after all.
                    ProtoApi.Trial stored = client.GetTrial(new ProtoApi.GetTrialRequest { TrialId = trialId }, options.WithHeaders(null)).Trial;
                    if (stored.State == request.State && stored.Values.Equals(request.Values))
                        return true;
                    throw;
                }
            }, once: true);
        }
        catch (RpcException e)
        {
            if (e.StatusCode == StatusCode.NotFound)
                throw new KeyError(e.Status.Detail);
            if (e.StatusCode == StatusCode.FailedPrecondition)
                throw new UpdateFinishedTrialError(e.Status.Detail);
            throw;
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue)
    {
        // The wire field is int64 in Optuna's api.proto, so the full 64-bit step travels as is.
        var request = new ProtoApi.SetTrialIntermediateValueRequest
        {
            TrialId = trialId,
            Step = step,
            IntermediateValue = intermediateValue,
        };
        try
        {
            Write((client, options) => client.SetTrialIntermediateValue(request, options), trialId, stored =>
            {
                if (!stored.IntermediateValues.TryGetValue(step, out double value))
                    return false;
                if (BitConverter.DoubleToInt64Bits(value) != BitConverter.DoubleToInt64Bits(intermediateValue))
                    throw GrpcStudyOperation.UnknownOutcome();
                return true;
            });
        }
        catch (RpcException e)
        {
            if (e.StatusCode == StatusCode.NotFound)
                throw new KeyError(e.Status.Detail);
            if (e.StatusCode == StatusCode.FailedPrecondition)
                throw new UpdateFinishedTrialError(e.Status.Detail);
            throw;
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetTrialUserAttr(int trialId, string key, object? value)
    {
        var request = new ProtoApi.SetTrialUserAttributeRequest { TrialId = trialId, Key = key, Value = PyJson.Dumps(value) };
        try
        {
            Write((client, options) => client.SetTrialUserAttribute(request, options));
        }
        catch (RpcException e)
        {
            if (e.StatusCode == StatusCode.NotFound)
                throw new KeyError(e.Status.Detail);
            if (e.StatusCode == StatusCode.FailedPrecondition)
                throw new UpdateFinishedTrialError(e.Status.Detail);
            throw;
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override void SetTrialSystemAttr(int trialId, string key, object? value)
    {
        var request = new ProtoApi.SetTrialSystemAttributeRequest { TrialId = trialId, Key = key, Value = PyJson.Dumps(value) };
        try
        {
            Write((client, options) => client.SetTrialSystemAttribute(request, options));
        }
        catch (RpcException e)
        {
            if (e.StatusCode == StatusCode.NotFound)
                throw new KeyError(e.Status.Detail);
            if (e.StatusCode == StatusCode.FailedPrecondition)
                throw new UpdateFinishedTrialError(e.Status.Detail);
            throw;
        }
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The requested trial number does not exist in the study.</exception>
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber)
    {
        var request = new ProtoApi.GetTrialIdFromStudyIdTrialNumberRequest { StudyId = studyId, TrialNumber = trialNumber };
        try
        {
            return (int)Call((client, options, _) => client.GetTrialIdFromStudyIdTrialNumber(request, options)).TrialId;
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    // ------------------------------------------------------------------ trial access

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override FrozenTrial GetTrial(int trialId)
    {
        var request = new ProtoApi.GetTrialRequest { TrialId = trialId };
        try
        {
            var response = Call((client, options, _) => client.GetTrial(request, options));
            return GrpcProto.FromProtoTrial(response.Trial);
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            throw new KeyError(e.Status.Detail);
        }
    }

    /// <inheritdoc />
    /// <exception cref="global::Grpc.Core.RpcException">The remote call fails with a status that is not translated into an Optuna storage exception.</exception>
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
    {
        var trials = _cache.GetAllTrials(studyId, states);
        return deepcopy ? trials.Select(t => t.DeepCopy()).ToList() : trials;
    }
}

/// <summary>
///     The client-side trial cache — the port of <c>client.py: GrpcClientCache</c>. Incrementally reads
///     a study's trials from the server: on every refresh it asks only for trials newer than the last
///     finished one (<c>trial_id_greater_than</c>) plus the still-unfinished ones (whose state may have
///     advanced), keeping already-finished trials cached.
/// </summary>
internal sealed class GrpcClientCache
{
    // A stalled RPC should hold up only callers refreshing that study. Entries can be
    // detached while the RPC runs. Its reply belongs only to that particular entry.
    private readonly ConcurrentDictionary<int, GrpcClientCacheEntry> _studies = new();
    private readonly Func<ProtoApi.GetTrialsRequest, string?, (ProtoApi.GetTrialsReply, string?)> _getTrials;

    /// <summary>Creates an incremental trial cache.</summary>
    /// <param name="getTrials">Fetches the updates from the server, and waits for it when it is away.</param>
    internal GrpcClientCache(Func<ProtoApi.GetTrialsRequest, ProtoApi.GetTrialsReply> getTrials)
        : this((request, _) => (getTrials(request), null)) { }

    /// <summary>Creates a cache that can detect a replacement server or history.</summary>
    /// <param name="getTrials">Fetches one update and the optional history token that covers it.</param>
    internal GrpcClientCache(Func<ProtoApi.GetTrialsRequest, string?, (ProtoApi.GetTrialsReply, string?)> getTrials)
        => _getTrials = getTrials;

    /// <summary>Drops locally cached trial state for a deleted study.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    internal void DeleteStudyCache(int studyId)
    {
        _studies.TryRemove(studyId, out _);
    }

    /// <summary>The greatest trial id of a study that the cache has seen, finished or not. Asks no server.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <returns>The id, or -1 when nothing of the study is cached.</returns>
    internal int GreatestTrialId(int studyId)
    {
        if (!_studies.TryGetValue(studyId, out var study))
            return -1;
        // This is only a lower bound for recovering an ambiguous write. Use
        // the last published cursor even if a history RPC is still in flight.
        return study.GreatestTrialId;
    }

    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="states">The allowed trial states, or null to include every state.</param>
    /// <returns>Cached trial snapshots filtered by the requested states after refreshing remote updates.</returns>
    /// <summary>Refreshes the remote trial cache and returns snapshots matching the requested states.</summary>
    internal List<FrozenTrial> GetAllTrials(int studyId, IReadOnlyCollection<TrialState>? states)
    {
        var study = _studies.GetOrAdd(studyId, static _ => new GrpcClientCacheEntry());
        List<FrozenTrial> trials;
        using (MonitorGate.Scope(study))
        {
            ReadTrialsFromRemoteStorage(studyId, study);
            trials = new List<FrozenTrial>(study.Trials.Values);
        }

        // Filters may execute caller code. The snapshots are immutable once published.
        if (states is not null)
            trials.RemoveAll(t => !states.Contains(t.State));
        trials.Sort(static (a, b) => a.Number.CompareTo(b.Number));
        return trials;
    }

    /// <summary>Fetches new and unfinished trials and merges them into the study cache.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="study">The cache entry whose monitor the caller holds.</param>
    private void ReadTrialsFromRemoteStorage(int studyId, GrpcClientCacheEntry study)
    {

        var request = new ProtoApi.GetTrialsRequest
        {
            StudyId = studyId,
            TrialIdGreaterThan = study.LastFinishedTrialId,
        };
        request.IncludedTrialIds.AddRange(study.UnfinishedTrialIds.Select(id => (long)id));

        ProtoApi.GetTrialsReply response;
        try
        {
            (response, string? token) = _getTrials(request, study.HistoryToken);
            if (token != study.HistoryToken)
            {
                // A full response can be empty. Discard the old cursor before the early return.
                study.Trials.Clear();
                study.UnfinishedTrialIds.Clear();
                study.GreatestTrialNumber = study.LastFinishedTrialId = study.GreatestTrialId = -1;
                study.HistoryToken = token;
            }
        }
        catch (RpcException e) when (e.StatusCode == StatusCode.NotFound)
        {
            _studies.TryRemove(new KeyValuePair<int, GrpcClientCacheEntry>(studyId, study));
            throw new KeyError(e.Status.Detail);
        }
        if (response.Trials.Count == 0)
            return;

        int finished = study.LastFinishedTrialId;
        int greatest = study.GreatestTrialId;
        foreach (var trialProto in response.Trials)
        {
            var trial = GrpcProto.FromProtoTrial(trialProto);
            study.Trials[trial.Number] = trial;
            study.GreatestTrialNumber = Math.Max(study.GreatestTrialNumber, trial.Number);
            greatest = Math.Max(greatest, trial.TrialId);
            if (!trial.State.IsFinished())
            {
                study.UnfinishedTrialIds.Add(trial.TrialId);
                continue;
            }
            finished = Math.Max(finished, trial.TrialId);
            study.UnfinishedTrialIds.Remove(trial.TrialId);
        }
        study.GreatestTrialId = greatest;
        // The server may have returned a later completion before an earlier insert became
        // visible. Advancing past the hole would permanently exclude the missing trial.
        if (study.GreatestTrialNumber == study.Trials.Count - 1)
            study.LastFinishedTrialId = finished;
    }
}

/// <summary>Per-study cache entry (Optuna's <c>GrpcClientCacheEntry</c>). Trials are keyed by number.</summary>
internal sealed class GrpcClientCacheEntry
{
    /// <summary>The server history for which the incremental cursor is valid.</summary>
    internal string? HistoryToken { get; set; }
    /// <summary>Highest per-study number received, used to detect gaps before advancing the cursor.</summary>
    internal int GreatestTrialNumber { get; set; } = -1;
    /// <summary>Cached trial snapshots keyed by their per-study number.</summary>
    internal Dictionary<int, FrozenTrial> Trials { get; } = new();
    /// <summary>Identifiers that must be fetched again because their trial state can still change.</summary>
    internal HashSet<int> UnfinishedTrialIds { get; } = new();
    /// <summary>The greatest finished trial identifier already seen by the incremental cache.</summary>
    internal int LastFinishedTrialId { get; set; } = -1;
    /// <summary>The greatest trial identifier already seen, finished or not.</summary>
    internal volatile int GreatestTrialId = -1;
}
