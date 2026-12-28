using System;
using System.Diagnostics;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;
using Grpc.Net.Client;
using OptunaSharp.Internal;             // MonitorGate
using OptunaSharp.Logging;
using ProtoApi = global::OptunaSharp.Storages.Grpc.Protobuf;

namespace OptunaSharp.Storages.Grpc;

/// <summary>How a client finds out, while it waits for an answer, that the server is no longer there.</summary>
/// <param name="Delay">After how long without a word from the server the client asks whether it is still there.</param>
/// <param name="Timeout">How long it waits for the answer to that before it gives the connection up.</param>
/// <remarks>
///     Without pings a client whose server's machine died, or whose packets a firewall drops, waits until the operating system gives
///     up on the connection: 941 seconds, measured, with not a word in the log.
/// </remarks>
internal readonly record struct PingRhythm(TimeSpan Delay, TimeSpan Timeout)
{
    /// <summary>
    ///     The usual rhythm: a dead server is noticed within 40 seconds or so. The timeout is grpc's own default, long enough for a
    ///     server that is short of processor time.
    /// </summary>
    internal static readonly PingRhythm Usual = new(TimeSpan.FromSeconds(20), TimeSpan.FromSeconds(20));

    /// <summary>The rhythm for a server that objects to the usual one: just above the five minutes that grpc's own server asks for.</summary>
    internal static readonly PingRhythm Rare = new(TimeSpan.FromSeconds(330), TimeSpan.FromSeconds(20));
}

/// <summary>
///     The connection of a <see cref="GrpcStorageProxy" /> to its server: builds the channel with settings that suit workers which
///     run for days, or uses one that the application has built.
/// </summary>
/// <remarks>
///     Settings of the caller's own are never overruled. What is filled in where the caller has set nothing: replies of any size, pings,
///     a time limit for connecting, short waits between attempts to connect, and no detour through a forward proxy that .NET could not
///     take anyway.
/// </remarks>
internal sealed class ProxyConnection : IDisposable
{
    // Connecting to a machine that is gone otherwise takes the operating system's two minutes, and as long for the next attempt
    // after the address has moved to another machine.
    private static readonly TimeSpan _connectTimeout = TimeSpan.FromSeconds(10);

    // The library doubles its waits up to two minutes, and every call in between fails at once: a server that is back would not be
    // noticed for that long.
    private static readonly TimeSpan _firstReconnect = TimeSpan.FromSeconds(0.5), _maxReconnect = TimeSpan.FromSeconds(2);

    // What the library's options say when nobody has touched them.
    private static readonly GrpcChannelOptions _untouched = new();

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages");

    private readonly object _gate = new();
    private readonly GrpcChannel _first;
    private readonly bool _ownsChannel;
    private readonly Func<PingRhythm, GrpcChannel>? _connect; // null when the pings are the caller's business
    private volatile Link _link;
    private bool _disposed;

    /// <summary>One channel and its generated client. An operation keeps the one it started with for the length of one attempt.</summary>
    /// <param name="Channel">The channel.</param>
    /// <param name="Client">The client on it.</param>
    internal sealed record Link(GrpcChannel Channel, ProtoApi.StorageService.StorageServiceClient Client);

    /// <summary>Uses a channel that the application has built and keeps.</summary>
    /// <param name="channel">The channel; it is not closed with this connection.</param>
    internal ProxyConnection(GrpcChannel channel)
        : this(channel, ownsChannel: false, connect: null, channel.Target)
    {
    }

    /// <summary>Shared by both ways in.</summary>
    /// <param name="channel">The channel to begin with.</param>
    /// <param name="ownsChannel">Whether it is closed with this connection.</param>
    /// <param name="connect">Builds the same channel with other pings, or null.</param>
    /// <param name="address">Host and port for the log.</param>
    private ProxyConnection(GrpcChannel channel, bool ownsChannel, Func<PingRhythm, GrpcChannel>? connect, string address)
    {
        _first = channel;
        _ownsChannel = ownsChannel;
        _connect = connect;
        _link = new Link(channel, new ProtoApi.StorageService.StorageServiceClient(channel));
        Server = address.Length > 0 ? "Storage server at " + address : "Storage server";
        if (channel.Target.Length > 0)
            CoordinationKey = StudyOperationScope.Key("grpc", channel.Target);
    }

    /// <summary>What the log calls the server: its host and port, never a password.</summary>
    internal string Server { get; }

    /// <summary>The stable channel target used by local workers across reconnects.</summary>
    internal string? CoordinationKey { get; }

    /// <summary>The channel in use and its client.</summary>
    internal Link Current => _link;

    /// <summary>
    ///     Connects to <c>host:port</c> as Python's <c>create_insecure_channel</c> does: cleartext, replies of any size.
    /// </summary>
    /// <param name="address">The address with its <c>http</c> scheme.</param>
    /// <param name="configure">The caller's changes to the options, or null.</param>
    /// <param name="pings">How often to ask whether the server is still there.</param>
    /// <returns>The connection; nothing is sent before the first call.</returns>
    internal static ProxyConnection Insecure(string address, Action<GrpcChannelOptions>? configure, PingRhythm pings)
    {
        var options = new GrpcChannelOptions
        {
            Credentials = ChannelCredentials.Insecure,
            MaxReceiveMessageSize = null,   // Optuna: grpc.max_receive_message_length = -1 (unlimited)
            InitialReconnectBackoff = _firstReconnect,
            MaxReconnectBackoff = _maxReconnect,
        };
        configure?.Invoke(options);
        return Open(new Uri(address), options, pings);
    }

    /// <summary>Connects to any address with the caller's options, completed where the caller has left the library's defaults.</summary>
    /// <param name="address">The address.</param>
    /// <param name="given">The caller's options; the object itself is not changed.</param>
    /// <returns>The connection; nothing is sent before the first call.</returns>
    internal static ProxyConnection To(string address, GrpcChannelOptions given)
        => Open(new Uri(address), Complete(given), PingRhythm.Usual);

    /// <summary>Copies the caller's options and fills in what the caller has not set.</summary>
    /// <param name="given">The caller's options.</param>
    /// <returns>Options of our own, so that an object the caller uses for several channels does not change under it.</returns>
    internal static GrpcChannelOptions Complete(GrpcChannelOptions given)
    {
        // The two waits belong together, so a caller who has set one keeps both.
        bool ownWaits = given.InitialReconnectBackoff != _untouched.InitialReconnectBackoff
                        || given.MaxReconnectBackoff != _untouched.MaxReconnectBackoff;
        return new GrpcChannelOptions
        {
            Credentials = given.Credentials,
            MaxSendMessageSize = given.MaxSendMessageSize,
            // The library's 4 MB hold for some hundred trials with a few attributes. A study outgrows them while its workers run, and
            // from then on no new worker can open it. Python's client has no limit.
            MaxReceiveMessageSize = given.MaxReceiveMessageSize == _untouched.MaxReceiveMessageSize ? null : given.MaxReceiveMessageSize,
            MaxRetryAttempts = given.MaxRetryAttempts,
            MaxRetryBufferSize = given.MaxRetryBufferSize,
            MaxRetryBufferPerCallSize = given.MaxRetryBufferPerCallSize,
            CompressionProviders = given.CompressionProviders,
            LoggerFactory = given.LoggerFactory,
            HttpClient = given.HttpClient,
            HttpHandler = given.HttpHandler,
            DisposeHttpClient = given.DisposeHttpClient,
            ThrowOperationCanceledOnCancellation = given.ThrowOperationCanceledOnCancellation,
            UnsafeUseInsecureChannelCallCredentials = given.UnsafeUseInsecureChannelCallCredentials,
            ServiceConfig = given.ServiceConfig,
            DisableResolverServiceConfig = given.DisableResolverServiceConfig,
            InitialReconnectBackoff = ownWaits ? given.InitialReconnectBackoff : _firstReconnect,
            MaxReconnectBackoff = ownWaits ? given.MaxReconnectBackoff : _maxReconnect,
            ServiceProvider = given.ServiceProvider,
            HttpVersion = given.HttpVersion,
            HttpVersionPolicy = given.HttpVersionPolicy,
        };
    }

    /// <summary>Builds the channel, over a handler of our own unless the caller has brought one.</summary>
    /// <param name="address">The server's address.</param>
    /// <param name="options">Options that belong to this connection.</param>
    /// <param name="pings">How often to ask whether the server is still there.</param>
    /// <returns>The connection.</returns>
    private static ProxyConnection Open(Uri address, GrpcChannelOptions options, PingRhythm pings)
    {
        // host:port, or for an address with a resolver of its own (dns:///storage:13000) what the caller wrote, without credentials
        string name = address.Authority.Length > 0 ? address.Authority : address.GetComponents(UriComponents.Path, UriFormat.Unescaped);
        if (options.HttpHandler is not null || options.HttpClient is not null)
            return new ProxyConnection(GrpcChannel.ForAddress(address, options), ownsChannel: true, connect: null, name);

        GrpcChannel Connect(PingRhythm rhythm)
        {
            options.HttpHandler = CreateHandler(address, IsCleartext(address, options), rhythm);
            options.DisposeHttpClient = true; // the handler goes with its channel
            return GrpcChannel.ForAddress(address, options);
        }
        return new ProxyConnection(Connect(pings), ownsChannel: true, Connect, name);
    }

    /// <summary>Whether a channel to an address is without TLS.</summary>
    /// <param name="address">The address.</param>
    /// <param name="options">The channel's options, whose credentials decide when the scheme does not.</param>
    /// <returns><c>true</c> for cleartext HTTP/2.</returns>
    private static bool IsCleartext(Uri address, GrpcChannelOptions options)
        => address.Scheme == Uri.UriSchemeHttp
           || (address.Scheme != Uri.UriSchemeHttps && options.Credentials == ChannelCredentials.Insecure);

    /// <summary>Creates the HTTP handler of a channel.</summary>
    /// <param name="address">The server's address.</param>
    /// <param name="cleartext">Whether the channel is without TLS.</param>
    /// <param name="pings">How often to ask whether the server is still there.</param>
    /// <returns>The handler; its channel disposes it.</returns>
    internal static SocketsHttpHandler CreateHandler(Uri address, bool cleartext, PingRhythm pings)
    {
        var handler = new SocketsHttpHandler
        {
            EnableMultipleHttp2Connections = true,   // as the library's own: one connection carries a hundred calls at a time
            ConnectTimeout = _connectTimeout,
            KeepAlivePingDelay = pings.Delay,
            KeepAlivePingTimeout = pings.Timeout,
            // Only while a call is under way. An idle connection needs no asking after: it is replaced after a minute anyway.
            KeepAlivePingPolicy = HttpKeepAlivePingPolicy.WithActiveRequests,
        };
        if (cleartext)
        {
            // Many company networks set http_proxy in every container. .NET cannot speak cleartext HTTP/2 through such a proxy: every
            // call failed with a sentence about HTTP versions, for a server in the same cluster, whose short name no_proxy had missed.
            handler.UseProxy = false;
        }
        else if (IsProxied(address))
        {
            // The library connects by itself, to be able to balance the load between several addresses, and that breaks the tunnel
            // through the proxy (grpc-dotnet issue 2791). With this switch of its own it leaves connecting to .NET, which can do it.
            handler.Properties["__GrpcLoadBalancingDisabled"] = true;
        }
        return handler;
    }

    /// <summary>Whether .NET would send requests for an address through a forward proxy (<c>https_proxy</c>, or the system's settings).</summary>
    /// <param name="address">The server's address.</param>
    /// <returns><c>false</c> for an address without TLS or with a resolver of its own, and where <c>no_proxy</c> names the server.</returns>
    private static bool IsProxied(Uri address)
        => address.Scheme == Uri.UriSchemeHttps
           && !HttpClient.DefaultProxy.IsBypassed(address)
           && HttpClient.DefaultProxy.GetProxy(address) is { } proxy && proxy != address;

    /// <summary>
    ///     Has a channel that waits before its next attempt to connect make that attempt now, because a call is about to need it.
    ///     A channel that the application has built may have doubled its waits up to two minutes.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The connection is closed.</exception>
    internal void Hurry()
    {
        try
        {
            using var asked = new CancellationTokenSource();
            // The channel gets the request before this returns; the call that follows waits for the result.
            _ = _link.Channel.ConnectAsync(asked.Token);
            asked.Cancel();
        }
        catch (InvalidOperationException e) when (e is not ObjectDisposedException)
        {
            // A channel over an HttpClient or a handler that connects by itself. It tries again with each call.
        }
    }

    /// <summary>Goes on with rare pings after the server has objected to the usual ones. Does nothing for pings of the caller's own.</summary>
    /// <param name="used">The channel that met the objection; another call may have replaced it already.</param>
    /// <remarks>
    ///     The first channel stays open until the connection is disposed: calls of other threads may be under way on it. Its
    ///     connection to the server is closed, so it costs nothing.
    /// </remarks>
    internal void PingLessOften(Link used)
    {
        if (_connect is null || used.Channel != _first)
            return;
        lock (_gate)
        {
            if (_link != used || _disposed)
                return;
            GrpcChannel channel = _connect(PingRhythm.Rare);
            _link = new Link(channel, new ProtoApi.StorageService.StorageServiceClient(channel));
        }
        _logger.Debug($"{Server} objects to pings during a long call; from now on it is asked every few minutes only.");
    }

    /// <summary>Waits until the server answers.</summary>
    /// <param name="timeout">How long; <see cref="Timeout.InfiniteTimeSpan" /> for as long as it takes.</param>
    /// <exception cref="TimeoutException">
    ///     The time is up. The inner exception says what was in the way: what the last attempt met, or an earlier one when the end of
    ///     the time cut the last one short.
    /// </exception>
    /// <exception cref="ObjectDisposedException">The connection is closed.</exception>
    /// <remarks>
    ///     It asks for a study that cannot exist, and takes any answer for one. An open connection would say less: an ingress accepts
    ///     connections also when no server stands behind it.
    /// </remarks>
    internal void WaitReady(TimeSpan timeout)
    {
        long started = Stopwatch.GetTimestamp();
        bool forEver = timeout == Timeout.InfiniteTimeSpan;
        var question = new ProtoApi.GetStudyNameFromIdRequest { StudyId = -1 };
        RpcException? failure = null;
        while (true)
        {
            try
            {
                OutageWatch.CurrentStop.ThrowIfCancellationRequested();
                _link.Client.GetStudyNameFromId(question, deadline: forEver ? null : DateTime.UtcNow + (timeout - Stopwatch.GetElapsedTime(started)),
                    cancellationToken: OutageWatch.CurrentStop);
                return;
            }
            catch (RpcException e) when (GrpcFailures.IsAnswer(e) && !OutageWatch.CurrentStop.IsCancellationRequested)
            {
                return;
            }
            catch (RpcException e)
            {
                // The attempt that the end of the time cuts short says only that. One before it has met what was in the way, which
                // happens often on Windows: a refused connection takes two seconds there.
                if (failure is null || e.StatusCode != StatusCode.DeadlineExceeded)
                    failure = e;
            }
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            TimeSpan pause = TimeSpan.FromSeconds(0.25);
            if (!forEver && timeout - Stopwatch.GetElapsedTime(started) <= pause)
                throw new TimeoutException("GRPC connection timeout", failure);
            RetryWindow.Pause(pause); // without Python's GIL, if this thread has it
            Hurry();
        }
    }

    /// <summary>Closes the channels that this connection has built.</summary>
    public void Dispose()
    {
        lock (_gate)
            _disposed = true;
        if (!_ownsChannel)
            return;
        _first.Dispose();
        _link.Channel.Dispose(); // the same one, unless the pings were changed; a second time does nothing
    }
}
