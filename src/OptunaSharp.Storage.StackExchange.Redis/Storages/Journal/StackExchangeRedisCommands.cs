using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Net;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Internal;
using StackExchange.Redis;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The journal's commands on StackExchange.Redis. The NRedisStack package compiles this file too, because NRedisStack is a layer over the
///     same library.
/// </summary>
internal sealed class StackExchangeRedisCommands : IRedisCommands, IDisposable, IAsyncDisposable
{
    /// <summary>Opens an owned connection after installing the initial connection observers.</summary>
    /// <param name="options">The provider's configuration, which may be reused for reconnects.</param>
    /// <returns>The connected or reconnecting multiplexer.</returns>
    internal static ConnectionMultiplexer Open(ConfigurationOptions options)
    {
        // Both supported client versions start sockets before registering the tasks that
        // observe their first result. A fast refusal can beat registration and
        // leave the whole connect timeout to expire. For the standard one-attempt
        // path, defer socket startup until ConnectAsync has registered the observers.
        // Preserve application-provided transports and asynchronous DNS resolution.
        if (options.Tunnel is null && !options.ResolveDns && options.ConnectRetry == 1
            && string.IsNullOrEmpty(options.ServiceName))
        {
            var copy = options.Clone();
            var startup = new InitialConnectGate();
            copy.Tunnel = startup;
            Task<ConnectionMultiplexer> pending;
            try
            {
                pending = ConnectionMultiplexer.ConnectAsync(copy);
            }
            finally
            {
                startup.Ready.TrySetResult();
            }
            return pending.GetAwaiter().GetResult();
        }
        return ConnectionMultiplexer.Connect(options);
    }

    /// <summary>Delays only the first socket attempts. Reconnects see a completed task.</summary>
    private sealed class InitialConnectGate : StackExchange.Redis.Configuration.Tunnel
    {
        /// <summary>Completed when the client has installed its initial connection observers.</summary>
        internal readonly TaskCompletionSource Ready = new(TaskCreationOptions.RunContinuationsAsynchronously);

        /// <inheritdoc />
        public override ValueTask BeforeSocketConnectAsync(EndPoint endPoint, ConnectionType connectionType,
            System.Net.Sockets.Socket? socket, CancellationToken cancellationToken) => new(Ready.Task);
    }

    private readonly object _gate = new();
    private readonly Func<IConnectionMultiplexer>? _connect;
    private IConnectionMultiplexer _connection;
    private long _renewed; // Stopwatch ticks
    private int _disruptions = -1; // below 0 until somebody asks for it
    private int _disposed;

    /// <summary>Opens a connection of its own, which is closed with this object and replaced when it leads to a demoted server.</summary>
    /// <param name="connect">Opens the connection; called once here, and again by <see cref="Renew" />.</param>
    public StackExchangeRedisCommands(Func<IConnectionMultiplexer> connect)
    {
        _connect = connect;
        _connection = RetryWindow.Poll(connect, error => Classify(error) == StorageFailure.Outage);
        Address = Name(_connection);
    }

    /// <summary>Uses a connection of the application's, which stays open and is never replaced.</summary>
    /// <param name="connection">The connection.</param>
    public StackExchangeRedisCommands(IConnectionMultiplexer connection)
    {
        _connection = connection;
        Address = Name(connection);
    }

    /// <inheritdoc />
    public string Address { get; }

    /// <inheritdoc />
    public bool SupportsCoordination => true;

    /// <inheritdoc />
    public long? Database => Db.Database;

    /// <inheritdoc />
    public bool RepeatsCommands => false;

    /// <inheritdoc />
    /// <remarks>
    ///     The counting begins with the first question, so that only a journal that needs it listens to the connection: an application's
    ///     connection would otherwise keep every backend alive that was ever made on it and not disposed.
    /// </remarks>
    public int Disruptions
    {
        get
        {
            if (Volatile.Read(ref _disruptions) < 0)
            {
                lock (_gate)
                {
                    if (_disruptions < 0 && _disposed == 0)
                    {
                        Listen(_connection, true);
                        Volatile.Write(ref _disruptions, 0);
                    }
                }
            }
            return Volatile.Read(ref _disruptions);
        }
    }

    private IDatabase Db => Volatile.Read(ref _connection).GetDatabase();

    /// <inheritdoc />
    public byte[][] Evaluate(string script, string? route, params byte[][] args)
        => (byte[][])Db.ScriptEvaluate(
            script,
            route is null ? Array.Empty<RedisKey>() : new RedisKey[] { route },
            Array.ConvertAll(args, arg => (RedisValue)arg))!;

    /// <inheritdoc />
    public byte[]? Get(string key) => Db.StringGet(key);

    /// <inheritdoc />
    public byte[]?[] GetMany(IReadOnlyList<string> keys)
    {
        // One command per key, sent together. A cluster refuses a single command whose keys belong to different nodes.
        IDatabase db = Db;
        Task<RedisValue>[] replies = keys.Select(key => db.StringGetAsync(key)).ToArray();
        try
        {
            db.WaitAll(replies);
        }
        catch (AggregateException e) when (e.InnerException is not null)
        {
            ExceptionDispatchInfo.Capture(e.InnerException).Throw(); // as a single command would have reported it
        }
        return Array.ConvertAll(replies, reply => (byte[]?)reply.Result);
    }

    /// <inheritdoc />
    public byte[] GetRange(string key, long start, long end) => (byte[]?)Db.StringGetRange(key, start, end) ?? Array.Empty<byte>();

    /// <inheritdoc />
    public void Set(string key, byte[] value) => Db.StringSet(key, value);

    /// <inheritdoc />
    public bool SetIfAbsent(string key, byte[] value) => Db.StringSet(key, value, when: When.NotExists);

    /// <inheritdoc />
    public long Append(string key, byte[] value) => Db.StringAppend(key, value);

    /// <inheritdoc />
    public long Increment(string key) => Db.StringIncrement(key);

    /// <inheritdoc />
    public StorageFailure Classify(Exception failure)
    {
        switch (failure)
        {
            case RedisServerException server:
                return RedisFailures.IsPassing(server.Message) ? StorageFailure.Outage : StorageFailure.Permanent;
            case RedisConnectionException or TimeoutException:
                // A wrong password and a certificate that is not trusted are reported as missing connections, with the reason further inside.
                // Waiting does not help against them.
                for (Exception? e = failure; e is not null; e = e.InnerException)
                    if (e is RedisConnectionException { FailureType: ConnectionFailureType.AuthenticationFailure })
                        return StorageFailure.Permanent;
                return StorageFailure.Outage;
            // Another thread has just replaced the connection (Renew), and this command still had the old one.
            case ObjectDisposedException when _connect is not null && Volatile.Read(ref _disposed) == 0:
                return StorageFailure.Outage;
            default:
                return StorageFailure.Permanent;
        }
    }

    /// <inheritdoc />
    /// <remarks>
    ///     The library keeps a healthy connection to a server that has become a replica, keeps a silent one until the operating system gives it up
    ///     after many minutes, and looks the server's name up again only for a new one. So the whole connection is replaced, at most every
    ///     two seconds.
    /// </remarks>
    public void Renew()
    {
        if (_connect is null)
            return;
        lock (_gate)
        {
            if (Volatile.Read(ref _disposed) != 0 || (_renewed != 0 && Stopwatch.GetElapsedTime(_renewed) < TimeSpan.FromSeconds(2)))
                return;
            _renewed = Stopwatch.GetTimestamp();
            IConnectionMultiplexer old = _connection, renewed = _connect();
            if (_disruptions >= 0)
            {
                Listen(old, false);
                Listen(renewed, true);
                Interlocked.Increment(ref _disruptions);
            }
            Volatile.Write(ref _connection, renewed);
            // Other storages on this backend may be in the middle of a command on the old one. They meet a closed connection, which is an
            // outage like any other, and go on with the new one.
            old.Dispose();
        }
    }

    /// <inheritdoc />
    public Exception CannotOpen(string server, Exception failure)
    {
        if (failure is not (RedisException or TimeoutException))
            return failure;
        // The library begins to connect anew as soon as an attempt has failed, and forgets the reason for that moment. A little later it knows it
        // again, from the next attempt.
        for (int i = 0; i < 10 && failure is RedisConnectionException { InnerException: null }; i++)
        {
            if (StorageOutage.StartupTolerance == TimeSpan.Zero || StorageOutage.DefaultTolerance == TimeSpan.Zero
                || RetryWindow.Remaining <= TimeSpan.FromMilliseconds(50) || !OutageWatch.Sleep(TimeSpan.FromMilliseconds(50)))
                break;
            try
            {
                Db.Ping();
                break; // it has only just connected; the caller had the bad luck of the first moment and is told so
            }
            catch (RedisConnectionException e)
            {
                failure = e;
            }
            catch (Exception e) when (e is RedisException or TimeoutException)
            {
                break;
            }
        }
        return new RedisConnectionException(
            (failure as RedisConnectionException)?.FailureType ?? ConnectionFailureType.UnableToConnect, RedisFailures.CannotOpen(server, failure), failure);
    }

    /// <summary>Closes the connection when it was opened here. The caller makes sure that it happens once.</summary>
    public void Dispose()
    {
        if (Close() is { } connection)
            connection.Dispose();
    }

    /// <summary>Closes the connection when it was opened here, without holding a thread meanwhile.</summary>
    /// <returns>A task that ends when it is closed.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Close() is { } connection)
            await connection.DisposeAsync().ConfigureAwait(false);
    }

    /// <summary>Lets go of the connection.</summary>
    /// <returns>The connection to dispose, or null when it is the application's, or gone already.</returns>
    private IConnectionMultiplexer? Close()
    {
        lock (_gate)
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return null;
            if (_disruptions >= 0)
                Listen(_connection, false); // an application's connection lives on and must not keep this object alive
            return _connect is null ? null : _connection;
        }
    }

    /// <summary>Begins or ends counting a connection's disturbances.</summary>
    /// <param name="connection">The connection.</param>
    /// <param name="on">Whether to begin.</param>
    private void Listen(IConnectionMultiplexer connection, bool on)
    {
        if (on)
        {
            connection.ConnectionFailed += OnConnectionEvent;
            connection.ConnectionRestored += OnConnectionEvent;
            connection.ConfigurationChanged += OnConfigurationChanged;
        }
        else
        {
            connection.ConnectionFailed -= OnConnectionEvent;
            connection.ConnectionRestored -= OnConnectionEvent;
            connection.ConfigurationChanged -= OnConfigurationChanged;
        }
    }

    /// <summary>Counts a connection that broke or came back: what the server holds has to be compared with what was read.</summary>
    /// <param name="sender">The connection; there is only one.</param>
    /// <param name="e">Which server and why; it does not matter here.</param>
    private void OnConnectionEvent(object? sender, ConnectionFailedEventArgs e) => Interlocked.Increment(ref _disruptions);

    /// <summary>Counts a change of roles, as after a failover that broke no connection: the new master may lack the last records.</summary>
    /// <param name="sender">The connection; there is only one.</param>
    /// <param name="e">The server that reported it; it does not matter here.</param>
    private void OnConfigurationChanged(object? sender, EndPointEventArgs e) => Interlocked.Increment(ref _disruptions);

    /// <summary>The servers of a connection as the log names them.</summary>
    /// <param name="connection">The connection.</param>
    /// <returns>The first server, and how many others there are.</returns>
    private static string Name(IConnectionMultiplexer connection)
    {
        EndPoint[] servers = connection.GetEndPoints(configuredOnly: true);
        if (servers.Length == 0)
            return "";
        string first = servers[0] is DnsEndPoint dns
            ? string.Create(CultureInfo.InvariantCulture, $"{dns.Host}:{dns.Port}")
            : servers[0].ToString() ?? "";
        return servers.Length == 1 ? first : string.Create(CultureInfo.InvariantCulture, $"{first} and {servers.Length - 1} more");
    }
}
