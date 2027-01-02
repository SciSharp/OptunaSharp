using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Internal;
using ServiceStack.Redis;

namespace OptunaSharp.Storages.Journal;

/// <summary>The journal's commands on ServiceStack.Redis: each one borrows a client from the manager and gives it back.</summary>
internal sealed class ServiceStackRedisCommands : IRedisCommands
{
    private readonly IRedisClientsManager _manager;

    // True when a constructor built _manager (a RedisManagerPool) from a URL or endpoint, so that closing the backend must
    // close its pooled connections; false for an injected manager, which stays the caller's.
    private readonly bool _ownsManager;
    private int _disposed;

    /// <summary>Uses a client manager.</summary>
    /// <param name="manager">The manager.</param>
    /// <param name="ownsManager">Whether it is closed with the backend.</param>
    /// <param name="address">The server as the log names it; empty for an application's manager, which does not tell.</param>
    /// <param name="database">The configured database number, when known.</param>
    public ServiceStackRedisCommands(IRedisClientsManager manager, bool ownsManager, string address, long? database = null)
    {
        _manager = manager;
        _ownsManager = ownsManager;
        Address = address;
        Database = database;
    }

    /// <inheritdoc />
    public string Address { get; }

    /// <inheritdoc />
    public bool SupportsCoordination => true;

    /// <inheritdoc />
    public long? Database { get; }

    /// <inheritdoc />
    /// <remarks>
    ///     A caller-supplied manager can retry a command on a new socket before returning control.
    ///     With our own pool, the journal decides how to repeat an operation after a lost reply.
    /// </remarks>
    public bool RepeatsCommands => !_ownsManager;

    /// <inheritdoc />
    /// <remarks>Always 0: the library cannot use a cluster, and only there is this number asked for.</remarks>
    public int Disruptions => 0;

    /// <inheritdoc />
    /// <remarks>
    ///     Through the native call, which returns bytes. <c>ExecLua</c> would decode every record to text and lose the exact bytes by which a
    ///     record is recognized.
    /// </remarks>
    public byte[][] Evaluate(string script, string? route, params byte[][] args)
        => With(client => client.Eval(script, route is null ? 0 : 1, route is null ? args : [Encoding.UTF8.GetBytes(route), .. args]));

    /// <inheritdoc />
    public byte[]? Get(string key) => With(client => client.Get(key));

    /// <inheritdoc />
    /// <remarks>
    ///     By a script and not by <c>MGET</c>: a user who was given the commands that Python's Optuna needs has <c>GET</c> and <c>EVAL</c>, and
    ///     Redis does not count <c>MGET</c> among them. All keys are on one server, because the library cannot use a cluster.
    /// </remarks>
    public byte[]?[] GetMany(IReadOnlyList<string> keys)
        => Evaluate(
            "local found = {} for i, key in ipairs(ARGV) do found[i] = redis.call('get', key) end return found",
            route: null, keys.Select(Encoding.UTF8.GetBytes).ToArray());

    /// <inheritdoc />
    public byte[] GetRange(string key, long start, long end)
        => With(client => client.GetRange(key, checked((int)start), (int)Math.Min(end, int.MaxValue))) ?? [];

    /// <inheritdoc />
    public void Set(string key, byte[] value)
        => With(client =>
        {
            client.Set(key, value);
            return true;
        });

    /// <inheritdoc />
    public bool SetIfAbsent(string key, byte[] value) => With(client => client.SetNX(key, value)) == 1;

    /// <inheritdoc />
    public long Append(string key, byte[] value) => With(client => client.Append(key, value));

    /// <inheritdoc />
    public long Increment(string key) => With(client => client.Incr(key));

    /// <inheritdoc />
    public StorageFailure Classify(Exception failure) => failure switch
    {
        RedisResponseException response => RedisFailures.IsPassing(response.Message) ? StorageFailure.Outage : StorageFailure.Permanent,
        // The pool may wrap a permanent server error in its connection timeout.
        TimeoutException { InnerException: RedisResponseException response } => Classify(response),
        RedisException or TimeoutException or SocketException => StorageFailure.Outage,
        _ => StorageFailure.Permanent,
    };

    /// <inheritdoc />
    /// <remarks>Nothing to do: the pool replaces a client that has met an error, and asks a new server for its role first.</remarks>
    public void Renew()
    {
    }

    /// <inheritdoc />
    public Exception CannotOpen(string server, Exception failure)
    {
        for (Exception? e = failure; e is not null; e = e.InnerException)
        {
            // The library follows none of the redirections by which a cluster sends a client to the node that has a key.
            if (e is RedisResponseException && (RedisFailures.HasCode(e.Message, "MOVED") || RedisFailures.HasCode(e.Message, "ASK") || RedisFailures.HasCode(e.Message, "CROSSSLOT")))
                return new RedisException(
                    $"{server} is a cluster, and ServiceStack.Redis cannot use one: it does not follow a key to the node that has it. Use " +
                    "OptunaSharp.Storage.StackExchange.Redis or OptunaSharp.Storage.NRedisStack with useCluster: true.", failure);
        }
        return failure is RedisException or TimeoutException or SocketException
            ? new RedisException(RedisFailures.CannotOpen(server, failure), failure)
            : failure;
    }

    /// <summary>Closes the client pool when it was built here. Later commands fail then.</summary>
    /// <remarks>Once only, whichever of the two ways of closing comes first; a container may dispose a forwarded registration and the backend itself.</remarks>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0 && _ownsManager)
            _manager.Dispose();
    }

    /// <summary>Closes the client pool when it was built here, without holding a thread meanwhile.</summary>
    /// <returns>A task that ends when it is closed.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0 || !_ownsManager)
            return;
        // The pool built here (RedisManagerPool) implements IAsyncDisposable, but the interface it is held
        // through (IRedisClientsManager) does not, so the instance is tested. A manager without an async close is
        // closed synchronously instead, so disposal never silently skips it.
        if (_manager is IAsyncDisposable asyncManager)
            await asyncManager.DisposeAsync().ConfigureAwait(false);
        else
            _manager.Dispose();
    }

    /// <summary>Runs a command on a borrowed client.</summary>
    /// <typeparam name="T">The command's result.</typeparam>
    /// <param name="command">The command.</param>
    /// <returns>The result.</returns>
    /// <exception cref="ObjectDisposedException">The backend has closed the client pool it built.</exception>
    private T With<T>(Func<IRedisNativeClient, T> command)
    {
        using IRedisClient client = Borrow();
        if (!_ownsManager)
            return command((IRedisNativeClient)client);

        // A retry inside a synchronous command would reopen the socket through
        // BeginConnect and dispose a potentially shared wait handle. Let the journal
        // reconcile a lost reply and retry on a fresh client from ConnectionResolver.
        var pooled = (RedisClient)client;
        int retry = pooled.RetryTimeout;
        int idle = pooled.IdleTimeOutSecs;
        try
        {
            // Perform the normal idle check here so a stale socket can be retired
            // instead of reconnected by the same synchronous path.
            if (!pooled.HasConnected || (pooled.LastConnectedSecs > idle && !pooled.IsSocketConnected()))
            {
                pooled.DeactivatedAt = DateTime.UtcNow;
                throw new RedisException("The pooled Redis connection closed while idle.");
            }
            pooled.RetryTimeout = 0;
            pooled.IdleTimeOutSecs = int.MaxValue;
            return command(pooled);
        }
        finally
        {
            pooled.IdleTimeOutSecs = idle;
            pooled.RetryTimeout = retry;
        }
    }

    /// <summary>
    ///     Borrows a client from the manager, refusing once the backend has closed a pool it owns.
    /// </summary>
    /// <returns>A pooled client; disposing it returns it to the pool.</returns>
    /// <exception cref="ObjectDisposedException">The backend has closed the client pool it built.</exception>
    /// <remarks>
    ///     Refuse new commands as soon as the owned backend begins closing. An injected manager is the caller's
    ///     to close, and a backend over one keeps using it after the backend's own disposal.
    /// </remarks>
    private IRedisClient Borrow()
    {
        if (_ownsManager && Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(ServiceStackJournalRedisBackend), "This backend closed the Redis client pool it owned.");
        return _manager.GetClient();
    }
}
