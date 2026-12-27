using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using NumSharp;                     // ValueError
using OptunaSharp.Collections;      // OrderedDict<,>
using OptunaSharp.Internal;         // PyJson, OptunaWarnings / WarningCategory
using ServiceStack.Redis;
using SsRedisEndpoint = ServiceStack.Redis.RedisEndpoint;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     Redis journal-log backend on <b>ServiceStack.Redis</b>. A port of Optuna's
///     <c>optuna/storages/journal/_redis.py: JournalRedisBackend</c> (experimental since Optuna 3.1.0),
///     one of three interchangeable client backends. All three use the shared
///     <see cref="RedisJournalProtocol" /> key layout + Core's <c>PyJson</c>, so a study is
///     byte-identical across them and byte-compatible with Python Optuna over the same Redis — here the
///     client is ServiceStack.Redis' <see cref="IRedisClient" /> (pooled via an
///     <see cref="IRedisClientsManager" />; raw string/EVAL/byte commands, no typed serialization).
///
///     <para>Beyond Optuna's URL-only constructor, this backend lets you drive ServiceStack.Redis on
///     its own terms — hand in an <see cref="IRedisClientsManager" /> you already built (any manager
///     type, pool config and lifetime — shared across your app or DI-managed; the full-control path),
///     pass a ServiceStack.Redis <see cref="SsRedisEndpoint" />, or keep the URL and mutate the derived
///     endpoint through a callback. The on-wire journal format is fixed by
///     <see cref="RedisJournalProtocol" /> regardless of how you connect, so byte-compatibility holds
///     however you configure the client.</para>
///
///     <para>ServiceStack specifics for the URL/endpoint/callback paths (they build a
///     <see cref="RedisManagerPool" /> that serves the endpoint object itself): every pooled client copies
///     the endpoint's host, port, <c>Ssl</c>, <c>Db</c>, <c>Password</c>, <c>Username</c>, <c>Client</c>
///     name and its connect/send/receive timeouts; a URL's timeouts default to redis-py's 5 seconds. The
///     endpoint's <c>NamespacePrefix</c> must be left unset (use this backend's <c>prefix</c> parameter — a
///     namespace prefix would diverge from the shared key layout). ServiceStack.Redis cannot honor some of
///     a URL's settings per connection (RESP3, a user name without a password, certificate settings beyond
///     the default check, a minimum TLS version); those raise <see cref="NotSupportedException" />. For
///     anything more, inject a fully-built <see cref="IRedisClientsManager" />.</para>
///
///     <para><b>License:</b> ServiceStack.Redis is commercially licensed (its free tier is
///     request-quota-limited). Prefer the MIT <c>StackExchange</c>/<c>NRedisStack</c> backends unless
///     your app already standardizes on ServiceStack.</para>
/// </summary>
public class ServiceStackJournalRedisBackend : JournalRedisBackend, IDisposable, IAsyncDisposable
{
    private readonly ServiceStackRedisCommands _commands;

    // ---------------------------------------------------------------- construction
    //
    // Four ways in, from "just give it a URL" (Optuna-identical) to "here is the client manager I
    // already built". The IRedisClientsManager overload is the full-control path — your choice of manager
    // (RedisManagerPool / PooledRedisClientManager / BasicRedisClientManager) with any pool config, and
    // any timeouts/retry via RedisConfig. The endpoint/callback overloads are a convenience over
    // RedisManagerPool: every pooled client copies the endpoint's routing, auth, client name and
    // timeouts (see the type-level remarks).

    /// <summary>Connects from a <c>redis-py</c>-style URL — the Optuna-identical entry point.</summary>
    /// <param name="url">URL of the redis storage (ie: <c>redis://localhost:6379</c>); <c>redis://</c>
    ///   and <c>rediss://</c> (TLS) are accepted (ServiceStack.Redis does not support unix sockets). It is
    ///   read exactly as <c>redis-py</c>'s <c>Redis.from_url</c> reads it, query options included
    ///   (<c>socket_timeout</c>, <c>client_name</c>, …; see <see cref="RedisUrl" />); for
    ///   ServiceStack.Redis-specific options use one of the other constructors.</param>
    /// <param name="useCluster">Whether the server is a Redis Cluster. It can have one node only: ServiceStack.Redis does not follow a
    ///   key to the node that has it, and opening a storage on a larger one fails with a message that says so.</param>
    /// <param name="prefix">Prefix of the preserved keys.</param>
    /// <exception cref="ValueError">A URL redis-py rejects, with redis-py's message (see <see cref="RedisUrl.Parse" />), or a <c>unix://</c> URL.</exception>
    /// <exception cref="TypeError">A query argument redis-py's connection class does not take, with redis-py's message.</exception>
    /// <exception cref="NumSharp.OverflowError">A timeout or TLS version too large for Python, with Python's class and message.</exception>
    /// <exception cref="NotSupportedException">A query argument no .NET client can honor, or one ServiceStack.Redis cannot (see the type-level remarks).</exception>
    /// <remarks>The backend owns the client pool it builds here: <see cref="Dispose" /> closes it.</remarks>
    public ServiceStackJournalRedisBackend(string url, bool useCluster = false, string prefix = "")
        : this(Open(ToServiceStackEndpoint(RedisUrl.Parse(url))), useCluster, prefix)
    {
    }

    /// <summary>
    ///     Connects from a <c>redis-py</c>-style URL, then hands you the derived ServiceStack.Redis
    ///     <see cref="SsRedisEndpoint" /> to adjust before the client manager is built — the easy way to
    ///     keep the familiar URL yet set endpoint settings it cannot express (<c>SslProtocols</c>,
    ///     <c>RetryTimeout</c>, <c>IdleTimeOutSecs</c>, …). See the type-level remarks for what every pooled
    ///     client copies from the endpoint, and why <c>NamespacePrefix</c> must be left unset.
    /// </summary>
    /// <param name="url">The <c>redis-py</c>-style base URL (see the URL-only constructor).</param>
    /// <param name="configure">Invoked on the <see cref="SsRedisEndpoint" /> parsed from
    ///   <paramref name="url" /> immediately before the client manager is built; mutate it in place.</param>
    /// <param name="useCluster">Whether the server is a Redis Cluster of one node (see the URL-only constructor).</param>
    /// <param name="prefix">Key prefix (see the URL-only constructor).</param>
    /// <remarks>The backend owns the client pool it builds here: <see cref="Dispose" /> closes it.</remarks>
    public ServiceStackJournalRedisBackend(string url, Action<SsRedisEndpoint> configure,
        bool useCluster = false, string prefix = "")
        : this(Open(Configure(RedisUrl.Parse(url), configure)), useCluster, prefix)
    {
    }

    /// <summary>
    ///     Builds a pooled client from a ServiceStack.Redis <see cref="SsRedisEndpoint" /> you specify in
    ///     full — every endpoint knob is yours. (Uses a <see cref="RedisManagerPool" />; for a different
    ///     manager type or pool config, use the <see cref="IRedisClientsManager" /> constructor.)
    /// </summary>
    /// <param name="endpoint">A ServiceStack.Redis endpoint.</param>
    /// <param name="useCluster">Whether the server is a Redis Cluster of one node (see the URL-only constructor).</param>
    /// <param name="prefix">Key prefix (see the URL-only constructor).</param>
    /// <exception cref="System.ArgumentNullException"><paramref name="endpoint" /> is null.</exception>
    /// <remarks>The backend owns the client pool it builds here: <see cref="Dispose" /> closes it.</remarks>
    public ServiceStackJournalRedisBackend(SsRedisEndpoint endpoint, bool useCluster = false, string prefix = "")
        : this(Open(endpoint ?? throw new ArgumentNullException(nameof(endpoint))), useCluster, prefix)
    {
    }

    /// <summary>
    ///     Binds to a ServiceStack.Redis <see cref="IRedisClientsManager" /> you already built — the full
    ///     escape hatch. Manager type, pool size, redis config and lifetime are all yours (a pool shared
    ///     across your app, DI-managed, …); the backend only borrows clients from it to issue journal
    ///     commands. <b>You own the manager's lifetime</b> — the backend never disposes a manager it did
    ///     not create.
    /// </summary>
    /// <param name="manager">A ServiceStack.Redis client manager (e.g. <see cref="RedisManagerPool" />,
    ///   <c>PooledRedisClientManager</c>, <c>BasicRedisClientManager</c>).</param>
    /// <param name="useCluster">Whether the server is a Redis Cluster of one node (see the URL-only constructor).</param>
    /// <param name="prefix">Key prefix (see the URL-only constructor).</param>
    /// <exception cref="System.ArgumentNullException"><paramref name="manager" /> is null.</exception>
    /// <remarks><see cref="Dispose" /> leaves an injected manager open: its lifetime stays yours.</remarks>
    public ServiceStackJournalRedisBackend(IRedisClientsManager manager, bool useCluster = false, string prefix = "")
        : this(new ServiceStackRedisCommands(manager ?? throw new ArgumentNullException(nameof(manager)), ownsManager: false, address: ""), useCluster, prefix)
    {
    }

    /// <summary>Builds the client pool that a URL or endpoint constructor owns.</summary>
    /// <param name="endpoint">The endpoint that every client of the pool connects to.</param>
    /// <returns>The journal's commands on the pool.</returns>
    private static ServiceStackRedisCommands Open(SsRedisEndpoint endpoint)
        => new(PoolFor(endpoint), ownsManager: true, string.Create(CultureInfo.InvariantCulture, $"{endpoint.Host}:{endpoint.Port}"), endpoint.Db);

    /// <summary>Binds the client manager, append strategy and key namespace for all constructor paths.</summary>
    /// <param name="commands">The journal's commands on the manager, which know whether to close it.</param>
    /// <param name="useCluster">Whether to number and store a record in two steps, as for a Redis Cluster.</param>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshot.</param>
    private ServiceStackJournalRedisBackend(ServiceStackRedisCommands commands, bool useCluster, string prefix)
        : base(commands, useCluster, prefix)
        => _commands = commands;

    /// <summary>
    ///     Closes the client pool this backend built from a URL or endpoint; an injected manager is left open.
    ///     Calling it again does nothing. Any later journal operation on a backend that closed its own pool fails with
    ///     <see cref="ObjectDisposedException" />; one over an injected manager keeps using it, as the StackExchange
    ///     backends keep using an injected multiplexer.
    /// </summary>
    /// <remarks>
    ///     A DI container calls this when the scope (or, for a singleton, the container) that created the backend is
    ///     disposed synchronously, so pooled connections close with the scope instead of waiting for garbage
    ///     collection. A <see cref="JournalStorage" /> over this backend must not be used afterwards. In async code
    ///     prefer <see cref="DisposeAsync" />.
    /// </remarks>
    public void Dispose()
    {
        _commands.Dispose();
        GC.SuppressFinalize(this);
    }

    /// <summary>
    ///     Closes the client pool this backend built from a URL or endpoint through ServiceStack's asynchronous close;
    ///     an injected manager is left open. This is the asynchronous form of <see cref="Dispose" />, used by
    ///     <c>await using</c> and by DI scopes that are disposed asynchronously (ASP.NET Core request scopes,
    ///     <c>AsyncServiceScope</c>).
    /// </summary>
    /// <returns>A task that completes once the owned pool is closed, or at once when there is nothing to close.</returns>
    /// <remarks>
    ///     Shares <see cref="Dispose" />'s once-only flag: whichever runs first closes the pool, and the other then does
    ///     nothing. A DI container calls this method when it disposes a scope asynchronously, and
    ///     <see cref="Dispose" /> when it disposes one synchronously; both paths are supported.
    /// </remarks>
    public async ValueTask DisposeAsync()
    {
        await _commands.DisposeAsync().ConfigureAwait(false);
        GC.SuppressFinalize(this);
    }

    /// <summary>Builds a pooled ServiceStack client manager from the neutral <see cref="RedisEndpoint" />.</summary>
    /// <param name="ep">The client-neutral, parsed Redis endpoint.</param>
    /// <returns>A ServiceStack client pool configured for the parsed endpoint.</returns>
    internal static IRedisClientsManager CreateManager(RedisEndpoint ep)
        => PoolFor(ToServiceStackEndpoint(ep));

    /// <summary>
    ///     Maps the neutral endpoint onto ServiceStack.Redis' own, applies the caller's native
    ///     <paramref name="configure" /> tweak, then builds the pool.
    /// </summary>
    /// <param name="ep">The client-neutral, parsed Redis endpoint.</param>
    /// <param name="configure">The callback that customizes native connection options before opening the connection.</param>
    /// <returns>A ServiceStack client pool configured for the parsed endpoint.</returns>
    /// <exception cref="System.ArgumentNullException"><paramref name="configure" /> is null.</exception>
    internal static IRedisClientsManager CreateManager(RedisEndpoint ep, Action<SsRedisEndpoint> configure)
        => PoolFor(Configure(ep, configure));

    /// <summary>Builds the URL's endpoint, then applies the caller's native <paramref name="configure" /> tweak.</summary>
    /// <param name="ep">The client-neutral, parsed Redis endpoint.</param>
    /// <param name="configure">The callback that customizes native connection options before opening the connection.</param>
    /// <returns>The endpoint after the callback has customized it.</returns>
    /// <exception cref="System.ArgumentNullException"><paramref name="configure" /> is null.</exception>
    private static SsRedisEndpoint Configure(RedisEndpoint ep, Action<SsRedisEndpoint> configure)
    {
        if (configure is null)
            throw new ArgumentNullException(nameof(configure));
        SsRedisEndpoint sep = ToServiceStackEndpoint(ep);
        configure(sep);
        return sep;
    }

    /// <summary>
    ///     Maps the neutral <see cref="RedisEndpoint" /> onto ServiceStack.Redis' own endpoint type: host, port, TLS,
    ///     database, credentials, client name, and redis-py's timeouts (5 seconds by default) as the endpoint's
    ///     connect, send and receive timeouts.
    /// </summary>
    /// <param name="ep">The client-neutral, parsed Redis endpoint.</param>
    /// <returns>The ServiceStack endpoint matching the parsed TCP/TLS connection settings.</returns>
    /// <exception cref="NumSharp.ValueError">The URL selects a Unix-domain socket, which this backend does not support.</exception>
    /// <exception cref="NotSupportedException">
    ///     A setting ServiceStack.Redis cannot express per connection: <c>protocol=3</c> (it speaks RESP2 only); a user
    ///     name without a password (redis-py authenticates with an empty password, ServiceStack.Redis not at all); and,
    ///     for <c>rediss://</c>, any certificate setting other than the default check (<c>ssl_cert_reqs=none</c>,
    ///     <c>ssl_check_hostname=false</c>, extra certificate authorities, a client certificate; ServiceStack.Redis takes
    ///     certificate callbacks only process-wide) or an <c>ssl_min_version</c> (setting TLS versions makes
    ///     ServiceStack.Redis check revocation, which redis-py never does).
    /// </exception>
    private static SsRedisEndpoint ToServiceStackEndpoint(RedisEndpoint ep)
    {
        if (ep.UnixSocketPath is not null)
            throw new ValueError("ServiceStack.Redis does not support unix domain sockets; use redis:// or rediss://.");
        if (ep.Protocol == 3)
            throw new NotSupportedException("ServiceStack.Redis speaks RESP2 only, so it cannot honor the URL's protocol=3.");
        if (ep.User is not null && ep.Password is null)
            throw new NotSupportedException(
                "ServiceStack.Redis authenticates only when a password is set, while redis-py authenticates the URL's user name " +
                "with an empty password; give the URL a password, or use the StackExchange or NRedisStack backend.");
        if (ep.Ssl)
        {
            string? setting = ep.SslCertReqs == "none" ? "ssl_cert_reqs=none"
                : !ep.SslCheckHostname ? "ssl_check_hostname=false"
                : ep.SslCaData is not null ? "ssl_ca_data"
                : ep.SslCaCerts is not null ? "ssl_ca_certs"
                : ep.SslCaPath is not null ? "ssl_ca_path"
                : ep.SslCertFile is not null || ep.SslKeyFile is not null ? "ssl_certfile/ssl_keyfile"
                : null;
            if (setting is not null)
                throw new NotSupportedException(
                    $"ServiceStack.Redis takes certificate callbacks only process-wide (RedisConfig.CertificateValidationCallback / " +
                    $"CertificateSelectionCallback), so it cannot honor the URL's {setting} for one connection; use the " +
                    "StackExchange or NRedisStack backend, or set those callbacks yourself and drop the setting from the URL.");
            if (ep.SslMinVersion is not (null or -2))
                throw new NotSupportedException(
                    "ServiceStack.Redis turns certificate revocation checking on whenever it is given TLS versions, which redis-py " +
                    "never does, so it cannot honor the URL's ssl_min_version; use the StackExchange or NRedisStack backend.");
        }

        return new SsRedisEndpoint(ep.Host, ep.Port <= 0 ? 6379 : ep.Port)
        {
            Ssl = ep.Ssl,
            Db = ep.Db ?? 0,
            Password = ep.Password,
            Username = ep.User,
            Client = ep.ClientName,
            ConnectTimeout = RedisEndpoint.ToMilliseconds(ep.SocketConnectTimeout),
            SendTimeout = RedisEndpoint.ToMilliseconds(ep.SocketTimeout),
            ReceiveTimeout = RedisEndpoint.ToMilliseconds(ep.SocketTimeout),
            // Limit the resolver's retries while opening a client. Once connected,
            // the journal handles lost replies and applies its own outage policy.
            RetryTimeout = 1000,
        };
    }

    /// <summary>
    ///     Builds the pooled client manager for a ServiceStack.Redis endpoint. <see cref="RedisManagerPool" />
    ///     takes host <em>strings</em> (there is no <see cref="SsRedisEndpoint" />-object constructor), and an
    ///     endpoint's connection-string form (<c>ToString()</c>) does not survive every value: its client name is
    ///     not escaped, so a name holding <c>@</c> or <c>&amp;</c> corrupts the host or injects another setting. So the
    ///     pool is given a resolver that serves the endpoint object itself; every client it creates copies the
    ///     endpoint's host, port, TLS, database, credentials, client name and timeouts.
    /// </summary>
    /// <param name="sep">The configured ServiceStack Redis endpoint.</param>
    /// <returns>The newly created ServiceStack client pool.</returns>
    private static IRedisClientsManager PoolFor(SsRedisEndpoint sep)
        // The constructor demands at least one host string and parses it at once; the resolver set right after
        // replaces it before any client exists, so this placeholder is never connected to.
        => new RedisManagerPool("localhost")
        {
            RedisResolver = new ConnectionResolver(sep),
        };

    /// <summary>Uses ServiceStack's cancellable socket connection when the pool opens a client.</summary>
    /// <param name="endpoint">The configured endpoint shared by the pool.</param>
    /// <remarks>
    ///     The synchronous timed connect in ServiceStack.Redis 10.6 disposes the wait handle of Socket.BeginConnect.
    ///     When connect finishes synchronously, that handle can belong to Task.CompletedTask and be reused by a
    ///     subsequent connection. The async resolver uses Socket.ConnectAsync with the configured deadline and
    ///     still verifies the server role. Only a cold pool acquisition waits here.
    /// </remarks>
    private sealed class ConnectionResolver(SsRedisEndpoint endpoint)
        : RedisResolver(new[] { endpoint }, Array.Empty<SsRedisEndpoint>()), IRedisResolverExtended
    {
        /// <inheritdoc />
        RedisClient IRedisResolverExtended.CreateMasterClient(int desiredIndex)
        {
            var server = GetReadWriteHost(desiredIndex);
            using var stop = new CancellationTokenSource();
            Task<RedisClient> opening = OpenAsync(desiredIndex, stop.Token);
            if (!opening.IsCompleted)
            {
                // A timeout driven only by pool callbacks cannot wake the last
                // pool worker. Allow the resolver's retry window plus one final
                // connect attempt. Zero and negative connect timeouts are unlimited.
                int limit = server.ConnectTimeout <= 0 ? Timeout.Infinite
                    : (int)Math.Min(int.MaxValue, (long)server.ConnectTimeout + Math.Max(0, server.RetryTimeout));
                try
                {
                    if (!opening.Wait(limit))
                        throw new TimeoutException($"Redis connection setup exceeded {limit}ms.");
                }
                catch (AggregateException)
                {
                    // GetResult below propagates the original connection error.
                }
                catch (Exception e) when (e is TimeoutException or ThreadInterruptedException)
                {
                    // Cancellation can race success. The pool never received this
                    // client, so it cannot return or dispose it on our behalf.
                    _ = CloseAbandonedAsync(opening);
                    stop.Cancel();
                    throw;
                }
            }
            return opening.GetAwaiter().GetResult();
        }

        /// <summary>Opens the connection even when the host has disabled the resolver's role check.</summary>
        /// <param name="index">The server selected by the pool.</param>
        /// <param name="token">Stops the connection when its caller leaves.</param>
        /// <returns>A connected client for the pool.</returns>
        private async Task<RedisClient> OpenAsync(int index, CancellationToken token)
        {
            RedisClient client = await CreateMasterClientAsync(index, token).ConfigureAwait(false);
            try
            {
                if (!client.HasConnected)
                    await client.ConnectAsync(token).ConfigureAwait(false);
                return client;
            }
            catch
            {
                client.Dispose();
                throw;
            }
        }

        /// <summary>Observes a late connection failure or closes a client that arrived after the caller left.</summary>
        /// <param name="opening">The abandoned acquisition.</param>
        /// <returns>A task that completes after the abandoned connection settles and any late client is closed.</returns>
        private static async Task CloseAbandonedAsync(Task<RedisClient> opening)
        {
            try
            {
                using var client = await opening.ConfigureAwait(false);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                // The synchronous caller is already reporting its timeout or interruption.
            }
        }
    }
}
