using System;
using System.Globalization;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using Grpc.AspNetCore.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;     // HttpProtocols
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using OptunaSharp.Internal;                          // OptunaWarnings, WarningCategory
using OptunaSharp.Logging;                           // OptunaLogging
using OptunaSharp.Storages;                          // BaseStorage

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     The gRPC proxy server — the port of <c>optuna/storages/_grpc/server.py</c> (<c>make_server</c> +
///     <c>run_grpc_proxy_server</c>, experimental since Optuna v4.2.0). It fronts a real
///     <see cref="BaseStorage" /> with the <see cref="OptunaStorageProxyService" /> so remote clients
///     (OptunaSharp's <see cref="GrpcStorageProxy" /> or Python Optuna's <c>GrpcStorageProxy</c>) can
///     share one storage over the network.
///
///     <para>Where Optuna hosts on grpcio's synchronous server, OptunaSharp hosts on
///     <b>Grpc.AspNetCore</b> (Kestrel + HTTP/2), serving cleartext HTTP/2 (h2c) to match grpc's
///     <c>add_insecure_port</c>. Pass a cache-fronted storage (e.g. <c>StorageFunctions.GetStorage(rdb)</c>)
///     rather than a bare <c>RDBStorage</c>, exactly as Optuna's docstring advises, so the server keeps an
///     in-process cache.</para>
/// </summary>
/// <remarks>
///     <para>
///         <b>In a cluster.</b> Several servers over one database may stand behind one address, and each may be replaced at any
///         time: a trial that began on one goes on with another, and OptunaSharp's client repeats a call that a stopping server
///         did not answer. A server that is told to stop (SIGTERM) finishes the calls it is working on. It accepts requests from
///         an ingress that ends TLS and passes the client's <c>https</c> scheme on.
///     </para>
///     <para>
///         <b>Failures.</b> A storage operation that fails is logged with its cause through OptunaSharp's logger, and the client is
///         told the message, as by Python's server. When the database is away, OptunaSharp's clients are told so at once
///         (<c>UNAVAILABLE</c>), keep their trials and wait; for Python's clients, which do not wait, the server waits for its database as
///         the storage does by itself (<see cref="StorageOutage" />).
///     </para>
/// </remarks>
public static class GrpcProxyServer
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna");

    /// <summary>
    ///     Build (but do not start) a gRPC server for <paramref name="storage" /> — the port of
    ///     <c>make_server</c>. The returned <see cref="WebApplication" /> is startable
    ///     (<see cref="HostingAbstractionsHostExtensions.Start" /> / <c>StartAsync</c>) and
    ///     <c>IAsyncDisposable</c>; callers that want the blocking behaviour should use
    ///     <see cref="RunGrpcProxyServer(BaseStorage, GrpcProxyServerOptions)" /> instead.
    /// </summary>
    /// <param name="storage">The storage to proxy.</param>
    /// <param name="host">
    ///     Hostname to listen on (<c>localhost</c>, <c>0.0.0.0</c>, an IP, or a DNS name). <c>localhost</c> listens on
    ///     both loopbacks, <c>[::1]</c> and <c>127.0.0.1</c>, as grpc's <c>add_insecure_port</c> does, so a client that
    ///     tries IPv6 first connects at once; with port <c>0</c> it listens on <c>127.0.0.1</c> only, because Kestrel
    ///     cannot give two addresses one dynamic port. Any other DNS name listens on one address: its first IPv4
    ///     address, else its first address.
    /// </param>
    /// <param name="port">Port to listen on.</param>
    /// <param name="configureGrpc">Optional: tweak the server's <see cref="GrpcServiceOptions" /> after the
    ///   defaults (interceptors, <c>EnableDetailedErrors</c>, compression, max message sizes, ...).</param>
    /// <param name="configureBuilder">Optional: full access to the <see cref="WebApplicationBuilder" />
    ///   before <c>Build()</c> — authentication / your own services / logging, etc. An endpoint added here comes on top of the
    ///   cleartext one, which stays open; for TLS on the server's own port see
    ///   <see cref="GrpcProxyServerOptions.ConfigureListener" />. For
    ///   embedding the proxy in an app you already host, prefer <see cref="GrpcProxyServiceExtensions" />.</param>
    /// <returns>An unstarted application; the caller controls starting, stopping, and disposing it.</returns>
    public static WebApplication MakeServer(
        BaseStorage storage, string host = "localhost", int port = 13000,
        Action<GrpcServiceOptions>? configureGrpc = null,
        Action<WebApplicationBuilder>? configureBuilder = null)
        => MakeServer(storage, new GrpcProxyServerOptions
        {
            Host = host,
            Port = port,
            ConfigureGrpc = configureGrpc,
            ConfigureBuilder = configureBuilder,
        });

    /// <summary>
    ///     Build (but do not start) a gRPC server for <paramref name="storage" /> with every setting: TLS on its own port, the number
    ///     of storage operations at once.
    /// </summary>
    /// <param name="storage">The storage to proxy; it stays yours to dispose.</param>
    /// <param name="settings">The server's settings; read once, here.</param>
    /// <returns>An unstarted application; the caller controls starting, stopping, and disposing it.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="storage" /> or <paramref name="settings" /> is <c>null</c>.</exception>
    public static WebApplication MakeServer(BaseStorage storage, GrpcProxyServerOptions settings)
    {
        ArgumentNullException.ThrowIfNull(storage);
        ArgumentNullException.ThrowIfNull(settings);
        var builder = WebApplication.CreateSlimBuilder();
        // Kestrel and gRPC log to the ASP.NET logging pipeline; keep it silent so the only output is the
        // two lines run_grpc_proxy_server prints on Optuna's own logging seam (matching server.py). A storage
        // operation that fails is logged there as well, see StorageCallInterceptor.
        builder.Logging.ClearProviders();

        // The slim builder leaves out the part that finds a certificate in the configuration; ConfigureListener may need it.
        builder.WebHost.UseKestrelHttpsConfiguration();
        builder.WebHost.ConfigureKestrel(options =>
        {
            // An ingress that ends TLS may pass on the scheme the client used (Envoy does by default). Kestrel compares it
            // with this cleartext connection and would reset every call, without a word on either side. Nothing here depends on
            // the scheme, and Python's server does not look at it.
            options.AllowAlternateSchemes = true;

            void Listener(ListenOptions listen)
            {
                listen.Protocols = HttpProtocols.Http2;
                settings.ConfigureListener?.Invoke(listen);
            }

            // Cleartext HTTP/2 (h2c) — the analog of grpc.server(...).add_insecure_port(f"{host}:{port}").
            // grpc binds every address the host resolves to, so "localhost" listens on both [::1] and 127.0.0.1
            // (checked on grpcio 1.78.0: both accept). Kestrel's ListenLocalhost does the same. Binding 127.0.0.1
            // alone made each new connection from a client that tries ::1 first — .NET's and grpc's on Windows —
            // wait about 2 s for the refused IPv6 connect before it fell back to IPv4. Kestrel cannot share one
            // dynamic port between two addresses (ListenLocalhost refuses port 0), so port 0 keeps the IPv4 loopback.
            if (settings.Host == "localhost" && settings.Port != 0)
                options.ListenLocalhost(settings.Port, Listener);
            else
                options.Listen(ResolveEndpoint(settings.Host, settings.Port), Listener);
        });

        builder.Services.AddGrpc(options =>
        {
            // Optuna sets grpc.max_receive_message_length = -1 (unlimited) on the client; mirror it on the
            // server so a large GetTrials reply (a big study) is never truncated in either direction.
            options.MaxReceiveMessageSize = null;
            options.MaxSendMessageSize = null;
            settings.ConfigureGrpc?.Invoke(options);
        });
        builder.Services.AddOptunaStorageProxy(storage, settings.MaxWorkers);

        // Full escape hatch: let the caller shape the host (TLS, auth, extra endpoints/services, logging)
        // on top of the default insecure-h2c server before it is built.
        settings.ConfigureBuilder?.Invoke(builder);

        var app = builder.Build();
        app.MapGrpcService<OptunaStorageProxyService>();
        return app;
    }

    /// <summary>
    ///     Run a gRPC server for the given storage, host, and port — the port of
    ///     <c>run_grpc_proxy_server</c>. Blocks until the process is shut down.
    /// </summary>
    /// <param name="storage">A storage object to proxy.</param>
    /// <param name="host">Hostname to listen on.</param>
    /// <param name="port">Port to listen on.</param>
    /// <remarks>
    ///     Like Optuna, the gRPC storage proxy does not support <c>JournalStorage</c>; use the SQLite
    ///     <c>RDBStorage</c> (wrapped via <c>StorageFunctions.GetStorage</c>) instead.
    /// </remarks>
    /// <param name="configureGrpc">An optional callback configuring ASP.NET Core gRPC service options.</param>
    /// <param name="configureBuilder">An optional callback configuring the ASP.NET Core application builder.</param>
    public static void RunGrpcProxyServer(
        BaseStorage storage, string host = "localhost", int port = 13000,
        Action<GrpcServiceOptions>? configureGrpc = null,
        Action<WebApplicationBuilder>? configureBuilder = null)
        => RunGrpcProxyServer(storage, new GrpcProxyServerOptions
        {
            Host = host,
            Port = port,
            ConfigureGrpc = configureGrpc,
            ConfigureBuilder = configureBuilder,
        });

    /// <summary>
    ///     Run a gRPC server with every setting: TLS on its own port, the number of storage operations at once. Blocks until the
    ///     process is told to stop (SIGTERM or Ctrl+C), and lets the calls it is working on finish.
    /// </summary>
    /// <param name="storage">A storage object to proxy; it stays yours to dispose.</param>
    /// <param name="settings">The server's settings; read once, here.</param>
    /// <exception cref="ArgumentNullException"><paramref name="storage" /> or <paramref name="settings" /> is <c>null</c>.</exception>
    /// <exception cref="System.IO.IOException">The address cannot be bound, usually because the port is in use.</exception>
    public static void RunGrpcProxyServer(BaseStorage storage, GrpcProxyServerOptions settings)
    {
        // Optuna decorates run_grpc_proxy_server with @experimental_func("4.2.0"), which raises an
        // ExperimentalWarning on call. OptunaSharp targets the Optuna 5.x surface and treats it as
        // stable, so that warning is intentionally omitted (deliberate divergence).
        using var app = StartOwned(storage, settings);
        _logger.Info(string.Create(CultureInfo.InvariantCulture, $"Server started at {settings.Host}:{settings.Port}"));
        _logger.Info("Listening...");
        app.WaitForShutdown();
    }

    /// <summary>Starts a host owned by the blocking proxy entry point.</summary>
    /// <param name="storage">Storage exposed through gRPC.</param>
    /// <param name="settings">The listening endpoint and application hooks.</param>
    /// <returns>The started host.</returns>
    internal static WebApplication StartOwned(BaseStorage storage, GrpcProxyServerOptions settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        // Host configuration can register arbitrary IHostedServices. Only recreate a built-in listener.
        if (settings.ConfigureBuilder is not null || settings.ConfigureGrpc is not null || settings.ConfigureListener is not null)
            return Start();
        return RetryWindow.Poll(Start, e => e.GetBaseException() is SocketException
            { SocketErrorCode: SocketError.AddressAlreadyInUse or SocketError.AddressNotAvailable });

        WebApplication Start()
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            var app = MakeServer(storage, settings);
            try
            {
                app.StartAsync(OutageWatch.CurrentStop).GetAwaiter().GetResult();
                return app;
            }
            catch
            {
                app.DisposeAsync().AsTask().GetAwaiter().GetResult();
                throw;
            }
        }
    }

    /// <summary>
    ///     Resolve <paramref name="host" /> (a name, an IP, <c>0.0.0.0</c>, or <c>::</c>) to one bind endpoint. Used for
    ///     every host except <c>localhost</c> on a fixed port, which <see cref="MakeServer(BaseStorage, GrpcProxyServerOptions)" /> binds on both loopbacks.
    /// </summary>
    /// <param name="host">The server hostname or literal IP address.</param>
    /// <param name="port">The server TCP port, or its provider default when nullable and omitted.</param>
    /// <returns>The resolved address and requested port.</returns>
    private static IPEndPoint ResolveEndpoint(string host, int port)
    {
        IPAddress address;
        if (string.IsNullOrEmpty(host) || host == "0.0.0.0")
            address = IPAddress.Any;
        else if (host is "localhost")
            address = IPAddress.Loopback;
        else if (host is "::" or "[::]")
            address = IPAddress.IPv6Any;
        else if (IPAddress.TryParse(host, out var parsed))
            address = parsed;
        else
        {
            var addresses = RetryWindow.Poll(() => Dns.GetHostAddressesAsync(host, OutageWatch.CurrentStop)
                .GetAwaiter().GetResult(), RetryWindow.Transport);
            address = addresses.FirstOrDefault(a => a.AddressFamily == AddressFamily.InterNetwork)
                      ?? addresses.FirstOrDefault()
                      ?? IPAddress.Any;
        }
        return new IPEndPoint(address, port);
    }
}
