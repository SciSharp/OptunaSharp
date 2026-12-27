using System;
using System.Linq;
using Grpc.AspNetCore.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using OptunaSharp.Storages;

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     Register the Optuna storage-proxy gRPC service into an <b>existing</b> ASP.NET Core app — the
///     "bring your own host" path, for when you already run a web server and want to add the storage
///     proxy to it (with your own Kestrel/TLS/authentication/interceptors/other endpoints) instead of the
///     self-contained <see cref="GrpcProxyServer" />.
/// </summary>
/// <remarks>
///     gRPC needs HTTP/2, and a port without TLS speaks HTTP/1.1 unless it is told otherwise: every call then ends with
///     <c>HTTP_1_1_REQUIRED</c>. Give the storage a port of its own, as below. Behind an ingress that ends TLS, set
///     <c>AllowAlternateSchemes</c> as well; <see cref="GrpcProxyServer" /> does both itself.
/// </remarks>
/// <example>
///     <code>
///     var builder = WebApplication.CreateBuilder(args);
///     builder.WebHost.ConfigureKestrel(kestrel =>
///     {
///         kestrel.AllowAlternateSchemes = true;                                      // behind an ingress that ends TLS
///         kestrel.ListenAnyIP(8080);                                                 // the application's own endpoints
///         kestrel.ListenAnyIP(13000, listen => listen.Protocols = HttpProtocols.Http2);
///     });
///     builder.Services.AddOptunaStorageProxy(StorageFunctions.GetStorage(myBackend));
///     var app = builder.Build();
///     app.MapOptunaStorageProxy();          // optionally .RequireAuthorization(), etc.
///     app.Run();
///     </code>
/// </example>
public static class GrpcProxyServiceExtensions
{
    /// <summary>
    ///     Register the backing <paramref name="storage" /> and the gRPC server services so the proxy
    ///     service can be mapped. Returns the <see cref="IGrpcServerBuilder" /> for further gRPC
    ///     configuration (e.g. <c>.AddServiceOptions&lt;OptunaStorageProxyService&gt;(...)</c>).
    /// </summary>
    /// <param name="services">The app's service collection.</param>
    /// <param name="storage">The storage the proxy service will front. Wrap an RDB backend with
    ///   <c>StorageFunctions.GetStorage</c> first so the server keeps an in-process cache.</param>
    /// <returns>The gRPC server builder for further service configuration.</returns>
    /// <remarks>
    ///     <para>
    ///         Ten storage operations run at once, on threads of their own, as with Python's server; the other overload changes the
    ///         number.
    ///     </para>
    ///     <para>
    ///         Messages to and from this one service may have any size, because the trials of a large study do not fit into
    ///         ASP.NET Core's 4 MB. A limit that the application has set for all its gRPC services applies here, too.
    ///     </para>
    /// </remarks>
    public static IGrpcServerBuilder AddOptunaStorageProxy(this IServiceCollection services, BaseStorage storage)
        => AddOptunaStorageProxy(services, storage, GrpcProxyServerOptions.DefaultMaxWorkers);

    /// <summary>
    ///     Register the backing <paramref name="storage" /> and the gRPC server services, and choose how many storage operations
    ///     run at once.
    /// </summary>
    /// <param name="services">The app's service collection.</param>
    /// <param name="storage">The storage the proxy service will front; see the other overload.</param>
    /// <param name="maxWorkers">
    ///     How many storage operations run at once; see <see cref="GrpcProxyServerOptions.MaxWorkers" /> for when to raise it.
    /// </param>
    /// <returns>The gRPC server builder for further service configuration.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxWorkers" /> is below 1.</exception>
    public static IGrpcServerBuilder AddOptunaStorageProxy(this IServiceCollection services, BaseStorage storage, int maxWorkers)
    {
        services.TryAddSingleton(storage);
        return AddOptunaStorageProxy(services, maxWorkers);
    }

    /// <summary>
    ///     Register the gRPC server services over the <see cref="BaseStorage" /> that the container has anyway, for example from
    ///     <c>AddOptunaStorage(url)</c>.
    /// </summary>
    /// <param name="services">The app's service collection.</param>
    /// <param name="maxWorkers">
    ///     How many storage operations run at once, 10 unless given, as with Python's server; see
    ///     <see cref="GrpcProxyServerOptions.MaxWorkers" /> for when to raise it.
    /// </param>
    /// <returns>The gRPC server builder for further service configuration.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxWorkers" /> is below 1.</exception>
    /// <remarks>
    ///     Plain <c>AddGrpc()</c> also serves the storage, but with ASP.NET Core's limit of 4 MB for a request, on .NET's thread pool,
    ///     without a word to the client about what failed, and without recognizing a repeated call.
    /// </remarks>
    public static IGrpcServerBuilder AddOptunaStorageProxy(
        this IServiceCollection services, int maxWorkers = GrpcProxyServerOptions.DefaultMaxWorkers)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxWorkers, 1);
        // Registered twice, a call would take two of the server's workers, one inside the other.
        if (services.Any(service => service.ServiceType == typeof(StorageCallInterceptor)))
            return services.AddGrpc();

        services.AddSingleton<global::Grpc.AspNetCore.Server.Model.IServiceMethodProvider<OptunaStorageProxyService>,
            StudyOperationMethods>(provider => new StudyOperationMethods(
                provider.GetService<IHostApplicationLifetime>()?.ApplicationStopping ?? default));
        services.AddSingleton(provider => new StorageCallInterceptor(
            maxWorkers, provider.GetService<IHostApplicationLifetime>()?.ApplicationStopping ?? default));
        return services.AddGrpc().AddServiceOptions<OptunaStorageProxyService>(options =>
        {
            // By now the application's own limits have been copied here, and whether it has set any.
            if (!options.MaxReceiveMessageSizeSpecified)
                options.MaxReceiveMessageSize = null;
            if (!options.MaxSendMessageSizeSpecified)
                options.MaxSendMessageSize = null;
            // A service's interceptors run after the application's, so a call without permission does not take a worker.
            options.Interceptors.Add<StorageCallInterceptor>();
        });
    }

    /// <summary>
    ///     Map the Optuna storage-proxy service onto the app's endpoints. Chain the returned builder to
    ///     add conventions (for example <c>.RequireAuthorization()</c>).
    /// </summary>
    /// <param name="endpoints">The app's endpoint route builder.</param>
    /// <returns>The convention builder for further endpoint configuration.</returns>
    public static GrpcServiceEndpointConventionBuilder MapOptunaStorageProxy(this IEndpointRouteBuilder endpoints)
        => endpoints.MapGrpcService<OptunaStorageProxyService>();
}
