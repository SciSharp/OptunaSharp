# gRPC server

`GrpcProxyServer` exposes an existing storage through `OptunaStorageProxyService`. It hosts on ASP.NET Core/Kestrel and serves the same protobuf storage operations as Python Optuna's gRPC server.

## Backing storage and prerequisites

Install `OptunaSharp.Storage.Grpc` and the backing-storage package in the server application. Both .NET 8 and .NET 10 are supported; the gRPC package references the ASP.NET Core shared framework.

```bash
dotnet add package OptunaSharp.Storage.Grpc
dotnet add package OptunaSharp.Storage.Sqlite
```

Wrap an RDB storage with `StorageFunctions.GetStorage` before hosting it. That creates the server's `CachedStorage`; the client has a separate incremental cache.

```csharp
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");
GrpcProxyServer.RunGrpcProxyServer(
    StorageFunctions.GetStorage(backend),
    host: "localhost", port: 13000);
```

`RunGrpcProxyServer` starts listening and blocks until shutdown. It logs `Server started at {host}:{port}` and `Listening...` through OptunaSharp's logger.

An [EF Core RDB storage](../ef-core.md) can also be passed, retaining that implementation's concurrency limitations. In-memory backing storage is useful in tests but does not survive process termination. The server's documented contract excludes `JournalStorage`, even though its `BaseStorage` argument does not enforce that restriction in the constructor.

## Control start, stop, and disposal

`MakeServer` returns a `WebApplication` without starting it. Manage both the application and the database lifetime explicitly:

```csharp
using Microsoft.Extensions.Hosting;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");
await using var app = GrpcProxyServer.MakeServer(
    StorageFunctions.GetStorage(backend), "localhost", 13000);
await app.StartAsync();
await app.WaitForShutdownAsync();
```

For an embedded service or test, call `StopAsync()` when finished, then dispose the app. The provided backend remains application-owned; registering an existing storage instance is not a transfer of database-resource ownership. `CachedStorage` is not the object to dispose in place of the underlying RDB storage.

`host` accepts `localhost`, `0.0.0.0`, `::`, IP literals, or DNS names. `localhost` binds both loopbacks, `127.0.0.1` and `[::1]`; `0.0.0.0` binds all IPv4 interfaces. Choose the listening interface to match your worker network.

## Settings

Both entry points also take a `GrpcProxyServerOptions`:

| Setting | Default | What it changes |
|---|---|---|
| `Host`, `Port` | `localhost`, `13000` | Where the server listens |
| `MaxWorkers` | `10`, as in Python | How many storage operations run at once |
| `ConfigureListener` | none | The listener itself, for TLS |
| `ConfigureGrpc` | none | `GrpcServiceOptions`: interceptors, compression, message sizes |
| `ConfigureBuilder` | none | The `WebApplicationBuilder` before it builds: services, Kestrel, logging, authentication |

The last two are also parameters of the overloads that take a host and a port. The convenience host configures an HTTP/2-only cleartext listener, unlimited receive/send message sizes, and an ASP.NET logging pipeline with providers cleared. The gRPC callback runs after those message-size defaults.

**TLS.** Change the listener, so that the port speaks TLS only:

```csharp
using Microsoft.AspNetCore.Hosting;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");
GrpcProxyServer.RunGrpcProxyServer(StorageFunctions.GetStorage(backend), new GrpcProxyServerOptions
{
    Host = "0.0.0.0",
    ConfigureListener = listen => listen.UseHttps(
        "server.pfx", Environment.GetEnvironmentVariable("SERVER_PFX_PASSWORD")),
});
```

An endpoint that you add through `ConfigureBuilder` comes on top of the server's own listener and leaves it open without encryption, also for clients that the new endpoint would refuse. Python Optuna's client speaks cleartext only.

**Authentication** belongs in an interceptor, or in a host of your own (below) with ASP.NET Core's middleware. The [client page](client.md#four-channel-constructors) shows how a worker sends the token:

```csharp
using Grpc.Core;
using Grpc.Core.Interceptors;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");
GrpcProxyServer.RunGrpcProxyServer(StorageFunctions.GetStorage(backend), new GrpcProxyServerOptions
{
    ConfigureGrpc = grpc => grpc.Interceptors.Add<TokenInterceptor>(),
});

sealed class TokenInterceptor : Interceptor
{
    private static readonly string Expected = "Bearer " + (Environment.GetEnvironmentVariable("OPTUNA_TOKEN")
        ?? throw new InvalidOperationException("OPTUNA_TOKEN is not set."));

    public override Task<TResponse> UnaryServerHandler<TRequest, TResponse>(
        TRequest request, ServerCallContext context, UnaryServerMethod<TRequest, TResponse> continuation)
        => context.RequestHeaders.GetValue("authorization") == Expected
            ? continuation(request, context)
            : throw new RpcException(new Status(StatusCode.Unauthenticated, "A token is required."));
}
```

## In production

- **Several servers** over one database can stand behind one address, and each can be replaced at any time. A trial that began on one goes on with another, and [OptunaSharp's client](client.md#when-the-server-is-away) repeats a call that a stopping server did not answer. Python's client does not: its worker ends.
- **Stopping.** On SIGTERM the server finishes the calls it is working on and closes its connections. It does not wait for a database that is away.
- **Failures.** A storage operation that fails is logged with its whole cause through OptunaSharp's logger, and the client is told the message.
- **A database that is away.** OptunaSharp's clients are told so at once; they keep their trials, say it in their own logs and wait. For Python's clients, whose workers would end, the server waits itself, up to five minutes, as the storage does by itself (see [EF Core](../ef-core.md#restarts-and-failovers)). The server's log says once that the database is away and once that it is back.
- **Threads.** Ten storage operations run at once, on threads of the server's own; other calls wait their turn. A trial with two parameters makes ten to thirteen calls. When one takes 50 ms, because the database is far away, ten threads serve about 200 calls or 15 to 20 trials per second. Raise `MaxWorkers` for more, but keep it below the size of the database driver's connection pool (100 for Npgsql and MySqlConnector).
- **Behind an ingress** that ends TLS nothing has to be set: the server accepts the `https` scheme that Envoy, for one, passes on. nginx refuses a request above 1 MB unless told otherwise (`client_max_body_size 0;`, or the annotation `nginx.ingress.kubernetes.io/proxy-body-size: "0"`); a large attribute then ends with `HTTP status code: 413`.
- **Probes.** Use a `tcpSocket` probe on the port. The server has no `grpc.health.v1.Health` service, which a `grpc` probe asks for; Python's has none either.

## Add the service to an existing ASP.NET Core host

Create a project using `Microsoft.NET.Sdk.Web`, install the packages above, and configure the HTTP/2 endpoint in the host:

```csharp
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");
var builder = WebApplication.CreateBuilder(args);
builder.WebHost.ConfigureKestrel(kestrel =>
{
    kestrel.AllowAlternateSchemes = true; // for an ingress that ends TLS
    kestrel.ListenAnyIP(8080);            // the application's own endpoints
    kestrel.ListenAnyIP(13000, endpoint => endpoint.Protocols = HttpProtocols.Http2);
});
builder.Services.AddOptunaStorageProxy(StorageFunctions.GetStorage(backend));

var app = builder.Build();
app.MapOptunaStorageProxy();
await app.RunAsync();
```

The storage gets a port of its own because gRPC needs HTTP/2, and a port without TLS speaks HTTP/1.1 unless it is told otherwise; every call then ends with `HTTP_1_1_REQUIRED`. In a deployed application, configure the desired TLS listener and client trust together. `MapOptunaStorageProxy()` returns an endpoint convention builder, so an application with authentication and authorization configured can add `.RequireAuthorization()`.

`AddOptunaStorageProxy(storage)` uses `TryAddSingleton` for `BaseStorage`: an existing `BaseStorage` registration takes precedence. `AddOptunaStorageProxy()` serves the storage that the container has anyway, for example from `AddOptunaStorage(url)`. Either way the storage service works as in `GrpcProxyServer`: ten operations at once on threads of its own (or `maxWorkers`), failures that name their cause, messages of any size. A size limit that the application has set for all its gRPC services applies to this one, too.

## Runtime limits

The service invokes synchronous backend operations and relies on that backend's locking. It does not place every request behind a global service lock. An incremental `GetTrials` response is filtered after reading the backend's trial list, so the client cache saves wire traffic without removing all server-side enumeration.

No heartbeat RPC is available. Enabling heartbeats on the backing RDB instance does not automatically record heartbeats for objectives running in clients: the trial of a worker that is killed stays `RUNNING`. Durability, schema compatibility, and write contention continue to belong to the backing storage.

Implementation: [server factory](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/GrpcProxyServer.cs), [ASP.NET Core registration](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/GrpcProxyServiceExtensions.cs), [service operations](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/OptunaStorageProxyService.cs), and [how calls are carried out](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/StorageCallInterceptor.cs). Server tests cover [real localhost connections, interceptor configuration, and embedding in an existing host](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/GrpcStorageProxyTests.cs), and [failures, threads, stopping and TLS](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/GrpcServerTests.cs).
