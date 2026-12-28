# OptunaSharp.Storage.Grpc

gRPC **storage proxy** for [OptunaSharp](https://www.nuget.org/packages/OptunaSharp) — a faithful port
of Optuna's `optuna.storages.GrpcStorageProxy` (the client) and `optuna.storages.run_grpc_proxy_server`
(the server). It lets many workers share one storage over the network: the workers talk to a lightweight
gRPC **client** that forwards every storage operation to a **server** fronting a real backend (typically
the SQLite `RDBStorage`).

Because this package is generated from **Optuna's `api.proto`, verbatim**, an OptunaSharp client and a
**Python Optuna** `run_grpc_proxy_server` interoperate on the wire — and vice versa. This is verified
live, both directions, in the interop suite.

Part of the [SciSharp STACK](https://github.com/SciSharp).

> **Experimental** (as in Optuna, since v4.2.0): the interface can change.

## Install

```bash
dotnet add package OptunaSharp.Storage.Grpc
```

The **client** (`GrpcStorageProxy`) rides `Grpc.Net.Client`. The **server** (`GrpcProxyServer`) self-hosts
on `Grpc.AspNetCore` (Kestrel, cleartext HTTP/2), so the package references the ASP.NET Core shared
framework.

## Client — `GrpcStorageProxy`

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Grpc;

using var storage = new GrpcStorageProxy(host: "localhost", port: 13000);
storage.WaitServerReady(TimeSpan.FromSeconds(10));

var study = Optuna.CreateStudy(storage: storage);
study.Optimize(t =>
{
    double x = t.SuggestFloat("x", -10, 10);
    return (x - 2) * (x - 2);
}, nTrials: 100);
```

`GrpcStorageProxy` is a `BaseStorage` — pass it to `Optuna.CreateStudy` / `Optuna.LoadStudy` like any
other storage. It keeps a **client-side trial cache** (exactly like Optuna's): each `GetAllTrials` fetches
only the trials that are new or still unfinished, so a growing study stays cheap to re-read.

**Recovery.** A worker retries transient failures for up to five minutes by default. Set
`OutageTolerance` on the proxy to change that interval. Initial contact also uses
`StorageOutage.StartupTolerance`, one second by default. A zero tolerance disables retries.

If a trial allocation, claim or setter loses its reply, the proxy requests the original
answer. A server that has lost its record or lacks this feature may return `Aborted`.
Reload the study before deciding whether to issue another write.

## Server — `GrpcProxyServer`

Run a server fronting any storage. Wrap an RDB backend in `StorageFunctions.GetStorage` (as Optuna's
docstring advises) so the server keeps an in-process cache:

```csharp
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

using var backend = new RDBStorage("sqlite:///optuna.db");   // from the package OptunaSharp.Storage.Sqlite
var storage = StorageFunctions.GetStorage(backend);
GrpcProxyServer.RunGrpcProxyServer(storage, host: "localhost", port: 13000); // blocks
```

Need a non-blocking server (tests, embedding)? `GrpcProxyServer.MakeServer(...)` returns a startable
`WebApplication`:

```csharp
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

await using var app = GrpcProxyServer.MakeServer(new InMemoryStorage(), "localhost", 13000);
await app.StartAsync();
// ... work ...
await app.StopAsync();
```

Several servers over one database can stand behind one address, and each can be replaced at any time. The
[server page](https://scisharp.github.io/OptunaSharp/integrations/storage/grpc/server.html#in-production) has
what matters in production: ingress, threads, probes, logs.

## Configuring the connection (full Grpc.Net.Client / Grpc.AspNetCore surface)

Beyond Optuna's host/port, the proxy lets you drive Grpc.Net.Client and Grpc.AspNetCore on their own
terms — the on-wire protobuf is fixed by `api.proto`, so cross-language byte-compatibility holds however
you connect.

**Client** — four constructors, from "just host/port" to "here is the channel I already built":

```csharp
using Grpc.Core;
using Grpc.Net.Client;
using OptunaSharp.Storages.Grpc;

// 1. Optuna-identical: cleartext HTTP/2
using var plain = new GrpcStorageProxy("localhost", 13000);

// 2. the same, with a change to the options
using var changed = new GrpcStorageProxy("localhost", 13000, o => o.MaxSendMessageSize = 64 * 1024 * 1024);

// 3. any address and options: TLS, credentials
using var secure = new GrpcStorageProxy("https://storage.example.com", new GrpcChannelOptions
{
    Credentials = ChannelCredentials.SecureSsl,
});

// 4. a channel you own; the proxy never disposes it
using var channel = GrpcChannel.ForAddress("http://localhost:13000",
    new GrpcChannelOptions { MaxReceiveMessageSize = null }); // or a study's trials soon exceed the limit of 4 MB
using var shared = new GrpcStorageProxy(channel);
```

The first three also get replies of any size, a ping every 20 seconds while a call is under way (so that a
server whose machine has died is noticed), and short waits between attempts to connect, wherever you have
not set something else.

**Server** — `MakeServer` / `RunGrpcProxyServer` also take a `GrpcProxyServerOptions`: TLS on the server's
own port, the number of storage operations at once (`MaxWorkers`, 10 as in Python), the
`GrpcServiceOptions` (interceptors, compression, message sizes) and the whole `WebApplicationBuilder`:

```csharp
using Microsoft.AspNetCore.Hosting;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

GrpcProxyServer.RunGrpcProxyServer(new InMemoryStorage(), new GrpcProxyServerOptions
{
    Host = "0.0.0.0",
    MaxWorkers = 20,
    ConfigureListener = listen => listen.UseHttps("server.pfx", Environment.GetEnvironmentVariable("PFX_PASSWORD")),
    ConfigureGrpc = grpc => grpc.ResponseCompressionAlgorithm = "gzip",
});
```

An endpoint that `ConfigureBuilder` adds to Kestrel does not replace this listener: without
`ConfigureListener` the port stays open in cleartext beside it.

**Bring your own host** — already run an ASP.NET Core app? Register the proxy into it instead of the
self-contained host, and it inherits your TLS, authentication, interceptors, and other endpoints. gRPC
needs HTTP/2, which a port without TLS does not speak by itself, so give it a port of its own:

```csharp
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;

var builder = WebApplication.CreateBuilder(args);
builder.WebHost.ConfigureKestrel(kestrel =>
{
    kestrel.AllowAlternateSchemes = true;   // for an ingress that ends TLS
    kestrel.ListenAnyIP(8080);              // the application's own endpoints
    kestrel.ListenAnyIP(13000, endpoint => endpoint.Protocols = HttpProtocols.Http2);
});
builder.Services.AddOptunaStorageProxy(new InMemoryStorage());   // or StorageFunctions.GetStorage(myBackend)
var app = builder.Build();
app.MapOptunaStorageProxy();       // chain .RequireAuthorization(), etc.
app.Run();
```

## Cross-language (Python ↔ C#)

Both directions work because the wire contract is Optuna's own `api.proto`:

```python
# Python server, OptunaSharp (C#) clients connect to it
from optuna.storages import run_grpc_proxy_server, get_storage
run_grpc_proxy_server(get_storage("sqlite:///optuna.db"), host="0.0.0.0", port=13000)
```

```python
# Python client against an OptunaSharp (C#) server
from optuna.storages import GrpcStorageProxy
storage = GrpcStorageProxy(host="csharp-host", port=13000)
```

Errors map through gRPC status codes exactly as Optuna does, so a missing study raises `KeyError`, a
duplicate name raises `DuplicatedStudyError`, a write to a finished trial raises
`UpdateFinishedTrialError`, and an invalid argument raises `ValueError` — on either side of the wire.

> Like Optuna, the gRPC proxy does **not** support `JournalStorage`; use the SQLite `RDBStorage`
> (`OptunaSharp.Storage.Sqlite`) behind the server.

## Notes

- The only deviation from Optuna's `api.proto` is a wire-neutral `option csharp_namespace` (so the
  generated DTOs don't squat the global `Optuna` namespace); the package/message/field/service contract
  is byte-identical, so cross-language wire-compatibility is unchanged.
- Insecure (cleartext HTTP/2) transport, matching Optuna's `grpc.insecure_channel` /
  `add_insecure_port`. Put it behind your own network boundary.
- Trial dictionaries keep the order the server sends (insertion order from a C# server). Optuna's Python
  client returns them in Python protobuf's hash order instead, which changes seeded `QMCSampler` and
  `BruteForceSampler` runs through its proxy; OptunaSharp deliberately does not copy that (see the
  cross-language page).

## License

MIT — see [LICENSE](https://github.com/SciSharp/OptunaSharp/blob/main/LICENSE).
