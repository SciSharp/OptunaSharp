# gRPC client

`GrpcStorageProxy` implements `BaseStorage` over a managed `GrpcChannel`. Pass it directly to `Optuna.CreateStudy` or `Optuna.LoadStudy` to use a [gRPC storage server](server.md).

## Connect and load a study

Install `OptunaSharp.Storage.Grpc` in a .NET 8 or .NET 10 application:

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Grpc;

using var storage = new GrpcStorageProxy("localhost", 13000);
storage.WaitServerReady(TimeSpan.FromSeconds(10));

var study = Optuna.CreateStudy(
    storage: storage, studyName: "distributed", loadIfExists: true);
study.Optimize(trial => Math.Pow(trial.SuggestFloat("x", -10, 10), 2), nTrials: 20);
```

`WaitServerReady(timeout)` waits until the server has answered a question, and throws `TimeoutException` when it has not within the limit; the inner exception says what was in the way. With no argument it waits as long as it takes. Use it where the server starts together with its workers. Without it the first call fails at once when no server answers, so that a wrong address shows when the worker starts.

## When the server is away

A server that is replaced, restarted or out of reach for a while does not end a worker. The call that meets it waits, up to five minutes, and is then made again; the running trial is kept, and its result is stored when the server is back. The log says so once:

```text
[W 2026-12-25 18:41:17,208] Storage server at optuna-proxy:13000 does not answer (Connection refused). Running trials are kept, and their results are stored when it is back; giving up after 5 min.
[I 2026-12-25 18:41:19,063] Storage server at optuna-proxy:13000 answers again after 2 s.
```

- **How long.** Set the time for one proxy where you create it, or for all storages of the process with `StorageOutage.DefaultTolerance`. `TimeSpan.Zero` fails at once, as Python Optuna does.

  ```csharp
  using OptunaSharp.Storages.Grpc;

  using var storage = new GrpcStorageProxy("optuna-proxy", 13000)
  {
      OutageTolerance = TimeSpan.FromMinutes(30),
  };
  ```

- **A server whose machine has died** sends no sign of it. While a call is under way the client asks every 20 seconds whether the server is still there, and gives the connection up when nothing comes back for another 20.
- **A database that is away** behind an OptunaSharp server keeps the workers waiting in the same way, and their logs name it: `… does not answer (PostgreSQL at db.example.com does not answer: Connection refused)`. A Python server reports a failure of its database without saying whether it will pass, so there the call fails.
- **Nothing is done twice.** When the answer to a write is lost, an OptunaSharp server recognizes the repeated call and gives the first answer again. With a server that cannot (Python's, or one that has just been replaced) the client looks for what its first attempt did. One case remains: the creation of a trial without parameters, stored by a server that died before its answer left. That trial stays `RUNNING`; samplers take no notice of it.
- **Told to stop.** A run whose cancellation token is cancelled does not sit out an outage first.

What nothing here replaces is something that starts an ended worker again, such as `restartPolicy: Always`, together with `loadIfExists: true`.

## Four channel constructors

| Constructor | Connection | Ownership |
|---|---|---|
| `GrpcStorageProxy(string host = "localhost", int port = 13000)` | Cleartext HTTP/2 | Proxy owns channel |
| `GrpcStorageProxy(string host, int port, Action<GrpcChannelOptions> configureChannel)` | Modify the default cleartext channel options | Proxy owns channel |
| `GrpcStorageProxy(string address, GrpcChannelOptions channelOptions)` | Explicit address and native options | Proxy owns channel |
| `GrpcStorageProxy(GrpcChannel channel)` | Existing channel | Caller owns channel |

The first three give the channel what a worker needs that runs for days, wherever you have not set something else: replies of any size, the pings described above, ten seconds at most to connect, and two at most between attempts to connect. For TLS, use an `https://` address:

```csharp
using Grpc.Net.Client;
using OptunaSharp.Storages.Grpc;

using var storage = new GrpcStorageProxy("https://storage.example.com", new GrpcChannelOptions());
```

This assumes a matching TLS endpoint and a certificate that the machine trusts. Options can also carry a logger factory, a limit of your own for the size of messages, or a token for a [server that asks for one](server.md#settings):

```csharp
using Grpc.Core;
using Grpc.Net.Client;
using OptunaSharp.Storages.Grpc;

var token = CallCredentials.FromInterceptor((_, metadata) =>
{
    metadata.Add("authorization", "Bearer " + Environment.GetEnvironmentVariable("OPTUNA_TOKEN"));
    return Task.CompletedTask;
});
using var storage = new GrpcStorageProxy("https://storage.example.com", new GrpcChannelOptions
{
    Credentials = ChannelCredentials.Create(ChannelCredentials.SecureSsl, token),
});
```

An `HttpHandler` or `HttpClient` of your own replaces OptunaSharp's, with its pings.

A channel that you build yourself is used as it is. Give it these settings for the same behavior:

```csharp
using Grpc.Net.Client;
using OptunaSharp.Storages.Grpc;

using var channel = GrpcChannel.ForAddress("https://storage.example.com", new GrpcChannelOptions
{
    MaxReceiveMessageSize = null, // or a study can no longer be opened once its trials exceed 4 MB
    MaxReconnectBackoff = TimeSpan.FromSeconds(2),
    HttpHandler = new SocketsHttpHandler
    {
        EnableMultipleHttp2Connections = true,
        ConnectTimeout = TimeSpan.FromSeconds(10),
        KeepAlivePingDelay = TimeSpan.FromSeconds(20),
        KeepAlivePingTimeout = TimeSpan.FromSeconds(20),
        KeepAlivePingPolicy = HttpKeepAlivePingPolicy.WithActiveRequests,
    },
    DisposeHttpClient = true,
});
using var storage = new GrpcStorageProxy(channel);
```

A Python server cuts a call off when the client has pinged it about four times without getting anything back, which can happen while it puts the trials of a very large study together. The first three constructors then go on with one ping in five and a half minutes; a handler of your own needs a longer `KeepAlivePingDelay` for such a server.

A retry policy in `ServiceConfig` is not needed. One that you set works inside each of the proxy's attempts.

## Containers with http_proxy

Many company networks set `http_proxy` and `https_proxy` in every container.

- **Cleartext** (`http://`): .NET cannot speak gRPC without TLS through a forward proxy, so the host-and-port constructors go straight to the server and ignore `http_proxy`.
- **TLS** (`https://`): the connection goes through the tunnel of `https_proxy`, as Python's client does. Name the server in `no_proxy` when it is in your own cluster. A short name such as `optuna-proxy` is not covered by the usual `.svc` and `.cluster.local`.

## Cache behavior

Each proxy holds an incremental cache keyed by study. A refresh requests trial IDs greater than the greatest finished ID it has observed, plus the IDs of unfinished trials. The response is merged locally and returned in trial-number order, with state filtering applied in the client cache. Finished trials are retained, while running and waiting trials are refreshed.

`GetAllTrials` returns deep copies by default; `deepcopy: false` exposes the cached trial objects. Avoid modifying those objects. `DeleteStudy` clears its cache entry, and a `NOT_FOUND` response while refreshing also removes it. Cached state is process-local and not written to disk.

The cache lock serializes refreshes within one proxy. Different workers can use separate proxies. Their safe concurrent writes still depend on the server's backing storage.

## Error mapping

Expected storage errors are translated at the corresponding RPC boundaries:

| Server status | Client exception | Typical cause |
|---|---|---|
| `NOT_FOUND` | `NumSharp.KeyError` | Missing study or trial |
| `ALREADY_EXISTS` | `OptunaSharp.DuplicatedStudyError` | Duplicate study name |
| `FAILED_PRECONDITION` | `OptunaSharp.UpdateFinishedTrialError` | Mutation of a finished trial |
| `INVALID_ARGUMENT` | `NumSharp.ValueError` | Invalid parameter/distribution operation |

Everything else is a gRPC `RpcException`. `UNKNOWN` carries the message of a storage operation that failed on the server, whose log has the whole cause. A connection that broke, `UNAVAILABLE` and `DEADLINE_EXCEEDED` are waited out as described above, and thrown when the time is up. All other statuses, such as `UNAUTHENTICATED` or `RESOURCE_EXHAUSTED`, are thrown at once.

## Lifetime and limitations

`Dispose()` and `Close()` dispose only a channel created by the proxy. An injected channel stays available for other users and must be disposed by its owner. Keep the proxy/channel alive until optimization and any pending storage access finish.

The proxy is also `IAsyncDisposable`, so `await using` works and an asynchronously disposed DI scope can release it. A `GrpcChannel` has no asynchronous close, so `DisposeAsync()` closes the channel synchronously, exactly as `Dispose()` does, and returns a completed task.

The proxy does not expose heartbeat operations, execute objective code remotely, or send artifact file contents. Storage methods use synchronous generated RPC calls; they take no cancellation token and no deadline. See [cross-language behavior](cross-language.md) before combining runtime versions or transport configurations.

Implementation: [client and cache](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/GrpcStorageProxy.cs), [connection](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Grpc/Storages/Grpc/ProxyConnection.cs). Tests cover [channel configuration, ownership, cache refresh, and errors](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/GrpcStorageProxyTests.cs), [servers that go away and answers that get lost](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/GrpcOutageTests.cs), and [multiple clients sharing one server](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Interop/GrpcLocalhostInteropTests.cs).
