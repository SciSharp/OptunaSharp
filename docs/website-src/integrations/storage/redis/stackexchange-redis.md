# StackExchange.Redis

`OptunaSharp.Storage.StackExchange.Redis` provides `StackExchangeJournalRedisBackend` in `OptunaSharp.Storages.Journal`. It uses StackExchange.Redis `IDatabase` string commands and Lua execution to implement the shared [Redis journal format](index.md).

## Install and use

Requires .NET 8 or .NET 10 and a reachable Redis server.

```bash
dotnet add package OptunaSharp.Storage.StackExchange.Redis
```

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

using var connection = ConnectionMultiplexer.Connect(new ConfigurationOptions
{
    EndPoints = { "localhost:6379" },
    ConnectTimeout = 5000,
    SyncTimeout = 5000,
    ClientName = "optunasharp-worker",
});

var backend = new StackExchangeJournalRedisBackend(connection, prefix: "experiments");
var study = Optuna.CreateStudy(
    storage: new JournalStorage(backend),
    studyName: "quadratic", loadIfExists: true);
study.Optimize(trial => Math.Pow(trial.SuggestFloat("x", -10, 10), 2), nTrials: 20);
```

The multiplexer is application-owned. Keep it alive for all workers that use it, and dispose it after their work finishes. Disposing the backend leaves an injected multiplexer open. A backend built from a URL or `ConfigurationOptions` owns its multiplexer instead, and `Dispose()` closes it.

## Constructors and database selection

| First arguments | Behavior |
|---|---|
| `string url` | Parse `redis://`, `rediss://`, or `unix://`, then create a multiplexer |
| `string url, Action<ConfigurationOptions> configure` | Parse URL, apply callback, then connect |
| `ConfigurationOptions options` | Connect using the supplied native options |
| `IConnectionMultiplexer connection` | Borrow an existing connection |

All overloads also take `bool useCluster = false, string prefix = ""`. URL database selection sets `ConfigurationOptions.DefaultDatabase`; an injected connection uses its configured default database because the backend calls `GetDatabase()` without a database argument. On a Redis Cluster pass `useCluster: true` and a prefix with a [hash tag](index.md#clusters).

The URL path prepares the connection for a server that [goes away](index.md#when-the-server-is-away) and comes back: `ConnectRetry = 1`, `BacklogPolicy.FailFast` and a new attempt every second (`LinearRetry(1000)`). A callback can change that. The native-options and injected-client paths preserve the configuration you supplied. In all of them a new `JournalStorage` fails at once, with the reason in its message, when the server cannot be reached.

A URL callback can configure client timeouts or naming:

```csharp
using OptunaSharp.Storages.Journal;

var backend = new StackExchangeJournalRedisBackend(
    "redis://localhost:6379/1",
    options =>
    {
        options.ConnectTimeout = 5000;
        options.SyncTimeout = 5000;
        options.ClientName = "optunasharp-worker";
    },
    prefix: "experiments");
```

This convenience form creates a multiplexer of the backend's own, which `Dispose()` closes. Native options expose TLS configuration, endpoint lists, Sentinel, and the other StackExchange.Redis connection settings; they do not alter the journal data model.

## Behavior and limits

Reads and appends go through `ScriptEvaluate`: one read-only script call per batch of up to 1,000 records, and one append script call per operation. Only a cluster without a hash tag needs single commands. The URL and options constructors turn on StackExchange.Redis's `DedicatedThreads` flag before connecting unless you pass `dedicatedThreads: false`; the [Redis overview](index.md#thread-pool-callers-and-the-dedicatedthreads-flag) explains why, and what that flag affects.

Read the [Redis overview](index.md#in-production) for what the workers do when the server is away or has lost records, for clusters, Sentinel, rights, and the settings of the server. NRedisStack and ServiceStack.Redis can access the same logs when pointed at the same database and prefix.

Implementation: [StackExchangeJournalRedisBackend](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.StackExchange.Redis/Storages/Journal/StackExchangeJournalRedisBackend.cs). Verification covers [all constructor forms](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisBackendTests.cs), [cross-library bytes](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/CrossLibraryParityTests.cs), and [Python read/write interoperability](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Interop/JournalRedisInteropTests.cs).
