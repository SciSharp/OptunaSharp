# Redis journal storage

The Redis integrations persist an Optuna operation journal in Redis. Each worker wraps a Redis backend in `JournalStorage`, which replays the journal and maintains study state in memory. Workers using the same Redis database and key prefix can see and extend the same studies.

## Packages and client choice

| Adapter package | Public backend type | Native client |
|---|---|---|
| [OptunaSharp.Storage.StackExchange.Redis](stackexchange-redis.md) | `StackExchangeJournalRedisBackend` | StackExchange.Redis |
| [OptunaSharp.Storage.NRedisStack](nredisstack.md) | `NRedisStackJournalRedisBackend` | NRedisStack, using StackExchange.Redis transport |
| [OptunaSharp.Storage.ServiceStack.Redis](servicestack-redis.md) | `ServiceStackJournalRedisBackend` | ServiceStack.Redis client manager |

Choose the adapter matching the Redis client your application manages. Each targets .NET 8 and .NET 10, and everything but the client library is shared: journal keys, record bytes, scripts, snapshots, and what happens when the server is away. A Redis Cluster needs StackExchange.Redis or NRedisStack. ServiceStack.Redis has separate dependency licensing terms, described on its adapter page.

## Start a study

Requires a reachable Redis server. Install one adapter:

```bash
dotnet add package OptunaSharp.Storage.StackExchange.Redis
```

This example makes the client lifetime explicit:

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

using var connection = ConnectionMultiplexer.Connect("localhost:6379");
var backend = new StackExchangeJournalRedisBackend(
    connection, prefix: "optunasharp:experiments");
var storage = new JournalStorage(backend);

var study = Optuna.CreateStudy(
    storage: storage, studyName: "quadratic", loadIfExists: true);
study.Optimize(trial =>
{
    double x = trial.SuggestFloat("x", -10, 10);
    return (x - 2) * (x - 2);
}, nTrials: 20);
```

Use the same database, prefix, and study name in the other workers. A prefix identifies a journal namespace, which can contain multiple named studies; it is not automatically derived from `studyName`.

## Connection configuration and lifetime

All three adapters expose four construction paths, each also accepting `useCluster = false` and `prefix = ""`:

1. A `redis-py`-style connection URL.
2. The URL plus a callback that changes the derived native configuration before connection creation.
3. Native configuration: `ConfigurationOptions` for StackExchange/NRedisStack, or `ServiceStack.Redis.RedisEndpoint` for ServiceStack.
4. An existing `IConnectionMultiplexer` or `IRedisClientsManager` owned by the application.

The URL parser supports these forms:

```text
redis://localhost:6379
redis://:password@localhost:6379/1
rediss://user:password@redis.example.com:6380/1
unix:///var/run/redis/redis.sock?db=1
```

`rediss://` enables TLS. The Unix-socket form is supported by StackExchange.Redis and NRedisStack; ServiceStack rejects it. In a user name or password, `/`, `?`, `#`, `@`, `:` and `%` must be percent-encoded, for example with `Uri.EscapeDataString`: the access keys of managed caches often contain a slash.

The shared parser reads a URL exactly as redis-py 8's `Redis.from_url` does:

- **Scheme:** it must be exactly `redis://`, `rediss://` or `unix://`.
- **User information:** split at its last `@`. It wins over `?username=`/`?password=`.
- **Host:** lower-cased with Python's `str.lower()` (a word-final `Σ` becomes `ς`, `İ` becomes `i̇`), then percent-decoded. `?host=` and `?port=` fill a host or port the URL leaves out.
- **Database:** `?db=`, else the path with its slashes removed.
- **Query values:** form-decoded (`+` is a space). The first of a repeated key wins. Typed keys use Python's `int`/`float` and redis-py's `to_bool`.

redis-py's connection options map onto every client:

- `socket_timeout` and `socket_connect_timeout`, which default to redis-py's 5 seconds
- `client_name`, `lib_name` and `protocol`
- the TLS settings `ssl_cert_reqs`, `ssl_check_hostname`, `ssl_ca_certs`, `ssl_ca_data`, `ssl_ca_path`, `ssl_certfile`, `ssl_keyfile`, `ssl_password` and `ssl_min_version`

TLS follows Python's `ssl` module. The system's certificate authorities are trusted plus the URL's. The host name is checked unless turned off. Revocation is never checked. An `ssl_keyfile` needs an `ssl_certfile`: without one, redis-py's `load_cert_chain` fails with `TypeError: certfile should be a valid filesystem path`, and so does the URL here. An argument redis-py's connection class does not take fails with redis-py's `TypeError` text, for example `AbstractConnection.__init__() got an unexpected keyword argument 'timeout'`. Other redis-py rejections keep redis-py's messages.

Options that only tune redis-py's own pool, retries or decoding are accepted without effect, for example `max_connections`, `retry_on_timeout` and `decode_responses`. Options no .NET client can honor raise `NotSupportedException`:

- arguments that take a Python object (`retry`, `credential_provider`, …)
- a text encoding other than UTF-8
- `ssl_ciphers`, the OpenSSL verification flags, and stapled OCSP
- a zero timeout

redis-py would only discover some values at the server, such as a client name with a space or a negative database index. Those are refused up front, with the server's message. ServiceStack.Redis also refuses what it cannot set per connection: RESP3, a user name without a password, certificate settings beyond the default check, and a minimum TLS version. Settings beyond the URL belong in the callback or the native client configuration.

All three backends implement `IDisposable` and `IAsyncDisposable`, and ownership follows how you constructed them:

- **Paths 1–3 (URL, URL plus callback, native configuration):** the backend opens the connection or pool, and `Dispose()` or `DisposeAsync()` closes it. Call one of them, or wrap the backend in `using` or `await using`, once every `JournalStorage` over it is done.
- **Path 4 (an injected client):** disposing the backend leaves the client open. It stays yours to dispose.

Disposal happens once: a second call to either method does nothing, and the two may even race on two threads. After it, the backend must not be used. A backend that closed its own connection or pool throws `ObjectDisposedException` on every later journal operation (ServiceStack's pool would otherwise keep serving after its own disposal, so that backend checks itself). A backend over an injected client keeps using it. `JournalStorage` itself has nothing to dispose.

`DisposeAsync()` closes without holding a thread. StackExchange.Redis and NRedisStack close the multiplexer through its own `DisposeAsync`, and ServiceStack closes its `RedisManagerPool` the same way. The synchronous `Dispose()` waits on the calling thread while the client shuts its sockets. In async code, prefer `await using`:

```csharp
await using var backend = new StackExchangeJournalRedisBackend("redis://localhost:6379", prefix: "experiments");
var study = Optuna.CreateStudy(storage: new JournalStorage(backend), studyName: "s", loadIfExists: true);
```

The `Add…JournalStorage` DI methods take a `lifetime`. A backend the container builds is disposed with the scope that created it, or with the container for a singleton. A scoped or transient registration therefore closes its connection when its scope ends. (Before the backends were disposable, each scope leaked one open connection.) A scope disposed asynchronously, such as an ASP.NET Core request scope, an `AsyncServiceScope` or `await provider.DisposeAsync()`, calls `DisposeAsync()`. A scope disposed synchronously calls `Dispose()`. A pre-built backend that you register is never disposed by the container.

## Journal keys and commands

| Key | Contents |
|---|---|
| `{prefix}:log_number` | Highest allocated log number; initialized to `-1` |
| `{prefix}:log:{n}` | One JSON operation record; first number is `0` |
| `{prefix}:snapshot` | Python Optuna's replay snapshot (a pickle). OptunaSharp never writes it |
| `{prefix}:snapshot:optunasharp` | OptunaSharp's replay snapshot (its own binary format). Python never reads it |
| `{prefix}:snapshot:optunasharp:mark` | From which records that snapshot was taken |
| `{prefix}:snapshot:optunasharp:<id>` | A snapshot over 64 KB while it is being saved in pieces. Expires after ten minutes |
| `{prefix}:repair` | Which worker is putting lost records back. Expires after a minute |

With the empty default prefix the keys begin with a colon, such as `:log_number`. Setting a prefix isolates a journal from other experiments using the same Redis database.

An append is one Lua `EVAL`: it makes sure that the server still has the records this worker has read, seeds the counter if it is missing, and numbers and stores the new records in one step. A list of records goes out in one call, or in several for more than 1 MB. Python sends the seeding `SETNX` as a command of its own and one `EVAL` per record. Keys, numbering and record bytes are Python's.

A reader first captures the highest log number, then reads up to it. The counter and up to 1,000 records come in one read-only Lua call, so a sync costs one round trip however many records it brings; Python sends one `GET` for the counter and one per record. A trial with two parameters, asked and told, costs 12 client round trips instead of 20.

A record can be missing although its number was given out, when its writer died between the two steps of a cluster without a hash tag or of a Python worker. Python Optuna waits for it without end. OptunaSharp waits 15 seconds, then stores a record in its place that changes nothing, and logs a warning. Where the server itself has thrown records away it raises `StorageInternalError` instead, because filling the gaps would give later trials other numbers. A malformed final JSON record ends that read; malformed earlier records raise an error.

## In production

### When the server is away

An operation of a `JournalStorage` waits up to 5 minutes for a server that restarts, fails over, loads its data, is out of memory, has become a replica, or is busy with a long script. The running trial is kept, its result is stored when the server is back, and the log has one line for the beginning and one for the end:

```text
Redis at cache.example.com:6379 does not answer (no answer within 5 s). Running trials are kept, and their results are stored when it is back; giving up after 5 min.
Redis at cache.example.com:6379 answers again after 23 s.
```

`OutageTolerance` sets the time for one backend, and `StorageOutage.DefaultTolerance` for every storage in the process. `TimeSpan.Zero` fails at the first error, as Python Optuna does.

```csharp
using OptunaSharp.Storages.Journal;

using var backend = new StackExchangeJournalRedisBackend(
    "redis://cache.example.com:6379", prefix: "experiments")
{
    OutageTolerance = TimeSpan.FromMinutes(30),
};
```

Opening a storage never waits, so a wrong address or password ends the worker at its start, with the reason in the message. A write whose answer was lost is stored once, whether the server had carried it out or not.

The connections that a backend opens itself are set up for this: they report a broken line at once and connect again every second. A connection or client manager of your own keeps its settings. If those let the client retry silently (StackExchange.Redis's `BacklogPolicy.Default`, ServiceStack.Redis's `RetryTimeout`), the log's first line comes that much later.

### When a failover loses records

Redis tells a writer that a record is stored before its replicas have it. A replica that takes over can lack the last records, and a server without persistence comes back empty. Python Optuna's workers go on in that shorter journal with their old trial numbers, so results end up under other workers' trials without an error.

Every read and append of OptunaSharp carries a hash of the last records the worker has read, so a worker notices the loss at its next operation:

1. For four seconds nothing new is written. The workers put the lost records back exactly as they were; each remembers the last 10,000, or 16 MB.
2. Where somebody has written in the meantime, a worker compares the server's journal with what it knows and adds what is missing: studies, trials, single values. Its running trials go on. One whose number was given to another trial gets a new number, and the log names both.

The log says what was put back. What nobody alive has read cannot come back, for example the last result of a worker that ended right after storing it. Persistence (`appendonly yes`) and `min-replicas-to-write 1` make such losses rarer; while a replica is missing, workers wait as described above.

This works among OptunaSharp workers. A Python worker on the same journal does not notice a loss, so restart Python workers after a failover. A backend whose `OutageTolerance` is zero puts nothing back: its worker ends with a `StorageInternalError`, and a new worker reads the journal as the server has it.

### Clusters

Pass `useCluster: true`, and a prefix with a hash tag:

```csharp
using OptunaSharp.Storages.Journal;

var backend = new StackExchangeJournalRedisBackend(
    "redis://node-1.example.com:6379", useCluster: true, prefix: "{study-42}");
```

What stands in the braces decides on which node a key is, so the whole journal is on one node, and everything above holds as on a single server. The client finds the other nodes by itself.

Without a hash tag the keys are spread over the nodes, as Python Optuna leaves them. A record then takes two or three commands, a writer that dies between them leaves a gap, and lost records are found by comparing the last 1,000 after a connection was disturbed. This is for journals that exist already: the prefix is a part of every key, so a journal cannot get a hash tag later. `Optuna.CopyStudy` copies its studies into a new one.

A cluster has only database 0, so leave the database out of the URL.

### Settings of the server

- **`maxmemory-policy`: `noeviction`, or one of the `volatile-…` policies.** The latter only take keys that have an expiry, and a journal has none. With an `allkeys-…` policy a full server throws away records in the middle of studies. A worker that opens a storage on such a server logs a warning, and one that finds records gone raises `StorageInternalError` with the policy's name.
- **No expiry** on the journal's keys, and enough memory: a trial with two parameters takes about 1.3 KB, and 1.5 KB with a short attribute.
- **Persistence**, if a study should outlive the server.
- **At most 512 MB per value.** A snapshot of a study that has grown beyond this is not stored; the log says so, and new workers read the whole journal.

### Rights and passwords

A user of its own needs these rights, here for StackExchange.Redis and NRedisStack:

```text
ACL SETUSER optunasharp on >PASSWORD ~experiments:* &* +eval +evalsha +script|load +get +set +setnx +incr +getrange +echo +ping +info +cluster
```

ServiceStack.Redis needs `+eval +get +set +setnx +incr +getrange +info +role +auth +client|setname`.

With `+append +rename +strlen +persist` large snapshots are stored in pieces and not in one command, which matters on a slow line.

When a password changes, open connections go on. A worker whose connection breaks after that cannot connect again with the old password, and ends. To rotate passwords under running workers, let the client ask for the present one at every connect: give the `ConfigurationOptions` constructor a `DefaultOptionsProvider` in `Defaults`, or pass a multiplexer that your cloud provider's extension has set up.

### Sentinel

StackExchange.Redis and NRedisStack find the master through Sentinel with a `serviceName`:

```csharp
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

var backend = new StackExchangeJournalRedisBackend(
    ConfigurationOptions.Parse("sentinel-1:26379,sentinel-2:26379,sentinel-3:26379,serviceName=mymaster"),
    prefix: "experiments");
```

For ServiceStack.Redis pass the manager that its `RedisSentinel` starts.

## Python interoperability and snapshot limits

The JSON operation logs are compatible with Python Optuna's `JournalRedisBackend`. Connect Python to the same Redis database and prefix:

```python
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalRedisBackend

storage = JournalStorage(JournalRedisBackend(
    "redis://localhost:6379", prefix="optunasharp:experiments"))
study = optuna.load_study(study_name="quadratic", storage=storage)
print(study.best_value)
```

Python needs Optuna and `redis`. The live interop tests write in Python, continue in C#, and read the result back in Python for all three adapters. Another runs both runtimes' snapshots on one journal and checks that each restores its own. Cross-library tests verify log bytes across all writer/reader pairs; the inherited backend contract tests separately verify raw snapshot bytes for each adapter.

**Each runtime keeps its own replay snapshot.** OptunaSharp saves its replay state under `{prefix}:snapshot:optunasharp` in a binary format of its own (v2, starting with the bytes `OSJS`); Python pickles its replay state under `{prefix}:snapshot`. Earlier OptunaSharp versions saved JSON tagged `optunasharp-journal-snapshot-v1`, which still restores. Those versions cannot read v2: on a prefix shared with them they log ``Failed to restore `JournalStorageReplayResult`.`` and replay the whole journal, so upgrade every OptunaSharp worker of a fleet together. A new storage of either runtime restores its own latest snapshot and reads only the records written after it, so mixed fleets keep both runtimes' snapshot acceleration. Until 2026-11-07 both runtimes used the one key, and each one's new workers found the other's bytes, logged ``Failed to restore `JournalStorageReplayResult`.`` and replayed the whole journal. An OptunaSharp snapshot that an older version saved in Python's key is still found while OptunaSharp's own key is empty. Python's key is checked by its first byte before it is read, so a pickle there is never downloaded or handed to the OptunaSharp storage. A snapshot is a cache, not a replacement for the operation history: do not remove the logs.

The backends save a snapshot every 100 study or trial ids in both read modes, Optuna's interval. `JournalStorage(backend, snapshotInterval: n)` overrides it, and `storage.SnapshotInterval` reports the value in use. Each snapshot serializes the whole study under the storage's lock, as Python saves its pickle, so it costs the writer more as the study grows. Measured at 20,000 trials with two parameters and one short attribute (2026-12-26, Redis 7, no delay on the network, .NET 10):

| Interval | A trial, one server | A trial, cluster without a hash tag | A new worker opens the study, one server | The same, cluster without a hash tag |
|---|---|---|---|---|
| 100 (the default) | 3.7 ms | 5.9 ms | 0.15 s | 0.16 s |
| 1000 | 3.6 ms | 5.9 ms | 0.22 s | 0.28 s |
| no snapshot | 3.8 ms | 6.0 ms | 0.83 s | 0.86 s |

A cluster whose prefix has a hash tag is as fast as one server. The snapshot of this study is 1.9 MB. A long-lived worker syncs incrementally and never reads a snapshot. Only a new storage does, such as each `optunasharp` CLI command.

## Shared package

`OptunaSharp.Storage.Redis` is a separate package installed transitively by the adapters. It has no Redis client dependency and cannot persist a study on its own. Its `JournalRedisBackend` is the base class of the three adapters and holds everything on this page that does not depend on the client; an adapter adds how to connect and how to send a command. Its public `RedisUrl.Parse` produces a neutral `RedisEndpoint`, and `RedisJournalProtocol` defines the keys, the scripts, the read batch size, and the snapshot interval.

Construction emits no `ExperimentalWarning`: Optuna marks `JournalRedisBackend` experimental, and OptunaSharp treats the Optuna 5 surface as stable, so the warning is deliberately left out.

## Thread-pool callers and the `DedicatedThreads` flag

StackExchange.Redis 3.x, the client of the StackExchange.Redis and NRedisStack adapters' .NET 10 builds, reads and writes each connection's socket on the .NET thread pool, while a synchronous call parks its own thread until the reply arrives. When thread-pool callers outnumber the pool's minimum (an ASP.NET Core request burst calling `Ask` and `Tell`, or `Optimize` with the thread-pool executor), nothing is left to read the replies, and calls fail with `RedisTimeoutException`. Measured on 32 cores with 64 `Task.Run` callers asking and telling on one journal: 634 of 640 trials in 37.0 s, the 6 failed calls including 4 `RedisTimeoutException`s, against 640 of 640 in 7.0 s with the flag.

The adapters' URL and `ConfigurationOptions` constructors therefore turn on StackExchange.Redis's `DedicatedThreads` feature flag before they connect: `dedicatedThreads: true` is the default, and the DI `Add…JournalStorage(url, …)` methods take the same argument. It gives each connection a reader and a writer thread of its own.

- The flag is process-wide: every StackExchange.Redis connection the process opens afterwards, your application's own included, gets its two threads too. Connections opened before are unchanged.
- StackExchange.Redis reserves `ConnectionMultiplexer.SetFeatureFlag` for support guidance and hides it from IntelliSense.
- To opt out, pass `dedicatedThreads: false`, which leaves the flag as it is (it never turns it off), or connect a multiplexer yourself and pass it in: the adapters never touch an injected connection.
- The .NET 8 builds use StackExchange.Redis 2.x, which has no such flag, so the argument has no effect there. 2.x lost no trial under the same load, but took 37.6 s, against 8.2 s once the pool's minimum was raised to 200. If your application calls from many thread-pool threads at once, raise the pool's minimum with `ThreadPool.SetMinThreads`.
- ServiceStack.Redis uses its own synchronous sockets and does not depend on the pool.

## Implementation and verification

- [Shared backend](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Redis/Storages/Journal/JournalRedisBackend.cs), [URL parser](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Redis/Storages/Journal/RedisEndpoint.cs) and [journal protocol](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.Redis/Storages/Journal/RedisJournalProtocol.cs)
- [Journal replay](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Core/Storages/Journal/JournalStorage.cs) and [its repair after a loss](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Core/Storages/Journal/JournalStorage.Server.cs)
- [Adapter configuration tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisBackendTests.cs) and [URL tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisUrlTests.cs)
- [Backend contract and snapshot tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/JournalBackendContractTests.cs)
- Real servers that are [away or cannot serve](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisOutageTests.cs), [lose records](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisFailoverTests.cs), or are [a cluster, a cache or restricted](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisServerKindsTests.cs)
- [A simulation of whole fleets](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisSimulationTests.cs) under thousands of orders of failovers, lost answers and dying workers
- [Round-trip count, snapshot interval, and `DedicatedThreads` tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/RedisJournalCostAndThreadsTests.cs)
- [Cross-library byte parity](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/CrossLibraryParityTests.cs) and [Python journal interoperability](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Interop/JournalRedisInteropTests.cs)
