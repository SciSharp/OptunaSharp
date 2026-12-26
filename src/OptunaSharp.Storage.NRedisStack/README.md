# OptunaSharp.Storage.NRedisStack

Redis journal-log backend for [**OptunaSharp**](https://github.com/SciSharp/OptunaSharp) on
[**NRedisStack**](https://github.com/redis/NRedisStack) — Redis's official .NET client (MIT). Part of
the [SciSharp STACK](https://github.com/SciSharp).

`NRedisStackJournalRedisBackend` persists an Optuna study's operation log to a Redis server. It is
byte-compatible with Python Optuna's `JournalRedisBackend` and with the sibling
`StackExchange`/`ServiceStack` backends — a study written by any of them can be read by the others over
the same Redis.

## Note on NRedisStack

NRedisStack layers the Redis Stack module commands (JSON, Search, TimeSeries, Bloom) on top of
StackExchange.Redis. A journal backend needs only plain `GET`/`SET`/`INCR`/`EVAL`, so this backend
uses the underlying StackExchange.Redis `IDatabase` surface (NRedisStack's modules do not apply, and
storing the log as a RedisJSON document would change the stored bytes and break cross-language
interop). Choose this package when your app already standardizes on NRedisStack.

## Usage

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Journal;

using var backend = new NRedisStackJournalRedisBackend("redis://localhost:6379");
var study = Optuna.CreateStudy(storage: new JournalStorage(backend));
```

## In production

- **Restarts and failovers:** a worker waits up to 5 minutes for a server that is away, keeps its running
  trial and stores the result afterwards. `new NRedisStackJournalRedisBackend(url) { OutageTolerance =
  TimeSpan.FromMinutes(30) }` changes that, and `TimeSpan.Zero` fails at once like Python Optuna. When a
  failover loses the last records, the workers put them back, and every trial keeps its own values.
- **Clusters:** pass `useCluster: true` and a prefix with a hash tag, such as `prefix: "{study-42}"`. It keeps
  the journal on one node, where it is as safe and fast as on a single server.
- **Memory:** set `maxmemory-policy noeviction`. A server that evicts keys throws away parts of studies.

The [Redis guide](https://scisharp.github.io/OptunaSharp/integrations/storage/redis/index.html) has the details.

## Native configuration

The URL constructor mirrors Python Optuna, but you are not limited to it. Four constructors, all
taking the same `useCluster` / `prefix`:

```csharp
using OptunaSharp.Storages.Journal;
using StackExchange.Redis; // NRedisStack's connection and configuration types

// 1. redis-py-style URL (Optuna-identical)
new NRedisStackJournalRedisBackend("redis://localhost:6379");

// 2. keep the URL, tweak the derived ConfigurationOptions
new NRedisStackJournalRedisBackend("redis://localhost:6379", o => { o.ConnectTimeout = 5000; o.ClientName = "my-app"; });

// 3. a ConfigurationOptions you built yourself
new NRedisStackJournalRedisBackend(new ConfigurationOptions { EndPoints = { "localhost:6379" }, Ssl = true });

// 4. an IConnectionMultiplexer you already own — e.g. the same connection you use for NRedisStack's
//    module APIs (JSON/Search/…) elsewhere in your app; you keep its lifetime
new NRedisStackJournalRedisBackend(existingMultiplexer);
```

The on-wire journal format is fixed regardless of how you connect, so the study stays byte-compatible
with Python Optuna and the sibling backends whichever constructor you use.

## License

MIT © SciSharp STACK Team. (NRedisStack is MIT.)
