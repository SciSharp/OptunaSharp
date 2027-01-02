# OptunaSharp.Storage.ServiceStack.Redis

Redis journal-log backend for [**OptunaSharp**](https://github.com/SciSharp/OptunaSharp) on
[**ServiceStack.Redis**](https://github.com/ServiceStack/ServiceStack.Redis). Part of the
[SciSharp STACK](https://github.com/SciSharp).

`ServiceStackJournalRedisBackend` persists an Optuna study's operation log to a Redis server. It is
byte-compatible with Python Optuna's `JournalRedisBackend` and with the sibling
`StackExchange`/`NRedisStack` backends — a study written by any of them can be read by the others over
the same Redis.

## ⚠️ License

**ServiceStack.Redis is commercially licensed.** Its free tier is **request-quota-limited** (and
requires accepting ServiceStack's license terms). Unlike the MIT
`OptunaSharp.Storage.StackExchange.Redis` and `OptunaSharp.Storage.NRedisStack` backends, real
production use of this package needs a [ServiceStack license](https://servicestack.net). Choose this
package only if your application already standardizes on ServiceStack.Redis.

## Usage

```csharp
using OptunaSharp;
using OptunaSharp.Storages.Journal;

using var backend = new ServiceStackJournalRedisBackend("redis://localhost:6379");
var study = Optuna.CreateStudy(storage: new JournalStorage(backend));
```

`redis://` and `rediss://` (TLS) URLs are accepted (unix sockets are not supported by
ServiceStack.Redis).

## In production

- **Restarts and failovers:** a worker waits up to 5 minutes for a server that is away, keeps its running
  trial and stores the result afterwards. `new ServiceStackJournalRedisBackend(url) { OutageTolerance =
  TimeSpan.FromMinutes(30) }` changes that, and `TimeSpan.Zero` fails at once like Python Optuna. When a
  failover loses the last records, the workers put them back, and every trial keeps its own values.
- **Clusters:** ServiceStack.Redis does not follow a Redis Cluster's redirections, so opening a journal on a
  cluster fails. Use `OptunaSharp.Storage.StackExchange.Redis` or `OptunaSharp.Storage.NRedisStack` there.
- **Memory:** set `maxmemory-policy noeviction`. A server that evicts keys throws away parts of studies.

The [Redis guide](https://scisharp.github.io/OptunaSharp/integrations/storage/redis/index.html) has the details.

## Native ServiceStack.Redis configuration

The URL constructor mirrors Python Optuna, but you are not limited to it — drive ServiceStack.Redis on
its own terms. Four constructors, all taking the same `useCluster` / `prefix`:

```csharp
using OptunaSharp.Storages.Journal;
using ServiceStack.Redis;
// OptunaSharp has a RedisEndpoint of its own (what RedisUrl.Parse returns), so ServiceStack's needs a name here.
using ServiceStackEndpoint = ServiceStack.Redis.RedisEndpoint;

// 1. redis-py-style URL (Optuna-identical)
new ServiceStackJournalRedisBackend("redis://localhost:6379");

// 2. keep the URL, tweak the derived ServiceStack RedisEndpoint (routing/auth: Ssl, Db, Password, …)
new ServiceStackJournalRedisBackend("redis://localhost:6379", ep => { ep.Ssl = true; ep.Db = 1; });

// 3. a ServiceStack RedisEndpoint you built yourself
new ServiceStackJournalRedisBackend(new ServiceStackEndpoint("localhost", 6379) { Ssl = true, Db = 1 });

// 4. an IRedisClientsManager you already own — any manager type + pool config, shared / DI-managed
//    (you keep its lifetime). This is the full-control path with no configuration caveats.
new ServiceStackJournalRedisBackend(new RedisManagerPool("localhost:6379"));
```

Constructors 1 to 3 build a `RedisManagerPool` that serves the endpoint itself, so every pooled client has
its host, port, `Ssl`, `Db`, `Password`, `Username`, client name and its connect, send and receive timeouts
(5 seconds each for a URL, as in redis-py). Two ServiceStack.Redis specifics:

- `RetryTimeout` controls the connection resolver's retry window (1 second for a URL). On a timed
  connection the caller allows this window plus one final connect attempt. If a command loses its
  socket, the pool replaces that client and the journal handles retries so it can check for a lost reply.
  An injected manager keeps its own retry policy.
- Do **not** set the endpoint's `NamespacePrefix`. Use OptunaSharp's `prefix` parameter instead.

For a pool size, another manager type or certificate callbacks, inject a fully-built `IRedisClientsManager`.

The on-wire journal format is fixed regardless of how you connect, so the study stays byte-compatible
with Python Optuna and the sibling backends whichever constructor you use.

## License

OptunaSharp is MIT © SciSharp STACK Team — **but this package depends on the commercial
ServiceStack.Redis** (see above).
