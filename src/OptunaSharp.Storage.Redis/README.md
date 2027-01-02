# OptunaSharp.Storage.Redis

What the three OptunaSharp Redis journal backends share: everything but the client library, so this package has **no Redis
client dependency of its own**. Part of [OptunaSharp](https://github.com/SciSharp/OptunaSharp) (a .NET
port of Optuna) and the [SciSharp STACK](https://github.com/SciSharp).

## What's here

- **`RedisEndpoint` + `RedisUrl.Parse(url)`** — parse a Redis URL (`redis://`, `rediss://` TLS,
  `unix://`) exactly as redis-py 8's `Redis.from_url` parses it: user information, host, port, the
  path or `?db=` database, and the connection options (`socket_timeout` / `socket_connect_timeout`,
  5 seconds by default, `client_name`, `lib_name`, `protocol`, and the `ssl_*` TLS settings), with
  redis-py's error kinds and messages for what it rejects. Each backend builds its own client from
  this neutral endpoint.
- **`RedisJournalProtocol`** — the Redis key layout (`{prefix}:log_number`, `{prefix}:log:{n}`,
  `{prefix}:snapshot:optunasharp`) and the Lua scripts that append and read records.
- **`JournalRedisBackend`** — the base class of the three backends. It appends and reads in single steps,
  waits for a server that restarts or fails over (`OutageTolerance`), puts back records that a failover has
  lost, and moves large snapshots in pieces.

Each client package adds how to connect and a dozen plain commands, so a study is byte-identical
whichever of them writes it, and byte-compatible with Python Optuna's `JournalRedisBackend`:

- **`OptunaSharp.Storage.StackExchange.Redis`** — on StackExchange.Redis (the de-facto standard, MIT)
- **`OptunaSharp.Storage.NRedisStack`** — on NRedisStack (Redis's official client, MIT)
- **`OptunaSharp.Storage.ServiceStack.Redis`** — on ServiceStack.Redis (commercial license)

Reference one of those to use Redis storage; this package cannot connect by itself. The
[Redis guide](https://scisharp.github.io/OptunaSharp/integrations/storage/redis/index.html) covers
operation in production: failovers, clusters, memory settings, and the rights a user needs.

## License

MIT © SciSharp STACK Team.
