# PostgreSQL and MySQL through EF Core

`OptunaSharp.Storage.EFCore` implements `OptunaSharp.Storages.EFCore.RDBStorage` for PostgreSQL and MySQL. It uses Npgsql and Pomelo/MySqlConnector through Entity Framework Core, mapping Optuna's tables rather than introducing a separate application schema. Both database providers ship as dependencies of the package.

## Install and connect

Requires .NET 8 or .NET 10, a reachable PostgreSQL or MySQL server, an existing database, and credentials allowed to read and write its Optuna tables. The first storage opened on an empty database also needs permission to create tables and, for PostgreSQL, enum types; afterwards a role without that permission is enough ([roles and schemas](#roles-and-schemas)).

```bash
dotnet add package OptunaSharp.Storage.EFCore
```

```csharp
using OptunaSharp;
using RdbStorage = OptunaSharp.Storages.EFCore.RDBStorage;

using var storage = new RdbStorage(
    "postgresql://user:password@localhost:5432/optuna");
// MySQL: new RdbStorage("mysql://user:password@127.0.0.1:3306/optuna")

var study = Optuna.CreateStudy(
    storage: storage, studyName: "quadratic", loadIfExists: true);
study.Optimize(trial =>
{
    double x = trial.SuggestFloat("x", -10, 10);
    return (x - 2) * (x - 2);
}, nTrials: 20);
```

The alias makes the EF Core type unambiguous when the SQLite package is also referenced. Study creation wraps this storage in `CachedStorage` automatically.

`mysql://…@localhost` means the server's Unix socket on Linux and macOS, as in Python's `mysqlclient`, and fails with "Cannot find Unix Socket" when there is none. Write `127.0.0.1`, or use `mysql+pymysql://`.

## URL and provider selection

| URL scheme | .NET provider | Arguments read as |
|---|---|---|
| `postgresql://`, `postgresql+psycopg2://` | Npgsql | libpq connection parameters, as psycopg2 passes them |
| `postgresql+pg8000://` | Npgsql | pg8000's `connect` arguments |
| `mysql://`, `mariadb://`, `mysql+mysqldb://` | Pomelo with MySqlConnector | MySQLdb (`mysqlclient`) `connect` arguments |
| `mysql+pymysql://` | Pomelo with MySqlConnector | PyMySQL `Connection` arguments |
| `mysql+mysqlconnector://`, `mysql+mariadbconnector://`, `mysql+cymysql://` | Pomelo with MySqlConnector | the common arguments (charset, timeouts, socket, SSL files) |

A URL is read exactly as Python Optuna reads it: Optuna's `{SCHEMA_VERSION}` template, SQLAlchemy's URL grammar and driver registry, the driver's `create_connect_args`, then the driver's own handling of those arguments, expressed with Npgsql or MySqlConnector. Credentials and database names are URL-decoded. The query string carries the Python driver's arguments, not .NET connection-string keywords. `?sslmode=require&connect_timeout=7&application_name=optuna` works for PostgreSQL, and so does a repeated `?host=` (SQLAlchemy's multi-host form). `?ssl_ca=/path/ca.pem` works for PyMySQL. A native keyword such as `?SSL Mode=Require` or `?Pooling=false` fails as libpq fails, with psycopg2's `invalid dsn: …` message as a `FormatException`. Set native keywords with `ConfigureConnectionString` instead.

What Python rejects is rejected with Python's error kind and message:

- `postgres://` fails with `Can't load plugin: sqlalchemy.dialects:postgres`. SQLAlchemy dropped that name.
- An unknown driver suffix fails the same way.
- A bad libpq value fails with libpq's message, for example `invalid sslmode value: "bogus"`. libpq's checks run in libpq 18's order, and an explicit empty value (`PGSSLMODE` exported empty, `sslmode=''` in a dsn) is invalid, as in libpq.
- A `?port=` reaches PyMySQL as text, so it fails with `port should be of type int`.
- An unknown MySQL argument fails with the driver's `TypeError`. That includes `?ssl-mode=REQUIRED`, which some providers print for MySQL's own client: write `ssl_mode=REQUIRED`. For `mysql://` (MySQLdb), the arguments go through CPython's own argument parsing first: a repeated key is a tuple (`connect() argument 16 must be str, not tuple`), an integer beyond a C `int` raises the platform's `OverflowError`, and `ssl_mode` must be one of the five upper-case names (`Unknown ssl_mode specification` otherwise).
- PyMySQL's own failures on text values carry PyMySQL's messages: `?ssl=…` (`'str' object has no attribute 'get'`), an unknown `charset` (`'NoneType' object has no attribute 'encoding'`, while `UTF8MB4` and `Utf8` work), `?conv=…`, a password outside Latin-1 (`UnicodeEncodeError`, as PyMySQL encodes it as Latin-1), and a missing `ssl_ca` or `ssl_cert` file (`FileNotFoundException`, Python's `FileNotFoundError`).

PostgreSQL connection strings follow libpq end to end:

- **Connection string arguments.** A `?dsn=` (psycopg2) or `?conninfo=` (psycopg) may use libpq's `keyword=value` form or its URI form (`postgresql://user@host:port,host2/db?sslmode=require`). It is merged with the URL's other arguments the way the driver merges them.
- **Service files.** `?service=name`, or `PGSERVICE`, reads that group from `PGSERVICEFILE` or `~/.pg_service.conf` (`%APPDATA%/postgresql/.pg_service.conf` on Windows), then from `$PGSYSCONFDIR/pg_service.conf`. The group fills in what the URL leaves out, and libpq's errors apply to a missing group or a malformed file. libpq's compiled-in last resort, the `SYSCONFDIR` of each libpq build, is not read: set `PGSYSCONFDIR` to use a system-wide file.
- **Defaults.** `PGREQUIRESSL=1` means `sslmode=require`, and `sslrootcert=system` without an `sslmode` means `verify-full`.
- **Certificates.** `sslmode=require` checks the server's certificate against a root certificate when there is one, in `sslrootcert`, `PGSSLROOTCERT` or `~/.postgresql/root.crt`, and encrypts without a check when there is none. Prefer `sslmode=verify-full` with the provider's certificate file: it also checks the host's name, and it never falls back.
- **Several hosts.** `host=a,b` or a repeated `?host=` tries the hosts in order, and `target_session_attrs=read-write` or `primary` picks the one that accepts writes, also after a failover. With a single host it checks that host. An `NpgsqlDataSource` with several hosts that you build yourself cannot be used in the same run in which the storage creates the tables: it says so, and the next start works.
- **Validation before refusal.** `require_auth`, the SCRAM keys, the TLS and protocol version ranges and `client_encoding` are validated as libpq validates them (every UTF-8 spelling of `client_encoding` is accepted). A NUL in a value is psycopg2's `embedded null character`.

An asyncio driver (`+asyncpg`, `+psycopg_async`, `+aiomysql`, `+asyncmy`) fails on SQLAlchemy's synchronous-engine greenlet error. Settings MySqlConnector or Npgsql cannot express raise `NotSupportedException` naming the argument, but only after the Python driver's own checks have passed, so a URL Python rejects fails with Python's error. Examples:

- PostgreSQL: `hostaddr`, `require_auth` (Npgsql cannot restrict authentication methods), the SCRAM keys, `keepalives_count`, `tcp_user_timeout`, a minimum protocol above 3.0.
- MySQL: a character set other than UTF-8 (MySqlConnector always talks `utf8mb4`), `init_command`, `sql_mode`, `client_flag` bits that change how SQL parses, an option file PyMySQL would read (a missing one is skipped, as `configparser` skips it).

A PyMySQL password with Latin-1 characters outside ASCII is sent as UTF-8, where PyMySQL sends Latin-1. SQLite URLs are rejected: use [the SQLite package](sqlite.md).

MariaDB is routed through the MySQL provider, with provider version detection, but the repository's database interoperability fixtures target PostgreSQL 16 and MySQL 8.0. Those fixtures do not establish coverage of every MariaDB or server version.

## Native configuration

`EFCoreRdbOptions` carries storage options and callbacks for the native provider:

```csharp
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Logging;
using Npgsql;
using OptunaSharp.Storages.EFCore;

var connection = new NpgsqlConnectionStringBuilder
{
    Host = "localhost",
    Port = 5432,
    Database = "optuna",
    Username = "user",
    Password = "password",
    Pooling = true,
    MaxPoolSize = 50,
};

using var storage = new RDBStorage(connection, new EFCoreRdbOptions
{
    OutageTolerance = TimeSpan.FromMinutes(10),
    ConfigureNpgsql = options => options.CommandTimeout(60),
    ConfigureDbContext = options => options.LogTo(Console.WriteLine, LogLevel.Warning),
});
```

Available construction paths are a SQLAlchemy-style URL, explicit `RdbProvider` plus native connection string, `NpgsqlConnectionStringBuilder`, `MySqlConnectionStringBuilder`, and an existing `NpgsqlDataSource` or `MySqlDataSource`.

`ConfigureConnectionString` receives a native `DbConnectionStringBuilder` before connection creation. `ConfigureNpgsql` or `ConfigureMySql` runs inside the matching provider setup, followed by `ConfigureDbContext`. Only the callback for the selected provider is applied.

For MySQL, `MySqlServerVersion` avoids the extra connection used by `ServerVersion.AutoDetect`. Use the version corresponding to your deployment, for example:

```csharp
using System;
using Microsoft.EntityFrameworkCore;
using OptunaSharp.Storages.EFCore;

using var storage = new RDBStorage(
    "mysql://user:password@db.example.com:3306/optuna",
    new EFCoreRdbOptions
    {
        MySqlServerVersion = new MySqlServerVersion(new Version(8, 0, 36)),
    });
```

## Running against a managed server

A managed server (Amazon RDS and Aurora, Google Cloud SQL, Azure Database and the like) is patched, restarted and failed over while your workers run, and its passwords may be rotated. This section is about what the storage does then, and what you have to set.

### Restarts and failovers

A worker outlasts an outage of its server by itself. The operation that meets it waits for up to five minutes and is repeated; the running trial goes on, and its result is stored once the server is back. The log says so once at each end:

```text
PostgreSQL at db.example.com does not answer (Failed to connect to 10.0.0.5:5432: Connection refused). Running trials are kept, and their results are stored when it is back; giving up after 5 min.
PostgreSQL at db.example.com answers again after 48 s.
```

- **What counts as an outage:** a connection that cannot be opened or breaks, a server that is shutting down, starting or out of connections, a statement that runs into its time limit, and a primary that refuses writes because another server has taken over. Mistakes (a wrong value, a missing table, a refused password) fail at once. So does a write to a read-only server from a storage that has never written: that is more likely a connection to a replica.
- **How long:** `EFCoreRdbOptions.OutageTolerance` for one storage, `StorageOutage.DefaultTolerance` for all of them. A failover takes one to two minutes on most services. `TimeSpan.Zero` is Python Optuna's behavior: the first error ends the run, and the result of the running trial is lost.
- **Nothing is done twice.** When the connection breaks before the answer to a commit arrives, the storage looks whether its trial or result is there before it repeats the write.
- **Heartbeats go on.** One that fails is repeated until the server is back, and another worker looks twice before it declares a trial dead, so an outage does not cost live trials.
- **Startup.** Transient connection failures retry within `StorageOutage.StartupTolerance` (one second by default). Set it to zero for a single attempt. The driver still controls pending connection timeouts.
- **Cancelling** a run through its token ends the wait, too.

EF Core's `EnableRetryOnFailure()` is not needed. It is allowed: its attempts come first, and the storage's wait begins when they are used up. On its own it would leave gaps: about one minute in all, no writes during a failover, and on MySQL no connection that breaks during a statement.

### Passwords that change

A URL's password is used for the storage's whole life. For a secret that is rotated, or an access token that expires, supply the password with `PasswordProvider`. It is called for each new connection, and again when the server refuses what it returned:

```csharp
using System.IO;
using OptunaSharp.Storages.EFCore;

using var storage = new RDBStorage(
    "postgresql://worker@db.example.com:5432/optuna?sslmode=verify-full&sslrootcert=/etc/ssl/rds.pem",
    new EFCoreRdbOptions { PasswordProvider = ReadPasswordAsync });

// A mounted Kubernetes secret; for AWS IAM or Microsoft Entra ID return the token here.
static async ValueTask<string> ReadPasswordAsync(CancellationToken stop)
    => (await File.ReadAllTextAsync("/run/secrets/optuna-db/password", stop)).Trim();
```

It works in the same way on MySQL. Give every storage the same method: storages with the same address and provider share their connections. Do not open a new storage with a new URL for each password; the connections of the old ones stay open until the process ends.

### Roles and schemas

- **Least privilege.** Create the tables once, with a role that may: open a storage in a migration job, or let `optuna` do it. The workers' role then needs `SELECT`, `INSERT`, `UPDATE` and `DELETE` on the tables and, on PostgreSQL, `USAGE` on the schema and its sequences. A role with `SELECT` alone can load and show studies. Opening a storage looks which tables exist and sends DDL for missing ones only.
- **Several Optunas in one PostgreSQL database.** Each needs a schema of its own, selected with `?options=-csearch_path=team_b` or `ALTER ROLE … SET search_path`. The storage maps Optuna's enum types to the schema it finds them in. A data source of your own needs that schema: `RDBStorage.MapOptunaEnums(builder, "team_b")`.

### MySQL without strict mode

Amazon Aurora MySQL 3 starts with an empty `sql_mode`, and some older parameter groups have one without strict mode. Such a server cuts a value that does not fit its column and reports success; one attribute above 65,535 bytes then makes the study unreadable, for Python as well. The storage switches strict mode on for its own connections, so the write fails with a `StorageInternalError` instead. Python workers on the same database need `STRICT_TRANS_TABLES` in the server's parameter group. `EnforceStrictMode = false` leaves the server's setting alone.

### Connections

Storages with the same address share one pool for the life of the process, and `Dispose()` does not close it; the drivers close connections that stay idle. Each worker thread uses one connection at a time, and one more while a heartbeat is written. Limit the pool with `Maximum Pool Size` when many processes share a small server. PgBouncer works in transaction mode.

On .NET 8 every distinct address, password and provider keeps a set of EF Core's internal services for the life of the process, some megabytes each.

## Your own data source

When using a data source your application owns, map Optuna's four native enum types before building it:

```csharp
using Npgsql;
using RdbStorage = OptunaSharp.Storages.EFCore.RDBStorage;

var builder = new NpgsqlDataSourceBuilder(
    "Host=localhost;Database=optuna;Username=user;Password=password");
RdbStorage.MapOptunaEnums(builder);
using var dataSource = builder.Build();
using var storage = new RdbStorage(dataSource);
```

A `MySqlDataSource` needs no mapping, but the two flags that EF Core's MySQL provider relies on: `AllowUserVariables=True;UseAffectedRows=False` in its connection string.

The injected data source is caller-owned by default; `ownsDataSource: true` transfers disposal to the storage. Because the data source is already built, `ConfigureConnectionString` and `PasswordProvider` have no effect on it. The other constructors use data sources that are shared per address for the life of the process, so `Dispose()` leaves those open.

The storage is also `IAsyncDisposable`. `DisposeAsync()` closes an owned data source through the driver's asynchronous close, without holding a thread, and leaves the same things open as `Dispose()`. Use `await using` in async code. A DI scope disposed asynchronously, such as an ASP.NET Core request scope, calls it for you. Either method can run first; the second does nothing.

## Concurrency, heartbeats, and schema lifecycle

Each operation creates a short-lived `DbContext`. Trial-update paths use transactions and `SELECT ... FOR UPDATE`, and the implementation handles relevant duplicate-key races. It does not share one `DbContext` between workers.

Trial creation locks the study's row (`SELECT ... FOR UPDATE`) before it inserts the trial and counts the earlier ones for its number, as Optuna's `_create_new_trial` does. Concurrent creators, whether threads of one `Optimize(nJobs: …)`, separate storages or separate processes, therefore number their trials one after another. A deadlock or lock timeout retries the creation up to five times after a random sleep of up to two seconds, as Optuna does; here the same goes for every other write. Until 2026-10-28 the lock was missing: eight workers left 73 distinct trials of 80 on PostgreSQL and 71 on MySQL, and eight separate storages 64 and 33, because creators took the same number. The storage suite now checks these topologies on both servers (`StorageConcurrencyTests`): one storage under `nJobs: 8`, eight separate storages on one study, eight storages popping enqueued trials, and sixteen storages creating one study name.

Many storages may open a fresh database at once, as a fleet of workers starting together does. On PostgreSQL the schema DDL runs in one transaction holding an advisory lock, so the later sessions wait and then find the schema in place. MySQL's `CREATE TABLE IF NOT EXISTS` is already atomic there. Optuna 5.0 fails this case on both servers: 15 of 16 storages raised a duplicate `pg_type` key on PostgreSQL and "Table 'studies' already exists" on MySQL.

`HeartbeatInterval`, `GracePeriod`, and `HeartbeatStaleTrialCallback` enable experimental stale-trial handling with `Study.Optimize`. The default grace period is twice the heartbeat interval. A worker that finds stale trials looks again a few seconds later and fails only those that still do not beat, because after an outage every heartbeat is old. The callback also gets a trial that its worker breaks off when it is [told to stop](../../docs/production.md#stopping). `FailedTrialCallback` is the deprecated alias and cannot be supplied together with the current callback. Heartbeat tests cover stale detection and retry callbacks. Heartbeats are not forwarded by the [gRPC proxy](grpc/index.md).

This package targets `schema_version = 12` and Alembic revision `v3.2.0.a`. It creates missing tables and verifies the revision; PostgreSQL enum creation is guarded by catalog checks. `SkipTableCreation` does not even look for missing tables. `SkipCompatibilityCheck` only disables revision validation.

Unlike the SQLite implementation, this package has no public `Upgrade()` migration runner. For a known older database, its compatibility error directs users to Python Optuna's `optuna storage upgrade --storage ...` command. Coordinate upgrades with database backups and stopped workers; do not treat EF Core `Migrate()` or bypassing the check as an Optuna schema migration.

## Python interoperability

Python applications require the corresponding Python database driver as well as Optuna. The same database and study name can be used from Python:

```python
import optuna

study = optuna.load_study(
    study_name="quadratic",
    storage="postgresql://user:password@localhost:5432/optuna")
print(study.best_value)
```

PostgreSQL uses Optuna's native enum types, generated IDs, and timestamps without time zone; MySQL uses inline enum types, auto-increment IDs, and datetimes. Stored datetimes are naive UTC. Distributions and attributes use Optuna-compatible JSON, while infinite objective values and nonfinite intermediate values use the schema's value tags.

The interop suite covers both directions against real PostgreSQL/MySQL servers. Those tests require their database containers and Python dependencies; the presence of a test is not a claim that an arbitrary deployment has been exercised.

## Implementation and verification

- [Storage implementation](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.EFCore/Storages/Rdb/RDBStorage.cs), [options](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.EFCore/Storages/Rdb/EFCoreRdbOptions.cs), and [schema](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Storage.EFCore/Storages/Rdb/RdbSchema.cs)
- [Database, configuration, and heartbeat tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/EFCoreRdbStorageTests.cs)
- [Outages, lost answers, changed passwords, roles and schemas](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/EFCoreOutageTests.cs)
- [URL parsing tests](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Storage/EFCoreRdbUrlTests.cs)
- [Python/PostgreSQL/MySQL interoperability](https://github.com/SciSharp/OptunaSharp/blob/main/test/OptunaSharp.Tests.Interop/EFCoreRdbInteropParityTests.cs)
