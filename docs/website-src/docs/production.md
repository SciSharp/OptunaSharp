# In production

This page is for studies that run for days, on several machines, against a server that is patched, restarted or failed
over meanwhile. It follows a worker from its start to its end, and then lists what to set for each storage.

| What happens | What OptunaSharp does | What you set |
|---|---|---|
| A worker [starts](#start) | It opens the storage and joins the study, or says at once what is wrong | A restart policy |
| [The server is away](#when-the-server-is-away): a restart, a failover, a broken network | It keeps the running trial, waits up to 5 minutes, and stores the result when the server is back | Nothing, or a longer time |
| [The server comes back without its last trials](#when-the-server-has-lost-trials) | On Redis, the workers put them back | Persistence on the server |
| The worker is [told to stop](#stopping) | It starts no more trials. The running one finishes, or goes back into the queue | The cancellation token |
| The worker is [killed](#when-a-worker-is-killed) | Another worker runs its trial again | Heartbeats |

Python Optuna ends a run at the first error of its storage, and the result just computed is lost with it.

## Start

This worker does everything that the table says, here with [PostgreSQL or MySQL](../integrations/storage/ef-core.md):

```csharp
using OptunaSharp;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.EFCore;

using var signals = StopSignals.Listen();   // SIGTERM and Ctrl+C cancel signals.Token
using var storage = new RDBStorage(
    Environment.GetEnvironmentVariable("OPTUNA_STORAGE")!,   // postgresql://… or mysql://…
    new EFCoreRdbOptions
    {
        HeartbeatInterval = 60,   // a running trial shows every minute that it is alive
        GracePeriod = 180,        // after three minutes without a sign it counts as lost,
        HeartbeatStaleTrialCallback = new RetryHeartbeatStaleTrialCallback(maxRetry: 3),   // and is queued again
    });

var study = Optuna.CreateStudy(
    storage: storage, studyName: "ranking-v7", loadIfExists: true, sampler: new TPESampler());
try
{
    // Every worker runs until the study has 1,000 finished trials, whoever ran them.
    study.Optimize(Objective, callbacks: [new MaxTrialsCallback(1000)], ct: signals.Token);
}
catch (OperationCanceledException) when (signals.Token.IsCancellationRequested)
{
    Console.WriteLine("Told to stop.");
}
```

- **All workers are the same program.** With `loadIfExists: true` the first one creates the study and the others join it.
- **Startup.** The first connection retries transient failures for up to one second by default.
  Set `StorageOutage.StartupTolerance = TimeSpan.Zero` to disable these retries. Driver timeouts
  still apply to each pending connection. Invalid credentials and configuration errors fail immediately.
- **Do not give the samplers of a fleet one fixed seed.** They would propose the same points.

## When the server is away

When a server restarts or fails over, the worker retries transient failures within its budget.
A lost write reply requires confirmation. If the original gRPC server can no longer confirm
a trial allocation, claim or setter, reload the study after `Aborted` before issuing another write.
The worker logs the start and end of an outage.

```text
PostgreSQL at db.example.com does not answer (Failed to connect to 10.0.0.5:5432: Connection refused). Running trials are kept, and their results are stored when it is back; giving up after 5 min.
PostgreSQL at db.example.com answers again after 48 s.
```

After five minutes the worker gives up with the error it met. Set another time for the whole process, or for one storage
with the `OutageTolerance` that each of them has:

```csharp
StorageOutage.DefaultTolerance = TimeSpan.FromMinutes(30);
```

`TimeSpan.Zero` switches off everything on this page that Python Optuna does not do.

A mistake (a refused password, a missing table, an invalid value) fails at once. SQLite and journal files have no server
that could be away. Python workers on the same storage end at the first error, so their orchestrator has to restart them.

## When the server has lost trials

Redis confirms a write before its replicas have it. A replica that takes over can lack the last trials, and a server
without persistence comes back empty. OptunaSharp's workers notice that and put back what they know. Running trials go
on, and each keeps its own values. The [Redis page](../integrations/storage/redis/index.md#when-a-failover-loses-records)
has the details, and the settings that make such losses rare.

A managed PostgreSQL or MySQL with high availability confirms a write when the standby has it too, so nothing is lost.
When you restore a backup, or fail over to a replica that was behind, stop the workers first: a trial that they are
running may not exist there.

## Stopping

`docker stop`, Kubernetes and most orchestrators send SIGTERM and kill the process some seconds later. `StopSignals` turns
the signal into a cancelled token; in a .NET host use the host's own ([below](#in-a-net-host)). No trial starts then, and
the running one either

- **finishes**, if the objective ignores the token. Give the container enough time for it: `docker stop --time`, or
  Kubernetes' `terminationGracePeriodSeconds`. Or it
- **breaks off**, if the objective looks at `trial.CancellationToken`. The trial is stored as failed. With a
  `HeartbeatStaleTrialCallback`, as above, it is also queued again, and the next worker runs its parameters.

Redis, journal files and the gRPC proxy have no such callback. There the objective can queue its trial again itself:

```csharp
using OptunaSharp.Collections;

double Objective(Trial trial)
{
    double lr = trial.SuggestFloat("lr", 1e-5, 1e-1, log: true);
    try
    {
        return Train(lr, trial.CancellationToken);
    }
    catch (OperationCanceledException) when (trial.CancellationToken.IsCancellationRequested)
    {
        trial.Study.EnqueueTrial(new OrderedDict<string, object?>(trial.Params));
        throw;
    }
}
```

## When a worker is killed

A process that is killed, or a machine that disappears, leaves its trial `Running`. With heartbeats (PostgreSQL, MySQL,
SQLite) the other workers notice that when they start their next trial: they store it as failed and pass it to the
callback. The grace period should be longer than a network can be away, or live trials are given up. A worker whose trial
was given up says so in the log and goes on with the next one.

Redis, journal files and the gRPC proxy have no heartbeats, as in Python. A trial that stays `Running` holds nobody up.
To run such trials again, look for those that began longer ago than any trial can take:

```csharp
using OptunaSharp.Collections;

DateTime longAgo = DateTime.Now - TimeSpan.FromHours(12);
foreach (FrozenTrial lost in study.GetTrials(states: [TrialState.Running]).Where(t => t.DatetimeStart < longAgo))
{
    study.EnqueueTrial(new OrderedDict<string, object?>(lost.Params));
    study.Tell(lost.Number, state: TrialState.Fail);
}
```

## In a .NET host

Every package has `Add…` methods for `Microsoft.Extensions.DependencyInjection`. The host already turns SIGTERM and Ctrl+C
into a token:

```csharp
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using OptunaSharp;
using OptunaSharp.Extensions;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.EFCore;
using OptunaSharp.Storages.EFCore.Extensions;

HostApplicationBuilder builder = Host.CreateApplicationBuilder(args);
builder.Services
    .AddEFCoreStorage(builder.Configuration["OptunaStorage"]!, new EFCoreRdbOptions
    {
        HeartbeatInterval = 60,
        GracePeriod = 180,
        HeartbeatStaleTrialCallback = new RetryHeartbeatStaleTrialCallback(maxRetry: 3),
    })
    .AddOptunaSampler(_ => new TPESampler())
    .AddOptunaStudyFactory(o => o.LoadIfExists = true);
builder.Services.Configure<HostOptions>(o => o.ShutdownTimeout = TimeSpan.FromMinutes(2));   // for the running trial
builder.Services.AddHostedService<Tuner>();

using IHost host = builder.Build();
host.Services.GetRequiredService<BaseStorage>();   // opens it now, so that a wrong address ends the start
host.Run();

sealed class Tuner(IOptunaStudyFactory studies) : BackgroundService
{
    protected override Task ExecuteAsync(CancellationToken stoppingToken) => Task.Run(
        () => studies.CreateStudy("ranking-v7").Optimize(Objective, nTrials: 100, ct: stoppingToken),
        CancellationToken.None);
}
```

- **Several databases.** Each `Add…` call registers a storage of its own. Give them keys, and each a study factory with
  the same key; a constructor then asks for `[FromKeyedServices("reports")] IOptunaStudyFactory studies`:

  ```csharp
  builder.Services.AddKeyedSingleton<BaseStorage>("reports", (_, _) => new RDBStorage(reportsUrl));
  builder.Services.AddKeyedSingleton<BaseStorage>("trials", (_, _) => new RDBStorage(trialsUrl));
  builder.Services.AddKeyedOptunaStudyFactory("reports", o => o.LoadIfExists = true);
  builder.Services.AddKeyedOptunaStudyFactory("trials", o => o.LoadIfExists = true);
  ```

- **Settings of a Redis or gRPC storage** go into the overload that takes a factory:

  ```csharp
  using OptunaSharp.Storages.Journal;
  using OptunaSharp.Storages.Journal.Extensions;

  builder.Services.AddStackExchangeRedisJournalStorage(_ =>
      new StackExchangeJournalRedisBackend("redis://cache.example.com:6379", prefix: "ranking")
      {
          OutageTolerance = TimeSpan.FromMinutes(30),
      });
  ```

- **Closing.** The container closes the storages and connections that it has built, at the end of their scope or its own.
- **A sampler serves one study.** The factory builds a new one for each. For the [OptunaHub](../integrations/python/optunahub.md)
  samplers, which are registered per scope, create a scope for every study.

## Settings for each storage

| Storage | What matters in production |
|---|---|
| [PostgreSQL, MySQL](../integrations/storage/ef-core.md#running-against-a-managed-server) | Heartbeats. A certificate that is checked. A `PasswordProvider` when the password is rotated. A role that may not change the schema |
| [Redis](../integrations/storage/redis/index.md#in-production) | A server that does not throw keys away (`maxmemory-policy`), and persistence. In a cluster a prefix with a hash tag, such as `{ranking}` |
| [gRPC proxy](../integrations/storage/grpc/server.md#in-production) | TLS or a closed network. Two servers behind one address can be replaced one after the other without stopping a worker |
| [SQLite](../integrations/storage/sqlite.md#write-ahead-log) | One machine, a local disk, a few workers |
| [Journal file](storage.md#journal-file-storage-persistent-shareable) | One machine, a local disk |
| [Artifacts in a cloud](../integrations/artifacts/index.md#retries) | The store repeats what fails for a moment. A server that falls silent ends an attempt after one to two minutes |

## What to watch for in the log

The workers write to standard error unless you [send the log elsewhere](logging.md). Besides the lines above:

| Line | What it means |
|---|---|
| `… did not come back within 5 min (…).` | The storage has given up, and the worker ends with an error |
| `… has come back without the last 12 records of the journal, …` | Redis has lost trials, and they were put back. Look at its persistence and its replicas |
| `Trial 7 was given up by another worker while it was running, …` | Its heartbeats were missing for longer than the grace period |
| `… throws away keys of its own choice when its memory is full …` | The Redis server is set up as a cache. Studies will be damaged when it is full |
| `… could not be opened: …` | The storage named here refused the connection at the start |

## See also

[Easy parallelization](key-features/parallelization.md) · [Storage](storage.md) · [Logging](logging.md) ·
[Artifacts](artifacts.md) · [Command-line tool](../integrations/cli.md) ·
[THREADING.md](https://github.com/SciSharp/OptunaSharp/blob/main/docs/THREADING.md)
