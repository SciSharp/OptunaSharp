using System;
using System.Data.Common;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Infrastructure;
using Npgsql.EntityFrameworkCore.PostgreSQL.Infrastructure;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     Configuration for the EF Core <see cref="RDBStorage" /> — the Optuna
///     (<c>optuna.storages.RDBStorage</c>) knobs, what the storage does by itself on a server that restarts, fails
///     over or changes its passwords, and a connection-string escape hatch. A <c>null</c> value leaves the
///     provider's or the library's default in place.
/// </summary>
public sealed class EFCoreRdbOptions
{
    // ------------------------------------------------------------------ RDBStorage (Optuna) knobs

    /// <summary>Skip the alembic schema-compatibility check (Python <c>skip_compatibility_check</c>).</summary>
    public bool SkipCompatibilityCheck { get; set; }

    /// <summary>Skip creating the tables — assume they already exist (Python <c>skip_table_creation</c>).</summary>
    public bool SkipTableCreation { get; set; }

    /// <summary>Heartbeat recording interval in seconds (experimental). Must be positive when set.</summary>
    public int? HeartbeatInterval { get; set; }

    /// <summary>
    ///     Grace period in seconds before a running trial is failed from its last heartbeat.
    ///     Defaults to <c>2 * HeartbeatInterval</c> when <c>null</c>. Must be positive when set.
    /// </summary>
    public int? GracePeriod { get; set; }

    /// <summary>Callback invoked after each heartbeat-stale trial is failed.</summary>
    public Action<Study, FrozenTrial>? HeartbeatStaleTrialCallback { get; set; }

    /// <summary>
    ///     Deprecated alias of <see cref="HeartbeatStaleTrialCallback" /> (Python
    ///     <c>failed_trial_callback</c>, deprecated in v4.9.0, removed in v6.0.0). Specifying both this
    ///     and <see cref="HeartbeatStaleTrialCallback" /> is an error; specifying this alone is used as
    ///     the effective callback and emits a deprecation warning. Use
    ///     <see cref="HeartbeatStaleTrialCallback" /> instead.
    /// </summary>
    public Action<Study, FrozenTrial>? FailedTrialCallback { get; set; }

    // ------------------------------------------------------------------ running against a server

    /// <summary>
    ///     How long an operation waits for a server that does not answer, or that refuses writes during a failover, before it
    ///     fails. <c>null</c>, the default, follows <see cref="StorageOutage.DefaultTolerance" /> (5 minutes);
    ///     <see cref="TimeSpan.Zero" /> fails at the first error, as Python Optuna does.
    /// </summary>
    /// <remarks>
    ///     Covers every read and write, heartbeats included, but not the opening of a storage, so that a wrong address or password
    ///     shows at once. A write whose answer was lost is looked up before it is repeated, so no result is stored twice and no
    ///     trial is created twice. <c>EnableRetryOnFailure()</c> is not needed for any of this; where an application sets it,
    ///     EF Core's own attempts come first, and the wait begins when they are used up.
    /// </remarks>
    public TimeSpan? OutageTolerance { get; set; }

    /// <summary>
    ///     Optional external authority for deployments that can have two writable servers. Return a unique,
    ///     stable election term only when this connection reaches the elected primary. Return null when
    ///     leadership is unknown or the connection points elsewhere.
    /// </summary>
    /// <remarks>
    ///     The storage binds to the first confirmed term. Open a new storage after an election and reload
    ///     the study. The callback receives the open connection and its current transaction, if any. It
    ///     must be thread-safe, use bounded waits and consult an independent source of leadership. It
    ///     must leave the connection and transaction open. Never infer authority solely from writability.
    ///     The check supplements server-side fencing. A client cannot prevent a demoted server accepting
    ///     a commit after the final check.
    /// </remarks>
    public Func<DbConnection, DbTransaction?, string?>? PrimaryEpochProvider { get; set; }

    /// <summary>
    ///     Positive, never reused token for an externally provisioned writer fence. By default no fence is used.
    /// </summary>
    /// <remarks>
    ///     Initialize the Optuna schema first. Provision an <c>optunasharp_write_fence</c> table with a single
    ///     row at <c>fence_id = 1</c> and a <c>BIGINT token</c>. Writers lock this row in shared mode through
    ///     commit. Advance it with an UPDATE during handoff, then open new storages with the new token.
    ///     Every writer must participate. Independently writable replicas require external isolation as well.
    /// </remarks>
    public long? DatabaseFenceToken { get; set; }

    /// <summary>
    ///     Supplies the password each time a new connection to the server is opened: for a secret that is rotated, and for access
    ///     tokens that expire, such as AWS IAM and Microsoft Entra ID issue them. <c>null</c>, the default, uses the password of
    ///     the URL or connection string for as long as the storage lives.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Called for new physical connections only, not for each operation, because connections are pooled; a connection
    ///         that is open already keeps working after a rotation. The provider should cache what is expensive to get, and it has
    ///         to be safe to call from several threads. A password in the URL is ignored once a provider is set. Applies when
    ///         OptunaSharp builds the connections from a URL or connection string; a data source that you pass in brings its own.
    ///     </para>
    ///     <para>
    ///         A password that the server refuses is asked for again as long as <see cref="OutageTolerance" /> allows, which
    ///         covers the moment in a rotation when the secret and the server disagree, and so is a provider that throws.
    ///     </para>
    ///     <para>
    ///         Pass the same delegate to every storage (a static method, or a method of one long-lived object): connections are
    ///         shared between storages with the same address and provider. Opening a new storage with a new URL for each
    ///         password is the wrong way round: its pool stays open for the life of the process.
    ///     </para>
    /// </remarks>
    public Func<CancellationToken, ValueTask<string>>? PasswordProvider { get; set; }

    /// <summary>
    ///     Whether a MySQL server is made to refuse a value that does not fit its column. <c>true</c> by default. Ignored on
    ///     PostgreSQL, which always refuses.
    /// </summary>
    /// <remarks>
    ///     [Misaligned] A server without strict mode, which is how Amazon Aurora MySQL 3 starts, cuts such a value and reports
    ///     success. One attribute above 65,535 bytes then makes the study unreadable for every worker, in Python as well. With
    ///     this option the write fails with a <see cref="StorageInternalError" /> instead. It costs one query when the storage is
    ///     opened, and one short statement per operation on a server that is not strict. Set it to <c>false</c> for a proxy that
    ///     does not allow session settings.
    /// </remarks>
    public bool EnforceStrictMode { get; set; } = true;

    // ------------------------------------------------------------------ connection-string escape hatch

    /// <summary>
    ///     Final tweak of the connection-string builder before the data source is built — the escape
    ///     hatch for any provider connection-string keyword the URL doesn't carry (e.g.
    ///     <c>["SSL Mode"] = "Require"</c>, pooling, timeouts). The argument is an
    ///     <c>NpgsqlConnectionStringBuilder</c> or <c>MySqlConnectionStringBuilder</c> (both derive
    ///     from <see cref="DbConnectionStringBuilder" />). Applies only when OptunaSharp builds the
    ///     connection from a URL/native connection string; ignored when you inject your own data source.
    /// </summary>
    public Action<DbConnectionStringBuilder>? ConfigureConnectionString { get; set; }

    // ------------------------------------------------------------------ EF Core / provider surface

    /// <summary>
    ///     Configure the whole <see cref="DbContextOptionsBuilder" /> — the general EF Core surface,
    ///     applied to every context this storage creates. Use for logging
    ///     (<c>LogTo</c>/<c>UseLoggerFactory</c>), <c>EnableSensitiveDataLogging</c>, interceptors,
    ///     <c>UseQueryTrackingBehavior</c>, and the like. Runs after the provider is wired up.
    /// </summary>
    public Action<DbContextOptionsBuilder>? ConfigureDbContext { get; set; }

    /// <summary>
    ///     Configure the Npgsql (PostgreSQL) provider — the golden-standard Npgsql/EF surface:
    ///     <c>CommandTimeout</c>, <c>MigrationsHistoryTable</c>, <c>EnableRetryOnFailure()</c> (allowed, since
    ///     this storage wraps its transactions in the execution strategy, but not needed: see
    ///     <see cref="OutageTolerance" />), etc. Ignored on MySQL. OptunaSharp's own enum mapping is applied
    ///     first, then this.
    /// </summary>
    public Action<NpgsqlDbContextOptionsBuilder>? ConfigureNpgsql { get; set; }

    /// <summary>
    ///     Configure the Pomelo (MySQL) provider — <c>CommandTimeout</c>, <c>EnableStringComparisonTranslations</c>,
    ///     <c>EnableRetryOnFailure()</c> (allowed, not needed; see <see cref="ConfigureNpgsql" />), etc. Ignored on
    ///     PostgreSQL.
    /// </summary>
    /// <remarks>
    ///     On MySQL <c>EnableRetryOnFailure()</c> alone would leave gaps: it does not repeat a statement or a commit during which
    ///     the connection breaks, nor a write that a server refuses during a failover. <see cref="OutageTolerance" /> covers both.
    /// </remarks>
    public Action<MySqlDbContextOptionsBuilder>? ConfigureMySql { get; set; }

    /// <summary>
    ///     The MySQL <see cref="ServerVersion" /> to target. When <c>null</c> (the default), OptunaSharp
    ///     opens a probe connection to auto-detect it (<c>ServerVersion.AutoDetect</c>); set it
    ///     explicitly (e.g. <c>new MySqlServerVersion(new Version(8, 0, 36))</c>) to skip that probe.
    ///     Ignored on PostgreSQL.
    /// </summary>
    public ServerVersion? MySqlServerVersion { get; set; }
}
