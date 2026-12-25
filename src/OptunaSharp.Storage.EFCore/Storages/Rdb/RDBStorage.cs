using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Data.Common;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using MySqlConnector;
using Npgsql;
using Npgsql.NameTranslation;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     RDB storage on PostgreSQL and MySQL, over Entity Framework Core. Port of
///     <c>optuna/storages/_rdb/storage.py: RDBStorage</c> for server databases — the EF Core sibling
///     of <c>OptunaSharp.Storage.Sqlite</c>'s hand-SQL <c>RDBStorage</c>. It maps Optuna's SQLAlchemy
///     models one-to-one (see <see cref="OptunaRdbContext" />) against the exact schema SQLAlchemy
///     generates (created by <see cref="RdbSchema" />), with the <c>alembic_version</c> =
///     <c>v3.2.0.a</c> + <c>schema_version</c> = 12 pins, so Python Optuna and OptunaSharp can share
///     the same PostgreSQL/MySQL database.
///
///     <para>Like Optuna, this backend is meant to be wrapped in a <see cref="CachedStorage" />: it
///     implements <see cref="ICachedStorageBackend" /> and
///     <see cref="StorageFunctions.GetStorage(BaseStorage?)" /> wraps it automatically (Python's
///     <c>get_storage</c> returns <c>_CachedStorage(RDBStorage(...))</c>).</para>
///
///     <para><b>Concurrency.</b> A short-lived <see cref="OptunaRdbContext" /> is created per operation
///     (EF Core contexts are not thread-safe); the read-modify-write paths Optuna guards with
///     <c>SELECT … FOR UPDATE</c> take the same row lock (PostgreSQL/MySQL support it, unlike SQLite),
///     and duplicate-key races are ignored exactly as Optuna's <c>ignore_integrity_error</c> does.</para>
/// </summary>
/// <example>
///     <code>
///     using var storage = new RDBStorage("postgresql://user:pass@localhost:5432/optuna");
///     var study = Optuna.CreateStudy(storage: storage);
///     study.Optimize(t => Math.Pow(t.SuggestFloat("x", -100, 100), 2), nTrials: 10);
///     </code>
/// </example>
public sealed class RDBStorage : BaseStorage, ICachedStorageBackend, IDisposable, IAsyncDisposable
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._rdb.storage");

    private RdbProvider _provider;
    private DbContextOptions<OptunaRdbContext> _ctxOptions = null!;
    private NpgsqlDataSource? _dataSource;
    private bool _ownsDataSource;

    private int? _heartbeatInterval;
    private int? _gracePeriod;
    private Action<Study, FrozenTrial>? _heartbeatStaleTrialCallback;

    /// <summary>The storage URL/connection string this storage was opened with.</summary>
    public string Url { get; private set; } = "";

    /// <summary>The RDB provider (PostgreSQL or MySQL) resolved from the URL.</summary>
    public RdbProvider Provider => _provider;

    /// <summary>
    ///     Create an RDB storage from a SQLAlchemy-style URL — the Optuna-faithful constructor
    ///     (<c>optuna.storages.RDBStorage(url, …)</c>). The scheme selects the provider:
    ///     <c>postgresql[+driver]://…</c> → PostgreSQL (Npgsql), <c>mysql[+driver]://…</c> → MySQL
    ///     (Pomelo). SQLite URLs are rejected (use <c>OptunaSharp.Storage.Sqlite</c>).
    /// </summary>
    /// <param name="url">The database connection URL to resolve.</param>
    /// <param name="skipCompatibilityCheck">Whether to skip checking the stored Alembic revision against the supported schema.</param>
    /// <param name="skipTableCreation">Whether to assume schema tables already exist.</param>
    /// <param name="heartbeatInterval">Heartbeat recording interval in seconds, or null to disable recording; positive when supplied.</param>
    /// <param name="gracePeriod">Seconds after the latest heartbeat before a running trial is stale; defaults to twice the heartbeat interval.</param>
    /// <param name="heartbeatStaleTrialCallback">Callback invoked after a stale trial is failed, or null for no callback.</param>
    /// <param name="failedTrialCallback">Deprecated alias of the stale-trial callback; cannot be supplied together with its replacement.</param>
    public RDBStorage(
        string url,
        bool skipCompatibilityCheck = false,
        bool skipTableCreation = false,
        int? heartbeatInterval = null,
        int? gracePeriod = null,
        Action<Study, FrozenTrial>? heartbeatStaleTrialCallback = null,
        Action<Study, FrozenTrial>? failedTrialCallback = null)
        : this(url, new EFCoreRdbOptions
        {
            SkipCompatibilityCheck = skipCompatibilityCheck,
            SkipTableCreation = skipTableCreation,
            HeartbeatInterval = heartbeatInterval,
            GracePeriod = gracePeriod,
            HeartbeatStaleTrialCallback = heartbeatStaleTrialCallback,
            FailedTrialCallback = failedTrialCallback,
        })
    {
    }

    /// <summary>Create an RDB storage from a URL with the full <see cref="EFCoreRdbOptions" /> surface.</summary>
    /// <param name="url">
    ///     A SQLAlchemy PostgreSQL, MySQL or MariaDB URL, read as Python Optuna reads it (see <see cref="RdbUrl" />): the
    ///     driver after <c>+</c> must be one SQLAlchemy ships, query arguments are the driver's connection parameters
    ///     (libpq's for PostgreSQL, PyMySQL's or MySQLdb's for MySQL), and <c>{SCHEMA_VERSION}</c> is filled in with
    ///     Python's <c>str.format</c>, so other braces must be doubled.
    /// </param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <exception cref="ArgumentNullException"><paramref name="url" /> or <paramref name="options" /> is null.</exception>
    /// <exception cref="ArgumentException">The URL does not parse, or names an unknown dialect, driver or plugin.</exception>
    /// <exception cref="ValueError">An invalid heartbeat option, a template or port error, or a driver value check.</exception>
    /// <exception cref="TypeError">A connection argument the driver refuses by type or name.</exception>
    /// <exception cref="FormatException">libpq refuses the PostgreSQL connection info or one of its values.</exception>
    /// <exception cref="NotImplementedException">PyMySQL's refusal of <c>compress</c> and <c>named_pipe</c>.</exception>
    /// <exception cref="NotSupportedException">A driver without an OptunaSharp counterpart, or an argument the .NET driver cannot express.</exception>
    /// <exception cref="InvalidOperationException">An asyncio driver, or a server-side failure while the schema is checked.</exception>
    public RDBStorage(string url, EFCoreRdbOptions options)
    {
        ArgumentNullException.ThrowIfNull(url);
        ArgumentNullException.ThrowIfNull(options);
        // RDBStorage.__init__ fills the template, validates the heartbeat arguments, then lets SQLAlchemy parse the
        // URL: the hook keeps an invalid option and an invalid URL failing in that order.
        var (provider, builder) = RdbUrl.Parse(url, () => ValidateOptions(options));
        // ConfigureConnectionString is applied once, in InitFromConnectionString, for every path. Url is the filled
        // URL, as Python's RDBStorage.url is.
        InitFromConnectionString(provider, builder.ConnectionString, options, RdbUrl.Filled(url));
    }

    /// <summary>
    ///     Create an RDB storage from an explicit provider + native ADO.NET connection string (BYO
    ///     connection string). The "feel like the client, not Optuna" form.
    /// </summary>
    /// <param name="provider">The relational database dialect whose connection and SQL rules apply.</param>
    /// <param name="connectionString">The native provider connection string.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    public RDBStorage(RdbProvider provider, string connectionString, EFCoreRdbOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(connectionString);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);
        InitFromConnectionString(provider, connectionString, options, connectionString);
    }

    /// <summary>
    ///     Create a PostgreSQL RDB storage from a native <see cref="NpgsqlConnectionStringBuilder" /> —
    ///     the golden-standard "feel like Npgsql" form. Every Npgsql connection-string knob (pooling,
    ///     SSL, timeouts, …) is yours to set on the builder.
    /// </summary>
    /// <param name="connectionStringBuilder">The native provider connection-string builder, customized before the connection opens.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    public RDBStorage(NpgsqlConnectionStringBuilder connectionStringBuilder, EFCoreRdbOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(connectionStringBuilder);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);
        string cs = connectionStringBuilder.ConnectionString;
        InitFromConnectionString(RdbProvider.PostgreSql, cs, options, cs);
    }

    /// <summary>
    ///     Create a MySQL RDB storage from a native <see cref="MySqlConnectionStringBuilder" /> — the
    ///     golden-standard "feel like MySqlConnector" form.
    /// </summary>
    /// <param name="connectionStringBuilder">The native provider connection-string builder, customized before the connection opens.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    public RDBStorage(MySqlConnectionStringBuilder connectionStringBuilder, EFCoreRdbOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(connectionStringBuilder);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);
        string cs = connectionStringBuilder.ConnectionString;
        InitFromConnectionString(RdbProvider.MySql, cs, options, cs);
    }

    /// <summary>
    ///     Create a PostgreSQL RDB storage over a <see cref="NpgsqlDataSource" /> you built and own —
    ///     the fullest "feel like Npgsql" form (your own pooling, logging, type mappings, …). The data
    ///     source <b>must have Optuna's enum types mapped</b>; build it with
    ///     <see cref="MapOptunaEnums(NpgsqlDataSourceBuilder)" />:
    ///     <code>
    ///     var dsb = new NpgsqlDataSourceBuilder(connString);
    ///     RDBStorage.MapOptunaEnums(dsb);
    ///     dsb.UseLoggerFactory(myLoggerFactory);      // …any Npgsql configuration you like
    ///     using var storage = new RDBStorage(dsb.Build(), ownsDataSource: true);
    ///     </code>
    ///     <para><b>.NET 8 footgun:</b> reuse ONE data source for every storage on the same database. Npgsql's
    ///     EF Core 8 provider builds a separate EF service provider per data-source instance and EF Core
    ///     fails every new context in the process once more than twenty exist, so building a fresh data
    ///     source per storage breaks a long-running .NET 8 process (EF Core 9 / net10.0 is unaffected). The
    ///     URL and connection-string constructors already share one per connection string.</para>
    /// </summary>
    /// <param name="ownsDataSource">
    ///     When <c>true</c>, <see cref="Dispose" /> disposes the data source; when <c>false</c>
    ///     (default), the caller retains ownership.
    /// </param>
    /// <param name="dataSource">The PostgreSQL data source providing pooled connections and enum mappings.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    public RDBStorage(NpgsqlDataSource dataSource, EFCoreRdbOptions? options = null, bool ownsDataSource = false)
    {
        ArgumentNullException.ThrowIfNull(dataSource);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);

        _provider = RdbProvider.PostgreSql;
        Url = dataSource.ConnectionString;
        SetHeartbeat(options);
        _dataSource = dataSource;
        _ownsDataSource = ownsDataSource;
        _ctxOptions = BuildPostgresOptions(dataSource, options);
        Initialize(options);
    }

    // ------------------------------------------------------------------ bootstrap

    /// <summary>Resolves heartbeat configuration and the deprecated callback alias.</summary>
    /// <param name="o">The configured storage options; null-valued settings leave provider defaults unchanged.</param>
    private void SetHeartbeat(EFCoreRdbOptions o)
    {
        _heartbeatInterval = o.HeartbeatInterval;
        _gracePeriod = o.GracePeriod;
        // Python: `heartbeat_stale_trial_callback or failed_trial_callback` — the deprecated alias is
        // used only when the primary is unset (ValidateOptions rejects specifying both).
        _heartbeatStaleTrialCallback = o.HeartbeatStaleTrialCallback ?? o.FailedTrialCallback;
    }

    /// <summary>Builds provider resources from a native connection string and initializes the storage.</summary>
    /// <param name="provider">The relational database dialect whose connection and SQL rules apply.</param>
    /// <param name="connString">The native provider connection string.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <param name="url">The database connection URL to resolve.</param>
    private void InitFromConnectionString(RdbProvider provider, string connString, EFCoreRdbOptions options, string url)
    {
        _provider = provider;
        Url = url;
        SetHeartbeat(options);

        if (provider == RdbProvider.PostgreSql)
        {
            var csb = new NpgsqlConnectionStringBuilder(connString);
            options.ConfigureConnectionString?.Invoke(csb);
            // One data source per connection string, shared — NOT one per storage: Npgsql's EF Core 8
            // provider gives every data-source instance its own EF service provider and EF Core fails the
            // whole process past ~20 of them (see SharedPostgresDataSource). Shared, so never ours to dispose.
            _dataSource = SharedPostgresDataSource(csb.ConnectionString);
            _ownsDataSource = false;
            _ctxOptions = BuildPostgresOptions(_dataSource, options);
        }
        else
        {
            // MySQL / MariaDB. AllowUserVariables + UseAffectedRows are Pomelo's recommended flags so
            // SaveChanges sees the rows it matched, not just the rows it changed.
            var csb = new MySqlConnectionStringBuilder(connString)
            {
                AllowUserVariables = true,
                UseAffectedRows = false,
            };
            options.ConfigureConnectionString?.Invoke(csb);
            _ctxOptions = BuildMySqlOptions(csb.ConnectionString, options);
        }

        Initialize(options);
    }

    /// <summary>Builds EF Core options with PostgreSQL enum mappings and user configuration.</summary>
    /// <param name="dataSource">The PostgreSQL data source providing pooled connections and enum mappings.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <returns>Configured PostgreSQL EF Core options shared by operation-scoped contexts.</returns>
    private static DbContextOptions<OptunaRdbContext> BuildPostgresOptions(NpgsqlDataSource dataSource, EFCoreRdbOptions options)
    {
        var ob = new DbContextOptionsBuilder<OptunaRdbContext>();
        ob.UseNpgsql(dataSource, npg =>
        {
#if !NET8_0
            // EF Core 9 (net10.0): register the native enum types on the EF provider via the v9
            // options-builder MapEnum. On net8.0 (EF Core 8) that API does not exist; the model's
            // HasPostgresEnum (OptunaRdbContext.OnModelCreating) fills that role, while the data-source
            // MapEnum (MapOptunaEnums, applied to _dataSource on both TFMs) performs the value conversion.
            MapPostgresEnums(npg);
#endif
            options.ConfigureNpgsql?.Invoke(npg);
        });
        options.ConfigureDbContext?.Invoke(ob);
        return ob.Options;
    }

    /// <summary>Builds EF Core options for MySQL, detecting its server version when none is supplied.</summary>
    /// <param name="connString">The native provider connection string.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <returns>Configured MySQL EF Core options shared by operation-scoped contexts.</returns>
    private static DbContextOptions<OptunaRdbContext> BuildMySqlOptions(string connString, EFCoreRdbOptions options)
    {
        var ob = new DbContextOptionsBuilder<OptunaRdbContext>();
        ServerVersion version = options.MySqlServerVersion ?? ServerVersion.AutoDetect(connString);
        ob.UseMySql(connString, version, my => options.ConfigureMySql?.Invoke(my));
        options.ConfigureDbContext?.Invoke(ob);
        return ob.Options;
    }

    // Port of the heartbeat validation + warnings block of `RDBStorage.__init__`
    // (optuna/storages/_rdb/storage.py) — the exact order matters (the experimental warning fires
    // before the grace-period check; the deprecation warning fires after the "specify only one" check).
    /// <summary>Rejects invalid heartbeat settings and conflicting callback aliases before opening storage.</summary>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <exception cref="NumSharp.ValueError">A heartbeat interval or grace period is nonpositive, or both callback aliases are supplied.</exception>
    private static void ValidateOptions(EFCoreRdbOptions options)
    {
        if (options.HeartbeatInterval is not null)
        {
            if (options.HeartbeatInterval <= 0)
                throw new ValueError("The value of `heartbeat_interval` should be a positive integer.");
            // Optuna raises an ExperimentalWarning (warn_experimental_argument) for heartbeat_interval.
            // OptunaSharp targets the Optuna 5.x surface and treats it as stable, so it is omitted.
        }
        if (options.GracePeriod is not null and <= 0)
            throw new ValueError("The value of `grace_period` should be a positive integer.");
        if (options.HeartbeatStaleTrialCallback is not null && options.FailedTrialCallback is not null)
            throw new ValueError(
                "Specify only one of `heartbeat_stale_trial_callback` and `failed_trial_callback`.");
        if (options.FailedTrialCallback is not null)
            OptunaWarnings.Warn(
                "`failed_trial_callback` has been deprecated in v4.9.0. This feature will be removed in " +
                "v6.0.0. See https://github.com/optuna/optuna/releases/tag/v4.9.0. " +
                "Use `heartbeat_stale_trial_callback` instead.",
                WarningCategory.FutureWarning);
    }

    private static readonly NpgsqlNullNameTranslator _verbatim = new();

    // The process-wide PostgreSQL data sources of the URL / connection-string constructors, one per final
    // connection string. Lazy so concurrent first opens of the same database build exactly one.
    private static readonly ConcurrentDictionary<string, Lazy<NpgsqlDataSource>> _sharedDataSources =
        new(StringComparer.Ordinal);

    /// <summary>
    ///     The data source every URL / connection-string PostgreSQL storage on <paramref name="connectionString" />
    ///     shares for the life of the process — built on first use with Optuna's enum types mapped
    ///     (<see cref="MapOptunaEnums" />), never disposed, like the per-connection-string pools of classic
    ///     ADO.NET and of MySqlConnector. Idle physical connections are still closed by Npgsql's idle pruning.
    /// </summary>
    /// <remarks>
    ///     Why shared instead of one per storage: Npgsql's EF Core 8 provider (the net8.0 build) gives every
    ///     distinct <see cref="NpgsqlDataSource" /> <i>instance</i> its own EF internal service provider
    ///     (<c>ShouldUseSameServiceProvider</c> compares it by reference), EF caches those providers for the
    ///     life of the process, and once more than twenty exist EF Core throws
    ///     <c>ManyServiceProvidersCreatedWarning</c> as an <see cref="InvalidOperationException" /> from every
    ///     new context — PostgreSQL and MySQL alike. Per-storage data sources therefore capped a .NET 8 process
    ///     at about twenty PostgreSQL storages over its whole lifetime (disposing them did not help). Sharing
    ///     bounds providers by the number of distinct databases. EF Core 9's provider (net10.0) no longer keys
    ///     on the instance, but the sharing applies on both targets so storage lifetime does not depend on the
    ///     target framework.
    /// </remarks>
    /// <param name="connectionString">The final connection string, after <see cref="EFCoreRdbOptions.ConfigureConnectionString" />.</param>
    /// <returns>The shared data source; callers must not dispose it.</returns>
    /// <exception cref="System.ArgumentException">The connection string is invalid (the failure is cached for this exact string).</exception>
    private static NpgsqlDataSource SharedPostgresDataSource(string connectionString)
        => _sharedDataSources.GetOrAdd(
            connectionString,
            cs => new Lazy<NpgsqlDataSource>(() => BuildDataSource(cs))).Value;

    /// <summary>
    ///     Builds a PostgreSQL data source with Optuna's enum types mapped, for one host or several, including a connection
    ///     string that asks for a kind of server (<c>Target Session Attributes=read-write</c> finds the primary of a cluster).
    /// </summary>
    /// <param name="connectionString">The final connection string. Several hosts are separated by commas and tried in order.</param>
    /// <returns>The data source, not opened yet; the caller owns it.</returns>
    /// <remarks>
    ///     Npgsql takes the wanted kind of server from the data source and refuses it in the connection string, and it knows it for
    ///     several hosts only. libpq, and so Python Optuna, checks a single host as well: a worker pointed at a standby with
    ///     <c>read-write</c> is refused when it connects, not at its first write. Naming the single host twice gives the same
    ///     check here; the second entry never opens a connection of its own unless the first is unsuitable.
    /// </remarks>
    /// <exception cref="System.ArgumentException">The connection string is invalid, or names an unknown kind of server.</exception>
    internal static NpgsqlDataSource BuildDataSource(string connectionString)
    {
        var csb = new NpgsqlConnectionStringBuilder(connectionString);
        string? wanted = csb.TargetSessionAttributes;
        if (wanted is null or "any")
        {
            var plain = new NpgsqlDataSourceBuilder(connectionString);
            MapOptunaEnums(plain);
            return plain.Build();
        }

        csb.TargetSessionAttributes = null;
        if (csb.Host is { } host && !host.Contains(','))
        {
            // An IPv6 address needs brackets before a port; a Unix socket folder may hold a colon of its own.
            string named = (host.Contains(':') && !System.IO.Path.IsPathRooted(host) ? "[" + host + "]" : host)
                           + ":" + csb.Port.ToString(System.Globalization.CultureInfo.InvariantCulture);
            csb.Host = named + "," + named;
        }
        var builder = new NpgsqlDataSourceBuilder(csb.ConnectionString);
        MapOptunaEnums(builder);
        return builder.BuildMultiHost().WithTargetSession(wanted switch
        {
            "primary" => TargetSessionAttributes.Primary,
            "standby" => TargetSessionAttributes.Standby,
            "prefer-primary" => TargetSessionAttributes.PreferPrimary,
            "prefer-standby" => TargetSessionAttributes.PreferStandby,
            "read-write" => TargetSessionAttributes.ReadWrite,
            "read-only" => TargetSessionAttributes.ReadOnly,
            _ => throw new ArgumentException($"Unknown Target Session Attributes value \"{wanted}\".", nameof(connectionString)),
        });
    }

    /// <summary>
    ///     Map Optuna's four native PostgreSQL enum types (<c>studydirection</c>, <c>trialstate</c>,
    ///     <c>trialvaluetype</c>, <c>trialintermediatevaluetype</c>) onto an
    ///     <see cref="NpgsqlDataSourceBuilder" />, using the enum labels' verbatim names. Call this when
    ///     building a data source to pass to <see cref="RDBStorage(NpgsqlDataSource, EFCoreRdbOptions?, bool)" />.
    /// </summary>
    /// <param name="b">The provider builder on which Optuna database enum mappings are registered.</param>
    public static void MapOptunaEnums(NpgsqlDataSourceBuilder b)
    {
        ArgumentNullException.ThrowIfNull(b);
        b.MapEnum<DbStudyDirection>("studydirection", _verbatim);
        b.MapEnum<DbTrialState>("trialstate", _verbatim);
        b.MapEnum<DbTrialValueType>("trialvaluetype", _verbatim);
        b.MapEnum<DbTrialIntermediateValueType>("trialintermediatevaluetype", _verbatim);
    }

#if !NET8_0
    /// <summary>
    ///     Registers the Optuna schema enum types on the PostgreSQL EF Core provider (net10.0 / EF Core 9).
    ///     Uses the v9-only <c>NpgsqlDbContextOptionsBuilder.MapEnum</c>; on net8.0 (EF Core 8) this API does
    ///     not exist and the model's <c>HasPostgresEnum</c> (in <see cref="OptunaRdbContext.OnModelCreating" />)
    ///     performs the equivalent EF-provider registration instead — see the <c>#if NET8_0</c> there.
    /// </summary>
    /// <param name="b">The provider builder on which Optuna database enum mappings are registered.</param>
    private static void MapPostgresEnums(Npgsql.EntityFrameworkCore.PostgreSQL.Infrastructure.NpgsqlDbContextOptionsBuilder b)
    {
        b.MapEnum<DbStudyDirection>("studydirection", nameTranslator: _verbatim);
        b.MapEnum<DbTrialState>("trialstate", nameTranslator: _verbatim);
        b.MapEnum<DbTrialValueType>("trialvaluetype", nameTranslator: _verbatim);
        b.MapEnum<DbTrialIntermediateValueType>("trialintermediatevaluetype", nameTranslator: _verbatim);
    }
#endif

    /// <summary>Creates an operation-scoped EF Core context using the immutable storage configuration.</summary>
    /// <returns>A new context that the caller must dispose after the operation.</returns>
    private OptunaRdbContext NewContext() => new(_ctxOptions);

    /// <summary>
    ///     Run a mutating operation on a fresh short-lived context under EF Core's configured
    ///     <see cref="IExecutionStrategy" />. The body opens and commits its own transaction; wrapping
    ///     it in the strategy is what lets a caller enable <c>EnableRetryOnFailure()</c> without hitting
    ///     "the configured execution strategy does not support user-initiated transactions" — and the
    ///     change tracker is cleared before each attempt so a retry starts clean. With the default
    ///     (non-retrying) strategy this runs the body exactly once.
    /// </summary>
    /// <param name="body">The operation executed in the current context or scope; its exceptions propagate to the caller, except database errors (below).</param>
    /// <returns>The callback's result after the transaction commits successfully.</returns>
    /// <typeparam name="T">The managed result returned by the transaction callback.</typeparam>
    /// <exception cref="StorageInternalError">
    ///     A database error other than an integrity violation (a value longer than its column, a missing table, a lost
    ///     connection once any retries are spent), as Optuna's <c>_create_scoped_session</c> raises it, wrapping the
    ///     provider's error.
    /// </exception>
    /// <remarks>
    ///     <para>
    ///         Port of <c>_create_scoped_session</c>'s error handling (QA-74): an integrity error (SQLSTATE class 23 on
    ///         PostgreSQL, PyMySQL's IntegrityError numbers on MySQL) propagates unchanged, as Optuna re-raises
    ///         <c>IntegrityError</c> for its callers (a duplicated study name becomes <see cref="DuplicatedStudyError" />);
    ///         every other database error becomes <see cref="StorageInternalError" /> with Optuna's message. EF Core's
    ///         <c>DbUpdateException</c> used to escape, so a <c>catch (StorageInternalError)</c> missed it: measured on
    ///         MySQL 8.0 and PostgreSQL 16 with 600-character study names, parameter names and attribute keys (the columns
    ///         hold 512) and a 70,000-character attribute value on MySQL.
    ///     </para>
    ///     <para>
    ///         The translation sits outside the execution strategy, so <c>EnableRetryOnFailure()</c> still sees the
    ///         provider's transient errors and retries them; only an error that ends the operation is translated.
    ///     </para>
    /// </remarks>
    private T Mutate<T>(Func<OptunaRdbContext, T> body)
    {
        using var ctx = NewContext();
        try
        {
            return ctx.Database.CreateExecutionStrategy().Execute(() =>
            {
                ctx.ChangeTracker.Clear();
                return body(ctx);
            });
        }
        catch (Exception e) when (e is DbUpdateException or DbException && !IsIntegrityError(e))
        {
            throw new StorageInternalError(CommitErrorMessage, e);
        }
    }

    /// <summary>
    ///     The message of the <see cref="StorageInternalError" /> Optuna's <c>_create_scoped_session</c> raises for any
    ///     database error other than an integrity error, verbatim, trailing space included.
    /// </summary>
    private const string CommitErrorMessage =
        "An exception is raised during the commit. This typically happens due to invalid data in the commit, " +
        "e.g. exceeding max length. ";

    /// <summary>
    ///     Whether a database error is what SQLAlchemy reports as <c>IntegrityError</c>, which Optuna's scoped session
    ///     re-raises instead of wrapping: SQLSTATE class 23 on PostgreSQL (psycopg2's mapping), and on MySQL exactly the
    ///     seven numbers PyMySQL maps to <c>IntegrityError</c> (1048 null in a NOT NULL column, 1062 duplicate entry, 1215
    ///     to 1217 and 1451 / 1452 foreign keys); PyMySQL reports every other number, a check-constraint failure
    ///     included, as <c>OperationalError</c>, which Optuna wraps.
    /// </summary>
    /// <param name="e">The error, possibly wrapping the provider's exception.</param>
    /// <returns><c>true</c> for an integrity violation.</returns>
    private static bool IsIntegrityError(Exception e)
    {
        for (Exception? inner = e; inner is not null; inner = inner.InnerException)
        {
            if (inner is PostgresException pg)
                return pg.SqlState.StartsWith("23", StringComparison.Ordinal);
            if (inner is MySqlException my)
                return my.Number is 1048 or 1062 or 1215 or 1216 or 1217 or 1451 or 1452;
        }
        return false;
    }

    /// <summary>Runs a database mutation with the configured execution strategy and transaction ownership.</summary>
    /// <param name="body">The operation executed in the current context or scope; its exceptions propagate to the caller.</param>
    private void Mutate(Action<OptunaRdbContext> body) => Mutate<object?>(ctx =>
    {
        body(ctx);
        return null;
    });

    /// <summary>Opens and configures the storage resources, then initializes or verifies the Optuna schema.</summary>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    private void Initialize(EFCoreRdbOptions options)
    {
        using var ctx = NewContext();
        if (!options.SkipTableCreation)
            RdbSchema.EnsureCreated(ctx, _provider);

        // Npgsql resolves the native ENUM type OIDs (studydirection, …) from the catalog on first
        // connection and caches them per data source. When this storage just created the types (or they
        // were created after the data source connected), that cache is stale — reload it so the enum
        // columns map, instead of failing with "the data type name 'studydirection' isn't present".
#if NET8_0
        // Npgsql 8 (net8.0) exposes no NpgsqlDataSource.ReloadTypes() (added in Npgsql 9); reload the
        // catalog by opening a short-lived connection from the data source and reloading types on it,
        // which refreshes the data source's cached type mappings just the same.
        if (_dataSource is not null)
        {
            using var reloadConn = _dataSource.OpenConnection();
            reloadConn.ReloadTypes();
        }
#else
        _dataSource?.ReloadTypes();
#endif

        InitVersionInfo(ctx);
        InitAlembic(ctx);
        if (!options.SkipCompatibilityCheck)
            CheckTableSchemaCompatibility(ctx);
    }

    /// <summary>Creates the informational schema/library version record if it is absent.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    private void InitVersionInfo(OptunaRdbContext ctx)
    {
        if (ctx.VersionInfos.Any())
            return;
        ctx.VersionInfos.Add(new VersionInfoEntity
        {
            VersionInfoId = 1,
            SchemaVersion = RdbModels.SchemaVersion,
            LibraryVersion = RdbModels.LibraryVersion,
        });
        try
        {
            ctx.SaveChanges();
        }
        catch (DbUpdateException) when (ctx.VersionInfos.AsNoTracking().Any())
        {
            // Another writer inserted the singleton row first (the version_info_id=1 CHECK/PK).
            ctx.ChangeTracker.Clear();
        }
    }

    /// <summary>Initializes the Alembic migration marker for a newly created or legacy database.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    private void InitAlembic(OptunaRdbContext ctx)
    {
        if (ctx.AlembicVersions.Any())
            return;
        ctx.AlembicVersions.Add(new AlembicVersionEntity { VersionNum = RdbModels.HeadVersion });
        try
        {
            ctx.SaveChanges();
        }
        catch (DbUpdateException) when (ctx.AlembicVersions.AsNoTracking().Any())
        {
            ctx.ChangeTracker.Clear();
        }
    }

    /// <summary>Checks that the database migration revision is compatible with this storage implementation.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <exception cref="NumSharp.RuntimeError">The Alembic marker is absent or the schema revision is incompatible.</exception>
    private static void CheckTableSchemaCompatibility(OptunaRdbContext ctx)
    {
        string? libraryVersion = ctx.VersionInfos.AsNoTracking().Select(v => v.LibraryVersion).FirstOrDefault();
        string current = ctx.AlembicVersions.AsNoTracking().Select(a => a.VersionNum).FirstOrDefault()
            ?? throw new RuntimeError("The alembic_version table is empty.");
        if (current == RdbModels.HeadVersion)
            return;

        var message = new StringBuilder(
            $"The runtime optuna version {OptunaSharpVersion.OptunaCompatibilityTarget} is no longer " +
            "compatible with the table schema " +
            $"(set up by optuna {libraryVersion}). ");
        message.Append(RdbModels.KnownVersions.Contains(current)
            ? "Please execute `$ optuna storage upgrade --storage $STORAGE_URL` for upgrading the storage."
            : "Please try updating optuna to the latest version by `$ pip install -U optuna`.");
        throw new RuntimeError(message.ToString());
    }

    // ------------------------------------------------------------------ study manipulation

    /// <inheritdoc />
    /// <exception cref="DuplicatedStudyError">Another study already uses the requested name.</exception>
    public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
    {
        string? name = studyName;
        int studyId = Mutate(ctx =>
        {
            name ??= CreateUniqueStudyName(ctx);
            using var tx = ctx.Database.BeginTransaction();
            var study = new StudyEntity { StudyName = name };
            ctx.Studies.Add(study);
            try
            {
                ctx.SaveChanges();
                for (int objective = 0; objective < directions.Count; objective++)
                {
                    ctx.StudyDirections.Add(new StudyDirectionEntity
                    {
                        StudyId = study.StudyId,
                        Objective = objective,
                        Direction = RdbModels.DirectionToDb(directions[objective]),
                    });
                }
                ctx.SaveChanges();
                tx.Commit();
            }
            catch (DbUpdateException e) when (IsUniqueViolation(e))
            {
                tx.Rollback();
                throw new DuplicatedStudyError();
            }
            return study.StudyId;
        });

        _logger.Info($"A new study created in RDB with name: {name}");
        return studyId;
    }

    /// <summary>Generates a study name and checks the database until the name is unused.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <returns>A generated name that is not currently present in the studies table.</returns>
    private static string CreateUniqueStudyName(OptunaRdbContext ctx)
    {
        while (true)
        {
            string studyName = DefaultStudyNamePrefix + Guid.NewGuid();
            if (!ctx.Studies.Any(s => s.StudyName == studyName))
                return studyName;
        }
    }

    /// <inheritdoc />
    public override void DeleteStudy(int studyId) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        EnsureStudyExists(ctx, studyId);

        // Foreign keys are enforced by these servers, so children are deleted deepest-first (Optuna
        // cascades in the ORM layer). Executed as set-based deletes over the trial scope.
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_params WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_values WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_intermediate_values WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_user_attributes WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_system_attributes WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw(
            "DELETE FROM trial_heartbeats WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = {0})", studyId);
        ctx.Database.ExecuteSqlRaw("DELETE FROM trials WHERE study_id = {0}", studyId);
        ctx.Database.ExecuteSqlRaw("DELETE FROM study_directions WHERE study_id = {0}", studyId);
        ctx.Database.ExecuteSqlRaw("DELETE FROM study_user_attributes WHERE study_id = {0}", studyId);
        ctx.Database.ExecuteSqlRaw("DELETE FROM study_system_attributes WHERE study_id = {0}", studyId);
        ctx.Database.ExecuteSqlRaw("DELETE FROM studies WHERE study_id = {0}", studyId);
        tx.Commit();
    });

    /// <inheritdoc />
    public override void SetStudyUserAttr(int studyId, string key, object? value)
        => SetStudyAttr(isUser: true, studyId, key, value);

    /// <inheritdoc />
    public override void SetStudySystemAttr(int studyId, string key, object? value)
        => SetStudyAttr(isUser: false, studyId, key, value);

    /// <inheritdoc />
    /// <remarks>One transaction and one save for the whole batch (plan 13, item S8): all entries are stored or none are.</remarks>
    public override void SetStudyUserAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => SetStudyAttrs(isUser: true, studyId, attrs);

    /// <inheritdoc />
    /// <remarks>One transaction and one save for the whole batch (plan 13, item S8): all entries are stored or none are.</remarks>
    public override void SetStudySystemAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => SetStudyAttrs(isUser: false, studyId, attrs);

    /// <summary>
    ///     Upserts several JSON-serializable study attributes in one transaction after verifying once that the study
    ///     exists: the rows <see cref="SetStudyAttr" /> writes per entry, saved together.
    /// </summary>
    /// <param name="isUser">Whether to use user-attribute records instead of system-attribute records.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="attrs">The attributes, upserted in enumeration order.</param>
    /// <exception cref="ArgumentNullException"><paramref name="attrs" /> is null.</exception>
    /// <exception cref="KeyError">The study does not exist; nothing is written.</exception>
    /// <exception cref="Exception">A value is not JSON-serializable or the database refuses the batch; nothing is written.</exception>
    private void SetStudyAttrs(bool isUser, int studyId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        Mutate(ctx =>
        {
            // Disposed without Commit on any exception, which rolls the whole batch back.
            using var tx = ctx.Database.BeginTransaction();
            EnsureStudyExists(ctx, studyId);
            foreach (var (key, value) in attrs)
            {
                string json = PyJson.Dumps(value);
                if (isUser)
                {
                    var row = ctx.StudyUserAttributes.FirstOrDefault(a => a.StudyId == studyId && a.Key == key);
                    if (row is null)
                        ctx.StudyUserAttributes.Add(new StudyUserAttributeEntity { StudyId = studyId, Key = key, ValueJson = json });
                    else
                        row.ValueJson = json;
                }
                else
                {
                    var row = ctx.StudySystemAttributes.FirstOrDefault(a => a.StudyId == studyId && a.Key == key);
                    if (row is null)
                        ctx.StudySystemAttributes.Add(new StudySystemAttributeEntity { StudyId = studyId, Key = key, ValueJson = json });
                    else
                        row.ValueJson = json;
                }
            }
            ctx.SaveChanges();
            tx.Commit();
        });
    }

    /// <summary>Upserts a JSON-serializable attribute after verifying that its study exists.</summary>
    /// <param name="isUser">Whether to use user-attribute records instead of system-attribute records.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="key">The attribute name or exact storage key to access.</param>
    /// <param name="value">The value to serialize, persist, or convert to the requested representation.</param>
    private void SetStudyAttr(bool isUser, int studyId, string key, object? value) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        EnsureStudyExists(ctx, studyId);
        string json = PyJson.Dumps(value);

        if (isUser)
        {
            var row = ctx.StudyUserAttributes.FirstOrDefault(a => a.StudyId == studyId && a.Key == key);
            if (row is null)
                ctx.StudyUserAttributes.Add(new StudyUserAttributeEntity { StudyId = studyId, Key = key, ValueJson = json });
            else
                row.ValueJson = json;
        }
        else
        {
            var row = ctx.StudySystemAttributes.FirstOrDefault(a => a.StudyId == studyId && a.Key == key);
            if (row is null)
                ctx.StudySystemAttributes.Add(new StudySystemAttributeEntity { StudyId = studyId, Key = key, ValueJson = json });
            else
                row.ValueJson = json;
        }
        ctx.SaveChanges();
        tx.Commit();
    });

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">No study has the requested name.</exception>
    public override int GetStudyIdFromName(string studyName)
    {
        using var ctx = NewContext();
        var id = ctx.Studies.AsNoTracking()
            .Where(s => s.StudyName == studyName).Select(s => (int?)s.StudyId).FirstOrDefault();
        if (id is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return id.Value;
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The study identifier does not exist.</exception>
    public override string GetStudyNameFromId(int studyId)
    {
        using var ctx = NewContext();
        var name = ctx.Studies.AsNoTracking()
            .Where(s => s.StudyId == studyId).Select(s => s.StudyName).FirstOrDefault();
        if (name is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return name;
    }

    /// <inheritdoc />
    public override List<StudyDirection> GetStudyDirections(int studyId)
    {
        using var ctx = NewContext();
        EnsureStudyExists(ctx, studyId);
        return ctx.StudyDirections.AsNoTracking()
            .Where(d => d.StudyId == studyId).OrderBy(d => d.Objective)
            .Select(d => d.Direction).AsEnumerable()
            .Select(RdbModels.DirectionFromDb).ToList();
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId)
    {
        using var ctx = NewContext();
        EnsureStudyExists(ctx, studyId);
        var attrs = new OrderedDict<string, object?>();
        var rows = ctx.StudyUserAttributes.AsNoTracking().Where(a => a.StudyId == studyId);
        foreach (var row in AttributesInKeyOrder ? rows.OrderBy(a => a.Key) : rows.OrderBy(a => a.StudyUserAttributeId))
            attrs[row.Key!] = PyJson.Loads(row.ValueJson!);
        return attrs;
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId)
    {
        using var ctx = NewContext();
        EnsureStudyExists(ctx, studyId);
        var attrs = new OrderedDict<string, object?>();
        var rows = ctx.StudySystemAttributes.AsNoTracking().Where(a => a.StudyId == studyId);
        foreach (var row in AttributesInKeyOrder ? rows.OrderBy(a => a.Key) : rows.OrderBy(a => a.StudySystemAttributeId))
            attrs[row.Key!] = PyJson.Loads(row.ValueJson!);
        return attrs;
    }

    /// <summary>
    ///     Whether a study's or a trial's attributes are read in key order (MySQL) rather than insertion order.
    /// </summary>
    /// <remarks>
    ///     Optuna's attribute queries have no <c>ORDER BY</c> (<c>where_study_id</c>, a trial's <c>selectinload</c> or lazy
    ///     load), so each backend returns rows in the order its plan finds them. InnoDB answers <c>WHERE study_id = ?</c>
    ///     and <c>WHERE trial_id IN (...)</c> through the unique <c>(study_id, key)</c> / <c>(trial_id, key)</c> indexes,
    ///     so on MySQL 8.0 <c>study.user_attrs</c>, <c>study.trials</c> and <c>get_all_artifact_meta</c> list keys in the
    ///     column collation's order, which an <c>ORDER BY key</c> reproduces; the port listed them in insertion order
    ///     (QA-71, measured). On PostgreSQL 16 Optuna's own order is unstable (sorted on a first read, insertion order
    ///     after <c>load_study</c>), so the port keeps insertion order there. <c>get_all_studies</c> scans the tables
    ///     without a <c>WHERE</c> and keeps insertion order on every backend (<see cref="LoadAllStudyAttrs" />).
    /// </remarks>
    private bool AttributesInKeyOrder => _provider == RdbProvider.MySql;

    /// <inheritdoc />
    public override List<FrozenStudy> GetAllStudies()
    {
        using var ctx = NewContext();
        var studyRows = ctx.Studies.AsNoTracking().OrderBy(s => s.StudyId)
            .Select(s => new { s.StudyId, s.StudyName }).ToList();

        var directions = new Dictionary<int, List<StudyDirection>>();
        foreach (var d in ctx.StudyDirections.AsNoTracking().OrderBy(x => x.StudyId).ThenBy(x => x.Objective)
                     .Select(x => new { x.StudyId, x.Direction }).AsEnumerable())
        {
            if (!directions.TryGetValue(d.StudyId, out var list))
                directions[d.StudyId] = list = new List<StudyDirection>();
            list.Add(RdbModels.DirectionFromDb(d.Direction));
        }

        var userAttrs = LoadAllStudyAttrs(ctx, isUser: true);
        var systemAttrs = LoadAllStudyAttrs(ctx, isUser: false);

        var result = new List<FrozenStudy>(studyRows.Count);
        foreach (var s in studyRows)
        {
            result.Add(new FrozenStudy(
                studyName: s.StudyName,
                direction: null,
                directions: directions.TryGetValue(s.StudyId, out var dd) ? dd : new List<StudyDirection>(),
                userAttrs: userAttrs.TryGetValue(s.StudyId, out var u) ? u : new OrderedDict<string, object?>(),
                systemAttrs: systemAttrs.TryGetValue(s.StudyId, out var sy) ? sy : new OrderedDict<string, object?>(),
                studyId: s.StudyId));
        }
        return result;
    }

    /// <summary>Loads decoded study attributes in one pass, grouped by storage-wide study identifier.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="isUser">Whether to use user-attribute records instead of system-attribute records.</param>
    /// <returns>A dictionary mapping study identifiers to decoded attribute dictionaries.</returns>
    private static Dictionary<int, OrderedDict<string, object?>> LoadAllStudyAttrs(OptunaRdbContext ctx, bool isUser)
    {
        var byStudy = new Dictionary<int, OrderedDict<string, object?>>();
        IEnumerable<(int? StudyId, string? Key, string? Json)> rows = isUser
            ? ctx.StudyUserAttributes.AsNoTracking().OrderBy(a => a.StudyUserAttributeId)
                .Select(a => new ValueTuple<int?, string?, string?>(a.StudyId, a.Key, a.ValueJson)).AsEnumerable()
            : ctx.StudySystemAttributes.AsNoTracking().OrderBy(a => a.StudySystemAttributeId)
                .Select(a => new ValueTuple<int?, string?, string?>(a.StudyId, a.Key, a.ValueJson)).AsEnumerable();
        foreach (var (studyId, key, json) in rows)
        {
            int sid = studyId!.Value;
            if (!byStudy.TryGetValue(sid, out var dict))
                byStudy[sid] = dict = new OrderedDict<string, object?>();
            dict[key!] = PyJson.Loads(json!);
        }
        return byStudy;
    }

    // ------------------------------------------------------------------ trial creation

    /// <inheritdoc />
    public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
        => CreateNewTrialFull(studyId, templateTrial).TrialId;

    /// <summary>Creates a trial and returns its complete stored snapshot, optionally copied from a template.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="templateTrial">An optional trial snapshot whose attributes, parameters, values, and state initialize the new record.</param>
    /// <returns>The newly stored trial including its assigned identifier and study-local number.</returns>
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    /// <exception cref="Npgsql.PostgresException">PostgreSQL rejected the insert, or the lock conflict persisted through every retry.</exception>
    /// <exception cref="MySqlConnector.MySqlException">MySQL rejected the insert, or the lock conflict persisted through every retry.</exception>
    /// <remarks>
    ///     Port of Optuna's <c>_create_new_trial</c>: the creating transaction holds the study's row lock (see
    ///     <see cref="FindStudyForUpdate" />), so concurrent creators, from threads or processes, number their trials
    ///     one after another. A deadlock or lock timeout retries the whole creation up to five times, after a random
    ///     sleep of up to two seconds, as Optuna does. Optuna retries every <c>OperationalError</c> this way, which on
    ///     SQLAlchemy also covers invalid input such as an over-long string; here such errors fail at once and only lock
    ///     conflicts are retried.
    /// </remarks>
    public FrozenTrial CreateNewTrialFull(int studyId, FrozenTrial? templateTrial = null)
    {
        // Retry maximum five times. Deadlocks may occur in distributed environments (Optuna's comment).
        const int maxRetries = 5;
        for (int nRetries = 1; ; nRetries++)
        {
            try
            {
                return CreateNewTrialOnce(studyId, templateTrial);
            }
            catch (Exception e) when (nRetries < maxRetries && IsLockConflict(e))
            {
                // Optuna defers to the DB administrator to reduce DB server congestion, hence a non-exponential
                // backoff for retries caused by deadlock: a random sleep of up to two seconds.
                Thread.Sleep(TimeSpan.FromSeconds(Random.Shared.NextDouble() * 2.0));
            }
        }
    }

    /// <summary>One attempt of <see cref="CreateNewTrialFull" />, in a transaction of its own.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="templateTrial">An optional trial snapshot whose attributes, parameters, values, and state initialize the new record.</param>
    /// <returns>The newly stored trial including its assigned identifier and study-local number.</returns>
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    private FrozenTrial CreateNewTrialOnce(int studyId, FrozenTrial? templateTrial) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        // This lock is necessary because the trial creation is not an atomic operation and the calculation of
        // trial.number is prone to race conditions (Optuna's comment): the number counted below must include every
        // trial a concurrent creator inserted, and holding the study row makes that creator commit first.
        FindStudyForUpdate(ctx, studyId);

        var trial = new TrialEntity { StudyId = studyId, State = RdbModels.StateToDb(TrialState.Running) };
        if (templateTrial is null)
            trial.DatetimeStart = RdbModels.ToDbUtc(DateTime.Now);
        else
        {
            trial.DatetimeStart = templateTrial.DatetimeStart is { } s ? RdbModels.ToDbUtc(s) : null;
            trial.DatetimeComplete = templateTrial.DatetimeComplete is { } c ? RdbModels.ToDbUtc(c) : null;
        }
        ctx.Trials.Add(trial);
        ctx.SaveChanges();
        int trialId = trial.TrialId;

        if (templateTrial is not null)
        {
            var values = templateTrial.Values;
            if (values is { Count: > 1 })
            {
                for (int objective = 0; objective < values.Count; objective++)
                    AddTrialValue(ctx, trialId, objective, values[objective]);
            }
            else if (templateTrial.Value is not null)
            {
                AddTrialValue(ctx, trialId, 0, templateTrial.Value.Value);
            }

            foreach (var (paramName, paramValue) in templateTrial.Params)
            {
                var distribution = templateTrial.Distributions[paramName];
                double internalRepr = distribution.ToInternalRepr(paramValue);
                ctx.TrialParams.Add(new TrialParamEntity
                {
                    TrialId = trialId,
                    ParamName = paramName,
                    ParamValue = internalRepr,
                    DistributionJson = Distribution.ToJson(distribution),
                });
            }

            foreach (var (key, value) in templateTrial.UserAttrs)
                ctx.TrialUserAttributes.Add(new TrialUserAttributeEntity { TrialId = trialId, Key = key, ValueJson = PyJson.Dumps(value) });
            foreach (var (key, value) in templateTrial.SystemAttrs)
                ctx.TrialSystemAttributes.Add(new TrialSystemAttributeEntity { TrialId = trialId, Key = key, ValueJson = PyJson.Dumps(value) });
            foreach (var (step, intermediateValue) in templateTrial.IntermediateValues)
                AddTrialIntermediateValue(ctx, trialId, step, intermediateValue);

            trial.State = RdbModels.StateToDb(templateTrial.State);
            ctx.SaveChanges();
        }

        // number = count of the study's trials created before this one (Python `count_past_trials`).
        int number = ctx.Trials.Count(t => t.StudyId == studyId && t.TrialId < trialId);
        trial.Number = number;
        ctx.SaveChanges();

        DateTime? datetimeStart = RdbModels.FromDbUtc(trial.DatetimeStart);
        tx.Commit();

        if (templateTrial is not null)
        {
            var frozen = templateTrial.DeepCopy();
            frozen.SetNumber(number);
            frozen.SetDatetimeStart(datetimeStart);
            frozen.TrialId = trialId;
            return frozen;
        }

        return new FrozenTrial(
            number: number,
            state: TrialState.Running,
            value: null,
            datetimeStart: datetimeStart,
            datetimeComplete: null,
            @params: new OrderedDict<string, object?>(),
            distributions: new OrderedDict<string, BaseDistribution>(),
            userAttrs: new OrderedDict<string, object?>(),
            systemAttrs: new OrderedDict<string, object?>(),
            intermediateValues: new OrderedDict<long, double>(),
            trialId: trialId);
    });

    // ------------------------------------------------------------------ trial params

    /// <inheritdoc />
    public override void SetTrialParam(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution)
        => SetTrialParamWithCachedDistribution(trialId, paramName, paramValueInternal, distribution, null);

    /// <summary>Stores a parameter after checking trial mutability and distribution compatibility.</summary>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="paramName">The case-sensitive parameter name.</param>
    /// <param name="paramValueInternal">The numeric internal representation defined by the parameter distribution.</param>
    /// <param name="distribution">The distribution describing the parameter and its internal representation.</param>
    /// <param name="cachedDistribution">A previously validated distribution for this parameter, or null when storage must check compatibility.</param>
    public void SetTrialParamWithCachedDistribution(
        int trialId,
        string paramName,
        double paramValueInternal,
        BaseDistribution distribution,
        BaseDistribution? cachedDistribution) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        var trial = FindTrialForUpdate(ctx, trialId);
        CheckTrialIsUpdatableOrRaise(trial);

        BaseDistribution? previousDistribution = cachedDistribution;
        if (previousDistribution is null)
        {
            string? previousJson = (
                from tp in ctx.TrialParams
                join t in ctx.Trials on tp.TrialId equals t.TrialId
                where t.StudyId == trial.StudyId && tp.ParamName == paramName
                select tp.DistributionJson).FirstOrDefault();
            if (previousJson is not null)
                previousDistribution = Distribution.FromJson(previousJson);
        }

        if (previousDistribution is not null)
            Distribution.CheckDistributionCompatibility(previousDistribution, distribution);

        // Optuna inserts (not upserts) under ignore_integrity_error=True: a duplicate
        // (trial_id, param_name) is silently ignored, so the first write for a parameter wins.
        ctx.TrialParams.Add(new TrialParamEntity
        {
            TrialId = trialId,
            ParamName = paramName,
            ParamValue = paramValueInternal,
            DistributionJson = Distribution.ToJson(distribution),
        });
        try
        {
            ctx.SaveChanges();
            tx.Commit();
        }
        catch (DbUpdateException e) when (IsUniqueViolation(e))
        {
            tx.Rollback();
        }
    });

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The trial or requested parameter does not exist.</exception>
    public override double GetTrialParam(int trialId, string paramName)
    {
        using var ctx = NewContext();
        EnsureTrialExists(ctx, trialId);
        var value = ctx.TrialParams.AsNoTracking()
            .Where(p => p.TrialId == trialId && p.ParamName == paramName)
            .Select(p => p.ParamValue).FirstOrDefault();
        if (value is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return value.Value;
    }

    // ------------------------------------------------------------------ trial state / values

    /// <inheritdoc />
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        try
        {
            var trial = FindTrialForUpdate(ctx, trialId);
            CheckTrialIsUpdatableOrRaise(trial);

            if (values is not null)
            {
                for (int objective = 0; objective < values.Count; objective++)
                    SetTrialValueUpsert(ctx, trialId, objective, values[objective]);
            }

            if (state == TrialState.Running && RdbModels.StateFromDb(trial.State) != TrialState.Waiting)
            {
                tx.Rollback();
                return false;
            }

            trial.State = RdbModels.StateToDb(state);
            if (state == TrialState.Running)
                trial.DatetimeStart = RdbModels.ToDbUtc(DateTime.Now);
            if (state.IsFinished())
                trial.DatetimeComplete = RdbModels.ToDbUtc(DateTime.Now);

            ctx.SaveChanges();
            tx.Commit();
        }
        catch (DbUpdateException e) when (IsUniqueViolation(e))
        {
            tx.Rollback();
            return false;
        }
        return true;
    });

    /// <summary>Adds a tagged objective-value entity to the current context without saving it.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="objective">The zero-based objective index.</param>
    /// <param name="value">The value to serialize, persist, or convert to the requested representation.</param>
    private static void AddTrialValue(OptunaRdbContext ctx, int trialId, int objective, double value)
    {
        var (stored, type) = RdbModels.ValueToStoredRepr(value);
        ctx.TrialValues.Add(new TrialValueEntity
        {
            TrialId = trialId,
            Objective = objective,
            Value = stored,
            ValueType = type,
        });
    }

    /// <summary>Inserts or updates a tagged objective-value entity in the current context.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="objective">The zero-based objective index.</param>
    /// <param name="value">The value to serialize, persist, or convert to the requested representation.</param>
    private static void SetTrialValueUpsert(OptunaRdbContext ctx, int trialId, int objective, double value)
    {
        var (stored, type) = RdbModels.ValueToStoredRepr(value);
        var row = ctx.TrialValues.FirstOrDefault(v => v.TrialId == trialId && v.Objective == objective);
        if (row is null)
            ctx.TrialValues.Add(new TrialValueEntity { TrialId = trialId, Objective = objective, Value = stored, ValueType = type });
        else
        {
            row.Value = stored;
            row.ValueType = type;
        }
    }

    /// <inheritdoc />
    /// <exception cref="System.OverflowException">
    ///     The step does not fit the 32-bit <c>trial_intermediate_values.step</c> column of Optuna's schema, which
    ///     PostgreSQL and MySQL also refuse for Python (a <c>DataError</c>); nothing is written.
    /// </exception>
    public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue) => Mutate(ctx =>
    {
        int storedStep = StepColumnValue(step);
        using var tx = ctx.Database.BeginTransaction();
        var trial = FindTrialForUpdate(ctx, trialId);
        CheckTrialIsUpdatableOrRaise(trial);

        var (stored, type) = RdbModels.IntermediateValueToStoredRepr(intermediateValue);
        var row = ctx.TrialIntermediateValues.FirstOrDefault(v => v.TrialId == trialId && v.Step == storedStep);
        if (row is null)
            ctx.TrialIntermediateValues.Add(new TrialIntermediateValueEntity
            {
                TrialId = trialId, Step = storedStep, IntermediateValue = stored, IntermediateValueType = type,
            });
        else
        {
            row.IntermediateValue = stored;
            row.IntermediateValueType = type;
        }
        ctx.SaveChanges();
        tx.Commit();
    });

    /// <summary>Adds a tagged intermediate-report entity to the current context without saving it.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="step">The nonnegative intermediate-report step.</param>
    /// <param name="intermediateValue">The reported value, including nonfinite values represented by separate database tags.</param>
    /// <exception cref="System.OverflowException">The step does not fit the 32-bit <c>step</c> column.</exception>
    private static void AddTrialIntermediateValue(OptunaRdbContext ctx, int trialId, long step, double intermediateValue)
    {
        var (stored, type) = RdbModels.IntermediateValueToStoredRepr(intermediateValue);
        ctx.TrialIntermediateValues.Add(new TrialIntermediateValueEntity
        {
            TrialId = trialId, Step = StepColumnValue(step), IntermediateValue = stored, IntermediateValueType = type,
        });
    }

    /// <summary>
    ///     A reporting step as the 32-bit <c>trial_intermediate_values.step</c> column holds it. Optuna's schema
    ///     declares the column <c>INTEGER</c>, which is 32-bit on PostgreSQL and MySQL, so Python's writes of a larger
    ///     step fail there too; checking here turns that into one clear error before anything is written, instead of a
    ///     provider error mid-transaction or, worse, a silently truncated step.
    /// </summary>
    /// <param name="step">The reporting step, 64-bit like every trial step.</param>
    /// <returns>The step as the column stores it.</returns>
    /// <exception cref="System.OverflowException">The step lies outside the column's 32-bit range.</exception>
    private static int StepColumnValue(long step)
        => step is >= int.MinValue and <= int.MaxValue
            ? (int)step
            : throw new OverflowException(
                $"The step {step.ToString(System.Globalization.CultureInfo.InvariantCulture)} does not fit the 32-bit " +
                "`trial_intermediate_values.step` column of this storage " +
                "(Optuna's RDB schema); journal and SQLite storages accept 64-bit steps.");

    /// <inheritdoc />
    public override void SetTrialUserAttr(int trialId, string key, object? value)
        => SetTrialAttr(isUser: true, trialId, key, value);

    /// <inheritdoc />
    public override void SetTrialSystemAttr(int trialId, string key, object? value)
        => SetTrialAttr(isUser: false, trialId, key, value);

    /// <inheritdoc />
    /// <remarks>One transaction and one save for the whole batch (plan 13, item S8): all entries are stored or none are.</remarks>
    public override void SetTrialUserAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => SetTrialAttrs(isUser: true, trialId, attrs);

    /// <inheritdoc />
    /// <remarks>One transaction and one save for the whole batch (plan 13, item S8): all entries are stored or none are.</remarks>
    public override void SetTrialSystemAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => SetTrialAttrs(isUser: false, trialId, attrs);

    /// <summary>
    ///     Upserts several JSON-serializable trial attributes in one transaction after checking once that the trial is
    ///     still mutable: the rows <see cref="SetTrialAttr" /> writes per entry, saved together.
    /// </summary>
    /// <param name="isUser">Whether to use user-attribute records instead of system-attribute records.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="attrs">The attributes, upserted in enumeration order.</param>
    /// <exception cref="ArgumentNullException"><paramref name="attrs" /> is null.</exception>
    /// <exception cref="KeyError">The trial does not exist; nothing is written.</exception>
    /// <exception cref="UpdateFinishedTrialError">The trial has finished; nothing is written.</exception>
    /// <exception cref="Exception">A value is not JSON-serializable or the database refuses the batch; nothing is written.</exception>
    private void SetTrialAttrs(bool isUser, int trialId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        Mutate(ctx =>
        {
            // Disposed without Commit on any exception, which rolls the whole batch back.
            using var tx = ctx.Database.BeginTransaction();
            var trial = FindTrialForUpdate(ctx, trialId);
            CheckTrialIsUpdatableOrRaise(trial);
            foreach (var (key, value) in attrs)
            {
                string json = PyJson.Dumps(value);
                if (isUser)
                {
                    var row = ctx.TrialUserAttributes.FirstOrDefault(a => a.TrialId == trialId && a.Key == key);
                    if (row is null)
                        ctx.TrialUserAttributes.Add(new TrialUserAttributeEntity { TrialId = trialId, Key = key, ValueJson = json });
                    else
                        row.ValueJson = json;
                }
                else
                {
                    var row = ctx.TrialSystemAttributes.FirstOrDefault(a => a.TrialId == trialId && a.Key == key);
                    if (row is null)
                        ctx.TrialSystemAttributes.Add(new TrialSystemAttributeEntity { TrialId = trialId, Key = key, ValueJson = json });
                    else
                        row.ValueJson = json;
                }
            }
            ctx.SaveChanges();
            tx.Commit();
        });
    }

    /// <summary>Upserts a JSON-serializable attribute after verifying that its trial is still mutable.</summary>
    /// <param name="isUser">Whether to use user-attribute records instead of system-attribute records.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <param name="key">The attribute name or exact storage key to access.</param>
    /// <param name="value">The value to serialize, persist, or convert to the requested representation.</param>
    private void SetTrialAttr(bool isUser, int trialId, string key, object? value) => Mutate(ctx =>
    {
        using var tx = ctx.Database.BeginTransaction();
        var trial = FindTrialForUpdate(ctx, trialId);
        CheckTrialIsUpdatableOrRaise(trial);
        string json = PyJson.Dumps(value);

        if (isUser)
        {
            var row = ctx.TrialUserAttributes.FirstOrDefault(a => a.TrialId == trialId && a.Key == key);
            if (row is null)
                ctx.TrialUserAttributes.Add(new TrialUserAttributeEntity { TrialId = trialId, Key = key, ValueJson = json });
            else
                row.ValueJson = json;
        }
        else
        {
            var row = ctx.TrialSystemAttributes.FirstOrDefault(a => a.TrialId == trialId && a.Key == key);
            if (row is null)
                ctx.TrialSystemAttributes.Add(new TrialSystemAttributeEntity { TrialId = trialId, Key = key, ValueJson = json });
            else
                row.ValueJson = json;
        }
        ctx.SaveChanges();
        tx.Commit();
    });

    // ------------------------------------------------------------------ trial access

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The requested trial number does not exist in the study.</exception>
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber)
    {
        using var ctx = NewContext();
        var trialId = ctx.Trials.AsNoTracking()
            .Where(t => t.Number == trialNumber && t.StudyId == studyId)
            .Select(t => (int?)t.TrialId).FirstOrDefault();
        if (trialId is null)
            throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                $"No trial with trial number {trialNumber} exists in study with study_id {studyId}."));
        return trialId.Value;
    }

    /// <inheritdoc />
    public override FrozenTrial GetTrial(int trialId)
    {
        using var ctx = NewContext();
        EnsureTrialExists(ctx, trialId);
        var trials = GetTrialsInternal(ctx, studyId: null, singleTrialId: trialId, states: null,
            includedTrialIds: null, trialIdGreaterThan: -1, AttributesInKeyOrder);
        return trials[0];
    }

    /// <inheritdoc />
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
    {
        using var ctx = NewContext();
        EnsureStudyExists(ctx, studyId);
        return GetTrialsInternal(ctx, studyId, singleTrialId: null, states, includedTrialIds: null, trialIdGreaterThan: -1,
            AttributesInKeyOrder);
    }

    /// <summary>Loads explicitly included trials and trials newer than an incremental trial-id cursor.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="states">The allowed trial states, or null to include every state.</param>
    /// <param name="includedTrialIds">Trial identifiers to include even when they are at or below the incremental cursor.</param>
    /// <param name="trialIdGreaterThan">The exclusive lower trial-id bound for incremental reads.</param>
    /// <returns>Matching trial snapshots, ordered by trial number.</returns>
    public List<FrozenTrial> GetTrialsPartial(
        int studyId,
        IReadOnlyCollection<TrialState>? states,
        IReadOnlyCollection<int> includedTrialIds,
        int trialIdGreaterThan)
    {
        using var ctx = NewContext();
        EnsureStudyExists(ctx, studyId);
        return GetTrialsInternal(ctx, studyId, singleTrialId: null, states, includedTrialIds, trialIdGreaterThan,
            AttributesInKeyOrder);
    }

    /// <summary>Materializes matching trial records and their parameters, values, and attributes.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="singleTrialId">An optional identifier restricting the query to one trial.</param>
    /// <param name="states">The allowed trial states, or null to include every state.</param>
    /// <param name="includedTrialIds">Trial identifiers to include even when they are at or below the incremental cursor.</param>
    /// <param name="trialIdGreaterThan">The exclusive lower trial-id bound for incremental reads.</param>
    /// <param name="attributesInKeyOrder">
    ///     Whether each trial's attributes come back in key order, as Optuna's index scans return them on MySQL
    ///     (<see cref="AttributesInKeyOrder" />), instead of insertion order.
    /// </param>
    /// <returns>Matching trial snapshots with their child records materialized.</returns>
    private static List<FrozenTrial> GetTrialsInternal(
        OptunaRdbContext ctx,
        int? studyId,
        int? singleTrialId,
        IReadOnlyCollection<TrialState>? states,
        IReadOnlyCollection<int>? includedTrialIds,
        int trialIdGreaterThan,
        bool attributesInKeyOrder)
    {
        // Python `_get_trials`: keep only tracked ids at or below the watermark; the rest are already
        // covered by the `trial_id > trial_id_greater_than` clause.
        var included = includedTrialIds is null
            ? new List<int>()
            : includedTrialIds.Where(id => id <= trialIdGreaterThan).ToList();

        IQueryable<TrialEntity> q = ctx.Trials.AsNoTracking();
        if (singleTrialId is not null)
        {
            q = q.Where(t => t.TrialId == singleTrialId.Value);
        }
        else
        {
            int sid = studyId!.Value;
            q = q.Where(t => t.StudyId == sid);

            if (states is not null)
            {
                if (states.Count == 0)
                    return new List<FrozenTrial>();
                var dbStates = states.Select(RdbModels.StateToDb).ToList();
                q = q.Where(t => dbStates.Contains(t.State));
            }

            if (included.Count > 0 && trialIdGreaterThan > -1)
                q = q.Where(t => t.TrialId > trialIdGreaterThan || included.Contains(t.TrialId));
            else if (trialIdGreaterThan > -1)
                q = q.Where(t => t.TrialId > trialIdGreaterThan);
        }

        var trialRows = q.OrderBy(t => t.TrialId)
            .Select(t => new TrialRow(t.TrialId, t.Number, t.State, t.DatetimeStart, t.DatetimeComplete))
            .ToList();

        if (trialRows.Count == 0)
            return new List<FrozenTrial>();

        var trialIds = trialRows.Select(t => t.TrialId).ToList();
        var idSet = trialIds.ToHashSet();

        var paramsByTrial = ctx.TrialParams.AsNoTracking()
            .Where(p => idSet.Contains(p.TrialId!.Value)).OrderBy(p => p.ParamId)
            .Select(p => new { p.TrialId, p.ParamName, p.ParamValue, p.DistributionJson })
            .AsEnumerable().GroupBy(p => p.TrialId!.Value)
            .ToDictionary(g => g.Key, g => g.ToList());

        var valuesByTrial = ctx.TrialValues.AsNoTracking()
            .Where(v => idSet.Contains(v.TrialId))
            .Select(v => new { v.TrialId, v.Objective, v.Value, v.ValueType })
            .AsEnumerable().GroupBy(v => v.TrialId).ToDictionary(g => g.Key, g => g.ToList());

        var intermediateByTrial = ctx.TrialIntermediateValues.AsNoTracking()
            .Where(v => idSet.Contains(v.TrialId))
            .Select(v => new { v.TrialId, v.Step, v.IntermediateValue, v.IntermediateValueType })
            .AsEnumerable().GroupBy(v => v.TrialId).ToDictionary(g => g.Key, g => g.ToList());

        // GroupBy keeps each group's rows in query order, so (trial_id, key) - the unique index InnoDB reads them
        // through for Optuna - gives every trial its attributes in key order (QA-71); otherwise insertion order.
        var userAttrQuery = ctx.TrialUserAttributes.AsNoTracking().Where(a => idSet.Contains(a.TrialId!.Value));
        var userByTrial = (attributesInKeyOrder
                ? userAttrQuery.OrderBy(a => a.TrialId).ThenBy(a => a.Key)
                : userAttrQuery.OrderBy(a => a.TrialUserAttributeId))
            .Select(a => new { a.TrialId, a.Key, a.ValueJson })
            .AsEnumerable().GroupBy(a => a.TrialId!.Value).ToDictionary(g => g.Key, g => g.ToList());

        var systemAttrQuery = ctx.TrialSystemAttributes.AsNoTracking().Where(a => idSet.Contains(a.TrialId!.Value));
        var systemByTrial = (attributesInKeyOrder
                ? systemAttrQuery.OrderBy(a => a.TrialId).ThenBy(a => a.Key)
                : systemAttrQuery.OrderBy(a => a.TrialSystemAttributeId))
            .Select(a => new { a.TrialId, a.Key, a.ValueJson })
            .AsEnumerable().GroupBy(a => a.TrialId!.Value).ToDictionary(g => g.Key, g => g.ToList());

        // One parse per distinct distribution text for this load (plan 13, item S9 as measured on SQLite: parsing every
        // parameter row was 40 % of a 10,000-trial cold load). The journal storage's cache (plan 10, item 2.7) shares
        // the parsed object, which equals a fresh parse; it is local to this call, so no thread ever shares it.
        var distributionCache = new JournalDistributionCache();
        var result = new List<FrozenTrial>(trialRows.Count);
        foreach (var row in trialRows)
        {
            List<double>? values = null;
            if (valuesByTrial.TryGetValue(row.TrialId, out var valueRows) && valueRows.Count > 0)
            {
                values = new List<double>(new double[valueRows.Count]);
                foreach (var v in valueRows)
                    values[v.Objective] = RdbModels.StoredReprToValue(v.Value, v.ValueType);
            }

            var @params = new OrderedDict<string, object?>();
            var distributions = new OrderedDict<string, BaseDistribution>();
            if (paramsByTrial.TryGetValue(row.TrialId, out var paramRows))
            {
                foreach (var p in paramRows)
                {
                    var distribution = distributionCache.FromJson(p.DistributionJson!);
                    @params[p.ParamName!] = distribution.ToExternalRepr(p.ParamValue!.Value);
                    distributions[p.ParamName!] = distribution;
                }
            }

            var userAttrs = new OrderedDict<string, object?>();
            if (userByTrial.TryGetValue(row.TrialId, out var userRows))
                foreach (var a in userRows)
                    userAttrs[a.Key!] = PyJson.Loads(a.ValueJson!);

            var systemAttrs = new OrderedDict<string, object?>();
            if (systemByTrial.TryGetValue(row.TrialId, out var systemRows))
                foreach (var a in systemRows)
                    systemAttrs[a.Key!] = PyJson.Loads(a.ValueJson!);

            var intermediateValues = new OrderedDict<long, double>();
            if (intermediateByTrial.TryGetValue(row.TrialId, out var intermediateRows))
                foreach (var v in intermediateRows)
                    intermediateValues[v.Step] = RdbModels.StoredReprToIntermediateValue(v.IntermediateValue, v.IntermediateValueType);

            result.Add(new FrozenTrial(
                number: row.Number ?? -1,
                state: RdbModels.StateFromDb(row.State),
                value: null,
                values: values,
                datetimeStart: RdbModels.FromDbUtc(row.DatetimeStart),
                datetimeComplete: RdbModels.FromDbUtc(row.DatetimeComplete),
                @params: @params,
                distributions: distributions,
                userAttrs: userAttrs,
                systemAttrs: systemAttrs,
                intermediateValues: intermediateValues,
                trialId: row.TrialId));
        }
        return result;
    }

    private readonly record struct TrialRow(
        int TrialId, int? Number, DbTrialState State, DateTime? DatetimeStart, DateTime? DatetimeComplete);

    // ------------------------------------------------------------------ best trial

    /// <inheritdoc />
    /// <exception cref="NumSharp.RuntimeError">The study has more than one objective.</exception>
    public override FrozenTrial GetBestTrial(int studyId)
    {
        var directions = GetStudyDirections(studyId);
        if (directions.Count > 1)
            throw new RuntimeError("Best trial can be obtained only for single-objective optimization.");
        int trialId = GetBestTrialId(studyId, directions[0]);
        return GetTrial(trialId);
    }

    /// <summary>Finds the completed trial with the best first-objective value for the requested direction.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="direction">The objective direction used for ordering or representation conversion.</param>
    /// <returns>The storage-wide identifier of the best completed trial.</returns>
    /// <exception cref="NumSharp.ValueError">No completed trial has an objective value to compare.</exception>
    /// <remarks>
    ///     The database does the work: one <c>ORDER BY … LIMIT 1</c> query returns a single id, as Python's
    ///     <c>TrialModel.find_min_value_trial_id</c> / <c>find_max_value_trial_id</c> and the SQLite package
    ///     do. This runs once per completed trial (the INFO completion log asks for the best trial) and on
    ///     every <c>Study.BestTrial</c> read, so loading every completed value to compare them in memory
    ///     would make a long study O(n²) in rows transferred.
    /// </remarks>
    public int GetBestTrialId(int studyId, StudyDirection direction)
    {
        using var ctx = NewContext();
        int? trialId = BestTrialIdQuery(ctx, studyId, direction).FirstOrDefault();
        if (trialId is null)
            throw new ValueError(RdbModels.NotFoundMsg);
        return trialId.Value;
    }

    /// <summary>
    ///     Renders the SQL that <see cref="GetBestTrialId" /> sends, so tests can check that the ordering
    ///     and the row limit run in the database instead of in this process.
    /// </summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="direction">The objective direction that selects ascending or descending order.</param>
    /// <returns>The provider-specific SQL text, with parameters declared by EF Core's query renderer.</returns>
    internal string BestTrialIdQueryString(int studyId, StudyDirection direction)
    {
        using var ctx = NewContext();
        return BestTrialIdQuery(ctx, studyId, direction).ToQueryString();
    }

    /// <summary>
    ///     Builds the best-trial query: completed trials of the study joined to their objective-0 value,
    ///     ordered by the value-type rank and then the stored value, limited to one row.
    /// </summary>
    /// <param name="ctx">The context that owns the query; it must stay open until the query executes.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="direction">Maximize sorts descending, anything else ascending.</param>
    /// <returns>A one-row query of the best trial id, or no row when no completed trial has a value.</returns>
    /// <remarks>
    ///     <para>
    ///         Infinities are stored as a <c>value_type</c> tag with a NULL <c>value</c>, so the tag is ranked
    ///         first (<c>CASE value_type WHEN 'INF_NEG' THEN -1 WHEN 'FINITE' THEN 0 WHEN 'INF_POS' THEN 1</c>,
    ///         Python's ordering) and the value second. NULL values only occur inside an infinity rank, where
    ///         every value is NULL, so the providers' different NULL orderings cannot change the result.
    ///     </para>
    ///     <para>
    ///         Python's query stops there and lets the database pick among equal values. The trailing
    ///         ascending <c>trial_id</c> key keeps the earliest of tied trials on every provider and plan,
    ///         the first-best rule of the in-memory scan this query replaces, now independent of the order
    ///         in which the database happens to return rows.
    ///     </para>
    /// </remarks>
    private static IQueryable<int?> BestTrialIdQuery(OptunaRdbContext ctx, int studyId, StudyDirection direction)
    {
        var complete = RdbModels.StateToDb(TrialState.Complete);
        var rows =
            from t in ctx.Trials.AsNoTracking()
            join v in ctx.TrialValues.AsNoTracking() on t.TrialId equals v.TrialId
            where t.StudyId == studyId && t.State == complete && v.Objective == 0
            select new
            {
                t.TrialId,
                Rank = v.ValueType == DbTrialValueType.INF_NEG ? -1
                    : v.ValueType == DbTrialValueType.FINITE ? 0
                    : 1,
                v.Value,
            };
        var ordered = direction == StudyDirection.Maximize
            ? rows.OrderByDescending(r => r.Rank).ThenByDescending(r => r.Value)
            : rows.OrderBy(r => r.Rank).ThenBy(r => r.Value);
        return ordered.ThenBy(r => r.TrialId).Select(r => (int?)r.TrialId).Take(1);
    }

    // ------------------------------------------------------------------ heartbeat

    /// <summary>Inserts or refreshes the trial heartbeat using the database clock or storage timestamp convention.</summary>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    public void RecordHeartbeat(int trialId)
    {
        using var ctx = NewContext();
        string sql = _provider == RdbProvider.PostgreSql
            ? "INSERT INTO trial_heartbeats (trial_id, heartbeat) VALUES ({0}, CURRENT_TIMESTAMP) " +
              "ON CONFLICT (trial_id) DO UPDATE SET heartbeat = CURRENT_TIMESTAMP"
            : "INSERT INTO trial_heartbeats (trial_id, heartbeat) VALUES ({0}, CURRENT_TIMESTAMP) " +
              "ON DUPLICATE KEY UPDATE heartbeat = CURRENT_TIMESTAMP";
        ctx.Database.ExecuteSqlRaw(sql, trialId);
    }

    /// <summary>Finds running trials whose recorded heartbeat is older than the configured grace period.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <returns>Identifiers of running trials whose existing heartbeat has expired.</returns>
    public List<int> GetStaleTrialIds(int studyId)
    {
        int gracePeriod = _gracePeriod ?? 2 * _heartbeatInterval!.Value;
        using var ctx = NewContext();
        var running = RdbModels.StateToDb(TrialState.Running);

        // Everything on the DB clock (Optuna uses func.now()) — the elapsed-seconds expression differs
        // per dialect. Returns the trials whose most recent heartbeat is older than the grace period.
        string elapsed = _provider == RdbProvider.PostgreSql
            ? "EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - h.heartbeat))"
            : "TIMESTAMPDIFF(SECOND, h.heartbeat, CURRENT_TIMESTAMP)";
        string stateName = running.ToString();
        string sql =
            "SELECT t.trial_id FROM trials t JOIN trial_heartbeats h ON h.trial_id = t.trial_id " +
            $"WHERE t.study_id = {{0}} AND t.state = '{stateName}' AND {elapsed} > {{1}}";

        var ids = new List<int>();
        var conn = ctx.Database.GetDbConnection();
        bool opened = conn.State != System.Data.ConnectionState.Open;
        if (opened)
            conn.Open();
        try
        {
            using var cmd = conn.CreateCommand();
            cmd.CommandText = sql.Replace("{0}", "@p0").Replace("{1}", "@p1");
            AddParam(cmd, "@p0", studyId);
            AddParam(cmd, "@p1", gracePeriod);
            using var reader = cmd.ExecuteReader();
            while (reader.Read())
                ids.Add(Convert.ToInt32(reader.GetValue(0), RdbModels.Inv));
        }
        finally
        {
            if (opened)
                conn.Close();
        }
        return ids;
    }

    /// <summary>Adds a provider-created command parameter with its name and value.</summary>
    /// <param name="cmd">The command that receives the newly created parameter.</param>
    /// <param name="name">The identifier used by the provider or schema operation.</param>
    /// <param name="value">The value to serialize, persist, or convert to the requested representation.</param>
    private static void AddParam(DbCommand cmd, string name, object value)
    {
        var p = cmd.CreateParameter();
        p.ParameterName = name;
        p.Value = value;
        cmd.Parameters.Add(p);
    }

    /// <summary>Returns the configured heartbeat recording interval.</summary>
    /// <returns>The heartbeat interval in seconds, or null when heartbeat recording is disabled.</returns>
    public int? GetHeartbeatInterval() => _heartbeatInterval;

    /// <summary>Returns the callback invoked after a heartbeat-stale trial is failed.</summary>
    /// <returns>The configured stale-trial callback, or null if no callback was supplied.</returns>
    public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => _heartbeatStaleTrialCallback;

    // ------------------------------------------------------------------ helpers

    /// <summary>Verifies that the requested study record exists before accessing its children.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <exception cref="NumSharp.KeyError">The study identifier does not exist.</exception>
    private static void EnsureStudyExists(OptunaRdbContext ctx, int studyId)
    {
        if (!ctx.Studies.AsNoTracking().Any(s => s.StudyId == studyId))
            throw new KeyError(RdbModels.NotFoundMsg);
    }

    /// <summary>Verifies that the requested trial record exists before accessing its children.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <exception cref="NumSharp.KeyError">The trial identifier does not exist.</exception>
    private static void EnsureTrialExists(OptunaRdbContext ctx, int trialId)
    {
        if (!ctx.Trials.AsNoTracking().Any(t => t.TrialId == trialId))
            throw new KeyError(RdbModels.NotFoundMsg);
    }

    /// <summary>
    ///     Locks the study's row until the caller's transaction ends: Optuna's
    ///     <c>StudyModel.find_or_raise_by_id(study_id, session, for_update=True)</c> in <c>_create_new_trial</c>.
    /// </summary>
    /// <param name="ctx">The operation-scoped EF Core context, inside the transaction the lock belongs to.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <returns>The tracked study entity (callers use it only as the lock).</returns>
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    /// <remarks>
    ///     A trial's number is the count of the study's earlier trials, read inside the creating transaction. Without
    ///     this lock two creators each counted before the other had committed and took the same number: eight
    ///     workers sharing one storage left 73 distinct trials of 80 on PostgreSQL and 71 on MySQL, and eight
    ///     separate storages 64 and 33, while Optuna 5.0 stays perfect in both topologies. Waiting on the row makes
    ///     each creator count after the previous one committed. <c>AsEnumerable()</c> keeps EF Core from wrapping the
    ///     SQL in a subquery, which would drop the lock.
    /// </remarks>
    private static StudyEntity FindStudyForUpdate(OptunaRdbContext ctx, int studyId)
    {
        var study = ctx.Studies
            .FromSqlRaw("SELECT * FROM studies WHERE study_id = {0} FOR UPDATE", studyId)
            .AsEnumerable().FirstOrDefault();
        if (study is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return study;
    }

    /// <summary>
    ///     Whether a failure is a lock conflict another attempt can get past: a deadlock, a lock wait timeout, or a
    ///     serialization failure. These are the "timeout error, which relates to deadlock" for which Optuna retries a
    ///     trial's creation.
    /// </summary>
    /// <param name="e">The failure, possibly wrapped by EF Core.</param>
    /// <returns>True for PostgreSQL 40P01, 55P03 and 40001, and MySQL 1213 and 1205.</returns>
    private static bool IsLockConflict(Exception e)
    {
        for (Exception? inner = e; inner is not null; inner = inner.InnerException)
        {
            if (inner is PostgresException pg && (pg.SqlState == PostgresErrorCodes.DeadlockDetected
                    || pg.SqlState == PostgresErrorCodes.LockNotAvailable
                    || pg.SqlState == PostgresErrorCodes.SerializationFailure))
                return true;
            if (inner is MySqlException my && (my.ErrorCode == MySqlErrorCode.LockDeadlock
                    || my.ErrorCode == MySqlErrorCode.LockWaitTimeout))
                return true;
        }
        return false;
    }

    // SELECT * ... FOR UPDATE row lock (PostgreSQL/MySQL) — Optuna's TrialModel.find_or_raise_by_id(
    // for_update=True). AsEnumerable() keeps the SQL unwrapped so the FOR UPDATE actually locks.
    /// <summary>Loads the tracked trial record needed to validate and apply a mutation.</summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="trialId">The storage-wide trial identifier, distinct from its study-local number.</param>
    /// <returns>The tracked entity used for update validation.</returns>
    /// <exception cref="NumSharp.KeyError">The trial identifier does not exist.</exception>
    private static TrialEntity FindTrialForUpdate(OptunaRdbContext ctx, int trialId)
    {
        var trial = ctx.Trials
            .FromSqlRaw("SELECT * FROM trials WHERE trial_id = {0} FOR UPDATE", trialId)
            .AsEnumerable().FirstOrDefault();
        if (trial is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return trial;
    }

    /// <summary>Rejects mutations of a trial that has reached a finished state.</summary>
    /// <param name="trial">The trial snapshot or database record being read or validated.</param>
    /// <exception cref="UpdateFinishedTrialError">The trial is already complete, pruned, or failed.</exception>
    private static void CheckTrialIsUpdatableOrRaise(TrialEntity trial)
    {
        if (RdbModels.StateFromDb(trial.State).IsFinished())
            throw new UpdateFinishedTrialError(string.Create(CultureInfo.InvariantCulture,
                $"Trial#{trial.Number} has already finished and can not be updated."));
    }

    /// <summary>Recognizes provider-specific uniqueness failures so duplicate studies can be translated consistently.</summary>
    /// <param name="e">The provider exception to classify or translate.</param>
    /// <returns>Whether the exception denotes a uniqueness-constraint violation.</returns>
    private static bool IsUniqueViolation(DbUpdateException e)
    {
        for (Exception? inner = e; inner is not null; inner = inner.InnerException)
        {
            if (inner is PostgresException pg && pg.SqlState == PostgresErrorCodes.UniqueViolation)
                return true;
            if (inner is MySqlException my && my.ErrorCode == MySqlErrorCode.DuplicateKeyEntry)
                return true;
        }
        return false;
    }

    /// <summary>
    ///     Disposes an injected PostgreSQL data source passed with <c>ownsDataSource: true</c> (and its
    ///     pooled connections). Everything else is left open: an injected data source with
    ///     <c>ownsDataSource: false</c> stays the caller's, and the URL / connection-string constructors use a
    ///     data source shared per connection string for the life of the process (see
    ///     <see cref="SharedPostgresDataSource" />), so disposing one storage never breaks another on the same
    ///     database. MySQL keeps no per-storage resource (MySqlConnector pools by connection string).
    /// </summary>
    /// <remarks>
    ///     A DI container calls this when it disposes a scope synchronously. The owned data source closes its pooled
    ///     physical connections on the calling thread; in async code prefer <see cref="DisposeAsync" />.
    /// </remarks>
    public void Dispose()
    {
        if (_ownsDataSource)
            _dataSource?.Dispose();
    }

    /// <summary>
    ///     The asynchronous form of <see cref="Dispose" />: disposes an injected PostgreSQL data source passed with
    ///     <c>ownsDataSource: true</c> through Npgsql's asynchronous close, which shuts its pooled physical connections
    ///     without blocking a thread. Everything <see cref="Dispose" /> leaves open stays open here too: a data source
    ///     the caller owns, the per-connection-string shared data source, and MySQL's pools.
    /// </summary>
    /// <returns>A task that completes once the owned data source is closed, or at once when the storage owns none.</returns>
    /// <remarks>
    ///     Used by <c>await using</c> and by DI scopes that are disposed asynchronously (ASP.NET Core request scopes,
    ///     <c>AsyncServiceScope</c>). Safe to combine with <see cref="Dispose" />: an Npgsql data source ignores a second
    ///     disposal, so whichever method runs first closes it.
    /// </remarks>
    public ValueTask DisposeAsync()
        => _ownsDataSource && _dataSource is not null ? _dataSource.DisposeAsync() : default;
}
