using System;
using System.Collections.Generic;
using System.Data.Common;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Diagnostics;
using Microsoft.EntityFrameworkCore.Storage;
using MySqlConnector;
using Npgsql;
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
///
///     <para><b>Outages.</b> [Misaligned] A server that restarts, fails over or is out of reach for a while does not
///     end a worker: the operation that meets it waits up to <see cref="EFCoreRdbOptions.OutageTolerance" />
///     (5 minutes by default) and is then repeated, and one line in the log says so. A write whose answer was lost
///     is looked up first, so it is never done twice. Python Optuna raises at once and loses the running trial.
///     Opening a storage does not wait.</para>
/// </summary>
/// <example>
///     <code>
///     using var storage = new RDBStorage("postgresql://user:pass@localhost:5432/optuna");
///     var study = Optuna.CreateStudy(storage: storage);
///     study.Optimize(t => Math.Pow(t.SuggestFloat("x", -100, 100), 2), nTrials: 10);
///     </code>
/// </example>
public sealed partial class RDBStorage : BaseStorage, ICachedStorageBackend, IOutageAware, IDisposable, IAsyncDisposable
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._rdb.storage");

    private RdbProvider _provider;
    private RdbPrimaryEpoch? _primaryEpoch;
    private string? _coordinationKey;
    private string? _fencedMutexKey;

    /// <inheritdoc />
    internal override string? CoordinationKey => _fencedMutexKey ?? _coordinationKey;

    /// <summary>Identifies a PostgreSQL database without including credentials or pool settings.</summary>
    /// <param name="address">Effective settings after the caller's configuration.</param>
    /// <returns>The operation key for this database and search path.</returns>
    private static string DatabaseKey(NpgsqlConnectionStringBuilder address)
        => StudyOperationScope.Key("postgres", string.Create(CultureInfo.InvariantCulture,
            $"{address.Host?.ToUpperInvariant()}\0{address.Port}\0{address.Database ?? address.Username}\0{address.SearchPath}"));

    /// <summary>Identifies a MySQL or MariaDB database independent of pool settings and credentials.</summary>
    /// <param name="address">Effective settings after the caller's configuration.</param>
    /// <returns>The operation key for this database.</returns>
    private static string DatabaseKey(MySqlConnectionStringBuilder address)
        => StudyOperationScope.Key("mysql", string.Create(CultureInfo.InvariantCulture,
            $"{address.Server.ToUpperInvariant()}\0{address.Port}\0{address.Database}"));

    private volatile DbContextOptions<OptunaRdbContext> _ctxOptions = null!;
    private volatile NpgsqlDataSource? _dataSource; // PostgreSQL: for the reload of its type catalog
    // PostgreSQL with several hosts, when the data source is ours: replaces a data source whose type catalog is out of date,
    // see RenewEnumTypes. Null when there is nothing to replace or it is not ours to replace.
    private Action? _renewDataSource;
#if NET8_0
    private Action<NpgsqlDataSource>? _refreshWriter;
#endif
    private readonly object _renewLock = new();
    private DbDataSource? _ownedDataSource;      // the one that Dispose closes, on either server; null when none is ours

    private int? _heartbeatInterval;
    private int? _gracePeriod;
    private Action<Study, FrozenTrial>? _heartbeatStaleTrialCallback;

    private OutageWatch _watch = null!;
    private Func<Exception, StorageFailure> _classify = null!;
    // Whether a write has succeeded: from then on a server that calls itself read-only is one that is failing over.
    private volatile bool _hasWritten;

    /// <summary>
    ///     The watch that decides how long operations wait for the server; Core's worker loop and heartbeats ask it whether the
    ///     server is away.
    /// </summary>
    OutageWatch? IOutageAware.Outages => _watch;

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
    ///     <see cref="MapOptunaEnums(NpgsqlDataSourceBuilder)" />, or with the overload that names a schema
    ///     when the database holds more than one Optuna:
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
    /// <param name="options">
    ///     The storage and provider configuration applied before schema initialization. Its connection-string hook and its
    ///     password provider have no effect here: both belong to whoever builds the data source.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="dataSource" /> is null.</exception>
    /// <exception cref="ValueError">An invalid heartbeat option.</exception>
    /// <exception cref="NpgsqlException">The server does not answer, refuses the login, or the schema cannot be created.</exception>
    /// <exception cref="InvalidOperationException">
    ///     The data source has several hosts and had read the database's types before Optuna's existed, which happens once in
    ///     the life of a database, when this constructor creates the tables. They are created all the same: a new data source,
    ///     and so the program's next start, works. The constructors that take an address do not have this limit.
    /// </exception>
    public RDBStorage(NpgsqlDataSource dataSource, EFCoreRdbOptions? options = null, bool ownsDataSource = false)
    {
        ArgumentNullException.ThrowIfNull(dataSource);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);

        _provider = RdbProvider.PostgreSql;
        _changingPassword = true;
        Url = dataSource.ConnectionString;
        SetHeartbeat(options);
        _dataSource = dataSource;
        _ownedDataSource = ownsDataSource ? dataSource : null;
        var address = new NpgsqlConnectionStringBuilder(dataSource.ConnectionString);
        _coordinationKey = DatabaseKey(address);
        Open(options, ServerName("PostgreSQL", address.Host, address.Port, 5432), passwordMayChange: true, () =>
        {
#if NET8_0
            // EF Core 8's provider reads the types' names, schema included, from the data source.
            EnumSchemas schemas = default;
#else
            // EF Core 9's provider is told separately, and has to name the schema even when the data source maps bare names:
            // that is what tells two types of the same name apart.
            EnumSchemas schemas = RdbDataSources.FindEnumSchemas(dataSource);
#endif
            _ctxOptions = BuildPostgresOptions(dataSource, schemas, options);
        });
    }

    /// <summary>
    ///     Create a MySQL RDB storage over a <see cref="MySqlDataSource" /> you built — the fullest "feel like
    ///     MySqlConnector" form: your own logging, certificates, or a password that the data source refreshes on a timer
    ///     (<c>UsePeriodicPasswordProvider</c>). Reuse one data source for every storage on the same database.
    /// </summary>
    /// <param name="dataSource">
    ///     The data source that opens the connections. Its connection string has to contain
    ///     <c>AllowUserVariables=True;UseAffectedRows=False</c>, which the other constructors set by themselves.
    /// </param>
    /// <param name="options">
    ///     The storage and provider configuration applied before schema initialization. Its connection-string hook and its
    ///     password provider have no effect here: both belong to whoever builds the data source.
    /// </param>
    /// <param name="ownsDataSource">
    ///     When <c>true</c>, <see cref="Dispose" /> disposes the data source; when <c>false</c>
    ///     (default), the caller retains ownership.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="dataSource" /> is null.</exception>
    /// <exception cref="InvalidOperationException">The connection string lacks one of the two flags.</exception>
    /// <exception cref="ValueError">An invalid heartbeat option.</exception>
    /// <exception cref="MySqlException">The server does not answer, refuses the login, or the schema cannot be created.</exception>
    public RDBStorage(MySqlDataSource dataSource, EFCoreRdbOptions? options = null, bool ownsDataSource = false)
    {
        ArgumentNullException.ThrowIfNull(dataSource);
        options ??= new EFCoreRdbOptions();
        ValidateOptions(options);

        _provider = RdbProvider.MySql;
        _changingPassword = true;
        Url = dataSource.ConnectionString;
        SetHeartbeat(options);
        _ownedDataSource = ownsDataSource ? dataSource : null;
        var address = new MySqlConnectionStringBuilder(dataSource.ConnectionString);
        _coordinationKey = DatabaseKey(address);
        Open(options, ServerName("MySQL", address.Server, (int)address.Port, 3306), passwordMayChange: true,
            () => _ctxOptions = BuildMySqlOptions(dataSource, options));
    }

    // ------------------------------------------------------------------ bootstrap

    /// <summary>
    ///     Connects for the first time and prepares the schema. Opening does not wait for a server that is away, so that a wrong
    ///     address, port or password shows when the worker starts. When the error does not say which server it is about, the log does.
    /// </summary>
    /// <param name="options">The storage's configuration.</param>
    /// <param name="server">What the log calls the server.</param>
    /// <param name="passwordMayChange">Whether a refused login may be cured by asking for the password again.</param>
    /// <param name="connect">Builds the driver's objects and sets the context options; run again on a second attempt.</param>
    /// <exception cref="Exception">The failure of the first attempt, or of the second when there was one.</exception>
    private void Open(EFCoreRdbOptions options, string server, bool passwordMayChange, Action connect)
    {
        if (options.PrimaryEpochProvider is not null || options.DatabaseFenceToken is not null)
            _primaryEpoch = new RdbPrimaryEpoch(options.PrimaryEpochProvider, options.DatabaseFenceToken);
        // A sampler paused in a retired term can hold a host mutex indefinitely. Keep the
        // server lock and pool accounting shared, but let the successor reach that server.
        if (options.DatabaseFenceToken is long token)
            _fencedMutexKey = StudyOperationScope.Key("fenced", FormattableString.Invariant($"{_coordinationKey}/{token}"));
        _watch = new OutageWatch(server, options.OutageTolerance);
        _classify = e => RdbFailures.Classify(e, _hasWritten, passwordMayChange);
        long started = Stopwatch.GetTimestamp();
        try
        {
            try
            {
                connect();
                Initialize(options);
            }
            catch (Exception e) when (_watch.Tolerance > TimeSpan.Zero && _classify(e) == StorageFailure.Outage
                                      && Stopwatch.GetElapsedTime(started) < TimeSpan.FromSeconds(1))
            {
                // Once more, and without a pause. An earlier storage on the same address leaves its connections in the pool, and
                // those died with the server's last restart; the drivers have dropped them by now, so this attempt connects anew.
                // A server that is really away refuses again at once, and one that took a second to fail is not asked twice.
                connect();
                Initialize(options);
            }
        }
        catch (Exception e)
        {
            // The drivers say what is wrong and mostly not where: "Unable to connect to any of the specified MySQL hosts.", "password
            // authentication failed for user". With two databases nobody could tell from that which one it is.
            string address = server[(server.IndexOf(" at ", StringComparison.Ordinal) + 4)..];
            if (!e.Message.Contains(address, StringComparison.Ordinal))
                _logger.Error($"{server} could not be opened: {OutageWatch.Reason(e)}");
            throw;
        }
    }

    /// <summary>What the log calls a server: its product and address, which is what tells two storages apart.</summary>
    /// <param name="product">The product's name.</param>
    /// <param name="host">The host, or several separated by commas, or the folder of a Unix socket.</param>
    /// <param name="port">The port; shown when it is not the usual one.</param>
    /// <param name="usualPort">The product's usual port.</param>
    /// <returns>For example <c>PostgreSQL at db.example.com:6432</c>; never a user name or password.</returns>
    private static string ServerName(string product, string? host, int port, int usualPort)
        => string.Create(CultureInfo.InvariantCulture,
            $"{product} at {host}{(port == usualPort || host is null || host.AsSpan().IndexOfAny(',', ':', '/') >= 0 ? "" : ":" + port.ToString(CultureInfo.InvariantCulture))}");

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
        _changingPassword = options.PasswordProvider is not null;
        Url = url;
        SetHeartbeat(options);
        bool passwordMayChange = options.PasswordProvider is not null;

        if (provider == RdbProvider.PostgreSql)
        {
            var csb = new NpgsqlConnectionStringBuilder(connString);
            options.ConfigureConnectionString?.Invoke(csb);
            _coordinationKey = DatabaseKey(csb);
            string final = csb.ConnectionString;
            Open(options, ServerName("PostgreSQL", csb.Host, csb.Port, 5432), passwordMayChange, () =>
            {
                // One data source per connection string, shared — NOT one per storage: Npgsql's EF Core 8
                // provider gives every data-source instance its own EF service provider (see
                // RdbDataSources). Shared, so never ours to dispose.
                (_dataSource, EnumSchemas schemas) = RdbDataSources.SharedPostgres(final, options.PasswordProvider);
                _ctxOptions = BuildPostgresOptions(_dataSource, schemas, options);
                void ReplaceSource()
                {
                    NpgsqlDataSource renewed =
                        RdbDataSources.RenewPostgres(final, options.PasswordProvider, schemas, _dataSource!);
                    _ctxOptions = BuildPostgresOptions(renewed, schemas, options);
                    _dataSource = renewed;
                }
                _renewDataSource = RdbDataSources.HasSeveralHosts(_dataSource) ? ReplaceSource : null;
#if NET8_0
                // Npgsql 8's ClearPool targets connection-string pools. It has no public
                // Clear on a data source. Probe without a pool first so a long read-only
                // interval does not create a new EF service provider on every retry.
                _refreshWriter = stale =>
                {
                    var probe = new NpgsqlConnectionStringBuilder(final)
                    {
                        Pooling = false, Multiplexing = false, Enlist = false, MinPoolSize = 0
                    };
                    using var temporary = RdbDataSources.BuildPostgres(probe.ConnectionString, options.PasswordProvider, schemas);
                    using var connection = temporary.OpenConnection();
                    using var command = connection.CreateCommand();
                    command.CommandText = "SELECT " + PostgresWritable;
                    if (command.ExecuteScalar() is true)
                    {
                        lock (_renewLock)
                            if (ReferenceEquals(stale, _dataSource))
                                ReplaceSource();
                    }
                };
#endif
            });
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
            _coordinationKey = DatabaseKey(csb);
            string final = csb.ConnectionString;
            Open(options, ServerName("MySQL", csb.Server, (int)csb.Port, 3306), passwordMayChange,
                () => _ctxOptions = options.PasswordProvider is { } password
                    ? BuildMySqlOptions(RdbDataSources.SharedMySql(final, password), options)
                    : BuildMySqlOptions(final, options));
        }
    }

    /// <summary>Builds EF Core options with PostgreSQL enum mappings and user configuration.</summary>
    /// <param name="dataSource">The PostgreSQL data source providing pooled connections and enum mappings.</param>
    /// <param name="schemas">The schemas the enum types live in; used on net10.0 only (see the comment inside).</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <returns>Configured PostgreSQL EF Core options shared by operation-scoped contexts.</returns>
    private DbContextOptions<OptunaRdbContext> BuildPostgresOptions(
        NpgsqlDataSource dataSource, EnumSchemas schemas, EFCoreRdbOptions options)
    {
        var ob = new DbContextOptionsBuilder<OptunaRdbContext>();
        ob.UseNpgsql(dataSource, npg =>
        {
#if !NET8_0
            // EF Core 9 (net10.0): register the native enum types on the EF provider via the v9
            // options-builder MapEnum. On net8.0 (EF Core 8) that API does not exist; the provider takes
            // the names from the data source there. The data-source MapEnum (applied to _dataSource on both
            // TFMs) performs the value conversion.
            RdbDataSources.MapEnums(npg, schemas);
#endif
            options.ConfigureNpgsql?.Invoke(npg);
        });
        return Finish(ob, options);
    }

    /// <summary>Builds EF Core options for MySQL, detecting its server version when none is supplied.</summary>
    /// <param name="connString">The native provider connection string.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <returns>Configured MySQL EF Core options shared by operation-scoped contexts.</returns>
    /// <exception cref="MySqlException">The server does not answer the version query, or refuses the login.</exception>
    private DbContextOptions<OptunaRdbContext> BuildMySqlOptions(string connString, EFCoreRdbOptions options)
    {
        var ob = new DbContextOptionsBuilder<OptunaRdbContext>();
        ServerVersion version = options.MySqlServerVersion ?? ServerVersion.AutoDetect(connString);
        ob.UseMySql(connString, version, my => options.ConfigureMySql?.Invoke(my));
        return FinishMySql(ob, options);
    }

    /// <summary>The same for connections that come from a data source.</summary>
    /// <param name="dataSource">The caller's data source, or the shared one that asks for the password.</param>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <returns>Configured MySQL EF Core options shared by operation-scoped contexts.</returns>
    /// <exception cref="InvalidOperationException">The data source's connection string lacks a flag that Pomelo needs.</exception>
    /// <exception cref="MySqlException">The server does not answer the version query, or refuses the login.</exception>
    private DbContextOptions<OptunaRdbContext> BuildMySqlOptions(DbDataSource dataSource, EFCoreRdbOptions options)
    {
        var ob = new DbContextOptionsBuilder<OptunaRdbContext>();
        ServerVersion? version = options.MySqlServerVersion;
        if (version is null)
        {
            // ServerVersion.AutoDetect makes a connection of its own from the connection string, and so without the password.
            using DbConnection probe = dataSource.OpenConnection();
            version = ServerVersion.Parse(probe.ServerVersion);
        }
        ob.UseMySql(dataSource, version, my => options.ConfigureMySql?.Invoke(my));
        return FinishMySql(ob, options);
    }

    /// <summary>Adds what every MySQL context gets, then what every context gets.</summary>
    /// <param name="ob">The options, with the provider wired up.</param>
    /// <param name="options">The storage's configuration.</param>
    /// <returns>The finished options.</returns>
    private DbContextOptions<OptunaRdbContext> FinishMySql(
        DbContextOptionsBuilder<OptunaRdbContext> ob, EFCoreRdbOptions options)
    {
        if (options.EnforceStrictMode)
            ob.AddInterceptors(new MySqlStrictMode());
        return Finish(ob, options);
    }

    /// <summary>Applies the settings that every context gets, and after them the application's own, which win.</summary>
    /// <param name="ob">The options, with the provider wired up.</param>
    /// <param name="options">The storage's configuration.</param>
    /// <returns>The finished options.</returns>
    private DbContextOptions<OptunaRdbContext> Finish(
        DbContextOptionsBuilder<OptunaRdbContext> ob, EFCoreRdbOptions options)
    {
        // From the 20th distinct address on (on .NET 8: address, credentials or password provider) EF Core throws from every
        // new context, to show an application that it builds options in a loop. A process that was given a new URL for each
        // rotated password would break after some hours; it goes on with a little more memory per address instead.
        ob.ConfigureWarnings(w => w.Log(CoreEventId.ManyServiceProvidersCreatedWarning));
        options.ConfigureDbContext?.Invoke(ob);
        if (_primaryEpoch is not null)
            ob.AddInterceptors(_primaryEpoch, new RdbPrimaryEpoch.BeforeCommit(_primaryEpoch));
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
        if (options.DatabaseFenceToken is <= 0)
            throw new ArgumentOutOfRangeException(nameof(options.DatabaseFenceToken), "The writer token must be positive.");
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

    /// <summary>
    ///     Map Optuna's four native PostgreSQL enum types (<c>studydirection</c>, <c>trialstate</c>,
    ///     <c>trialvaluetype</c>, <c>trialintermediatevaluetype</c>) onto an
    ///     <see cref="NpgsqlDataSourceBuilder" />, using the enum labels' verbatim names. Call this when
    ///     building a data source to pass to <see cref="RDBStorage(NpgsqlDataSource, EFCoreRdbOptions?, bool)" />.
    ///     It maps the bare names, which is right while the database holds one Optuna; otherwise use the overload
    ///     that names the schema.
    /// </summary>
    /// <param name="b">The provider builder on which Optuna database enum mappings are registered.</param>
    /// <exception cref="ArgumentNullException"><paramref name="b" /> is null.</exception>
    public static void MapOptunaEnums(NpgsqlDataSourceBuilder b) => MapOptunaEnums(b, null);

    /// <summary>
    ///     Map Optuna's four native PostgreSQL enum types as they exist in one schema: needed when two teams, or staging and
    ///     production, keep Optuna in a schema each of the same database. Npgsql searches the whole database for a bare type name
    ///     and refuses one that it finds twice.
    /// </summary>
    /// <param name="b">The provider builder on which Optuna database enum mappings are registered.</param>
    /// <param name="schema">
    ///     The schema that holds the types, as the catalog spells it (<c>team_b</c>, not quoted); it should be the one the
    ///     connections find Optuna's tables in (<c>Search Path</c>). Null or empty maps the bare names.
    /// </param>
    /// <remarks>The constructors that take a URL or a connection string find the schema out by themselves.</remarks>
    /// <exception cref="ArgumentNullException"><paramref name="b" /> is null.</exception>
    public static void MapOptunaEnums(NpgsqlDataSourceBuilder b, string? schema)
    {
        ArgumentNullException.ThrowIfNull(b);
        RdbDataSources.MapEnums(b, EnumSchemas.AllIn(schema));
    }

    /// <summary>Creates an operation-scoped EF Core context using the immutable storage configuration.</summary>
    /// <returns>A new context that the caller must dispose after the operation.</returns>
    private OptunaRdbContext NewContext() => new(_ctxOptions);

    /// <summary>
    ///     Runs one operation on a short-lived context, and again on a new one as long as the server is away or another worker's
    ///     lock is in the way (<see cref="OutageWatch" />). A failed attempt's context is gone before the wait begins, and with it
    ///     the broken connection, the transaction's locks and the entities of a transaction that never happened.
    /// </summary>
    /// <typeparam name="T">The operation's result.</typeparam>
    /// <param name="operation">The operation. It reads everything it returns before it ends, since the context does not outlive it.</param>
    /// <returns>The first successful attempt's result.</returns>
    /// <exception cref="Exception">The operation's own exceptions, and the database's once waiting is over or would not help.</exception>
    private T Run<T>(Func<OptunaRdbContext, T> operation) => _watch.Run(_ =>
    {
        try
        {
            return RunOnce(operation);
        }
        catch (Exception e) when (_renewDataSource is not null && RdbFailures.IsUnknownType(e) && RenewEnumTypes())
        {
            // The driver found out while it prepared a statement or read a row, so the transaction was rolled back.
            return RunOnce(operation);
        }
    }, _classify);

    /// <summary>Discards sessions routed to a former primary before the outage watch retries.</summary>
    /// <typeparam name="T">The operation's result.</typeparam>
    /// <param name="operation">One attempt against the current provider.</param>
    /// <returns>The successful result.</returns>
    private T RunOnce<T>(Func<OptunaRdbContext, T> operation)
    {
        var source = _dataSource;
        using var ctx = NewContext();
        try
        {
            return operation(ctx);
        }
        catch (Exception error) when (_hasWritten && RdbFailures.IsReadOnly(error))
        {
            // The DNS record or proxy now routes fresh connections to the new writer.
            // Reusing the old session until the end of the outage budget starves this operation.
            DiscardPool(ctx.Database.GetDbConnection(), source);
            throw;
        }
    }

    /// <summary>Retires only the pool serving the demoted database.</summary>
    /// <param name="connection">The affected data connection.</param>
    /// <param name="source">The PostgreSQL data source in use at the start of the attempt.</param>
    private void DiscardPool(DbConnection connection, NpgsqlDataSource? source)
    {
        if (connection is MySqlConnection mysql)
            MySqlConnection.ClearPool(mysql);
#if NET8_0
        else if (_refreshWriter is not null && source is not null)
            _refreshWriter(source);
#else
        else if (source is not null)
            source.Clear();
#endif
        else
            NpgsqlConnection.ClearPool((NpgsqlConnection)connection);
    }

    /// <summary>Reads a record and all its child tables from a single database snapshot.</summary>
    /// <typeparam name="T">Materialized result.</typeparam>
    /// <param name="read">The complete read, repeated as a unit if the execution strategy retries.</param>
    /// <returns>The records visible at the first query in this attempt.</returns>
    private T ReadSnapshot<T>(Func<OptunaRdbContext, T> read)
        => Run(ctx => ctx.Database.CreateExecutionStrategy().Execute(() =>
        {
            ctx.ReadingSnapshot = true;
            using var snapshot = ctx.Database.BeginTransaction(System.Data.IsolationLevel.RepeatableRead);
            var result = read(ctx);
            snapshot.Commit();
            return result;
        }));

    /// <summary>
    ///     Replaces a data source with several hosts that does not know Optuna's enum types, so that a worker goes on after the
    ///     types were created, or created anew, behind its back.
    /// </summary>
    /// <returns><c>true</c> when the types are known now, and the failed operation is worth repeating.</returns>
    /// <remarks>
    ///     Npgsql reads a database's types at the first connection and keeps them. Asking it to read them again works for one
    ///     host; with several, each host has a catalog of its own that no public method refreshes. A host whose types were read
    ///     before they existed, such as a standby that was asked a moment before the new tables reached it, would refuse every
    ///     write once it becomes the primary, until the process ends.
    /// </remarks>
    /// <exception cref="NpgsqlException">The server does not answer.</exception>
    private bool RenewEnumTypes()
    {
        lock (_renewLock)
        {
            // Another thread may have replaced it while this one waited.
            if (!RdbDataSources.KnowsEnumTypes(_dataSource!))
            {
                _renewDataSource!();
                return RdbDataSources.KnowsEnumTypes(_dataSource!);
            }
            return true;
        }
    }

    /// <summary>
    ///     Run a mutating operation on a fresh short-lived context under EF Core's configured
    ///     <see cref="IExecutionStrategy" />. The body opens and commits its own transaction; wrapping
    ///     it in the strategy is what lets a caller enable <c>EnableRetryOnFailure()</c> without hitting
    ///     "the configured execution strategy does not support user-initiated transactions" — and the
    ///     change tracker is cleared before each attempt so a retry starts clean. The default strategy
    ///     does not retry; the storage's own waiting (<see cref="Run{T}" />) goes round either.
    /// </summary>
    /// <param name="body">
    ///     The operation executed in the current context or scope; its exceptions propagate to the caller, except database errors
    ///     (below). It may run again after a commit whose answer was lost, so it has to be one that changes nothing the second
    ///     time, or to look first whether an earlier run of it was stored.
    /// </param>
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
    ///         Optuna's sentence blames the data, so for a server that did not answer the driver's own words are added.
    ///     </para>
    /// </remarks>
    private T Mutate<T>(Func<OptunaRdbContext, T> body)
    {
        try
        {
            T result = Run(ctx => ctx.Database.CreateExecutionStrategy().Execute(() =>
            {
                ctx.ChangeTracker.Clear();
                return body(ctx);
            }));
            _hasWritten = true;
            return result;
        }
        catch (Exception e) when (RdbFailures.IsDatabaseError(e) && !RdbFailures.IsIntegrityError(e))
        {
            throw new StorageInternalError(
                _classify(e) == StorageFailure.Outage
                    ? $"{CommitErrorMessage}Here the server did not answer: {OutageWatch.Reason(e)}."
                    : CommitErrorMessage, e);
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
    ///     Whether a stored time is the one an earlier attempt sent, which is how that attempt's row is recognized. MySQL keeps
    ///     whole seconds and PostgreSQL microseconds, so a second of difference is allowed.
    /// </summary>
    /// <param name="stored">The time in the database.</param>
    /// <param name="sent">The time that was sent.</param>
    /// <returns><c>true</c> when both are missing or close enough.</returns>
    private static bool SameMoment(DateTime? stored, DateTime? sent)
        => stored is { } a && sent is { } b ? (a - b).Duration() <= TimeSpan.FromSeconds(1) : stored is null && sent is null;

    /// <summary>Runs a database mutation with the configured execution strategy and transaction ownership.</summary>
    /// <param name="body">The operation executed in the current context or scope; its exceptions propagate to the caller.</param>
    private void Mutate(Action<OptunaRdbContext> body) => Mutate<object?>(ctx =>
    {
        body(ctx);
        return null;
    });

    /// <summary>Opens and configures the storage resources, then initializes or verifies the Optuna schema.</summary>
    /// <param name="options">The storage and provider configuration applied before schema initialization.</param>
    /// <exception cref="InvalidOperationException">
    ///     The application's own data source has several hosts and does not know the enum types.
    /// </exception>
    private void Initialize(EFCoreRdbOptions options)
    {
        // A fenced worker must never bootstrap schema or metadata through autocommit.
        // In particular, MySQL commits DDL implicitly even inside a transaction.
        if (options.DatabaseFenceToken is null && !options.SkipTableCreation)
        {
            using var schema = NewContext();
            RdbSchema.EnsureCreated(schema, _provider);
        }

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
        // With several hosts that reload reaches none of the hosts' own catalogs (see RenewEnumTypes).
        if (_dataSource is not null && RdbDataSources.HasSeveralHosts(_dataSource)
            && !(_renewDataSource is null ? RdbDataSources.KnowsEnumTypes(_dataSource) : RenewEnumTypes()))
            throw new InvalidOperationException(
                "Optuna's tables are in place, but this data source does not know their enum types: it had read the database's "
                + "types before the tables were created, and Npgsql cannot read them again for several hosts. Build a new data "
                + "source and open the storage again, or start the program again. This happens once per database.");

        using var ctx = NewContext();
        if (options.DatabaseFenceToken is null)
        {
            InitVersionInfo(ctx);
            InitAlembic(ctx);
        }
        else
        {
            if (!ctx.VersionInfos.Any() || !ctx.AlembicVersions.Any())
                throw new InvalidOperationException("Initialize the Optuna schema before starting a fenced worker.");
            if (_provider == RdbProvider.MySql && !ctx.Database.SqlQueryRaw<int>(
                "SELECT 1 AS `Value` FROM information_schema.tables WHERE table_schema = DATABASE() " +
                "AND table_name = 'optunasharp_write_fence' AND engine = 'InnoDB'").Any())
                throw new InvalidOperationException("The MySQL writer fence requires an InnoDB table.");
        }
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
        int? sent = null; // the study of an attempt whose commit went out, in case its answer does not arrive
        int studyId = Mutate(ctx =>
        {
            // That attempt was stored after all. Creating the study again would report the worker's own study as a duplicate.
            if (sent is { } id && ctx.Studies.Any(s => s.StudyId == id && s.StudyName == name))
                return id;
            sent = null;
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
                sent = study.StudyId;
                tx.Commit();
            }
            catch (DbUpdateException e) when (RdbFailures.IsUniqueViolation(e))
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
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    public override void DeleteStudy(int studyId)
    {
        bool sent = false; // whether an attempt's commit went out, in case its answer does not arrive
        Mutate(ctx =>
        {
            using var tx = ctx.Database.BeginTransaction();
            // That attempt was stored after all: the study is gone because this call deleted it.
            if (sent && !ctx.Studies.AsNoTracking().Any(s => s.StudyId == studyId))
                return;
            // Prevent new trials and acquire each trial before removing its children.
            // A late attribute or parameter would otherwise break the foreign key at DELETE.
            FindStudyForUpdate(ctx, studyId);
            ctx.Database.ExecuteSqlRaw(
                "SELECT trial_id FROM trials WHERE study_id = {0} ORDER BY trial_id FOR UPDATE", studyId);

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
            sent = true;
            tx.Commit();
        });
    }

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
            FindStudyForUpdate(ctx, studyId);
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
        FindStudyForUpdate(ctx, studyId);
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
    public override int GetStudyIdFromName(string studyName) => Run(ctx =>
    {
        var id = ctx.Studies.AsNoTracking()
            .Where(s => s.StudyName == studyName).Select(s => (int?)s.StudyId).FirstOrDefault();
        if (id is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return id.Value;
    });

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The study identifier does not exist.</exception>
    public override string GetStudyNameFromId(int studyId) => Run(ctx =>
    {
        var name = ctx.Studies.AsNoTracking()
            .Where(s => s.StudyId == studyId).Select(s => s.StudyName).FirstOrDefault();
        if (name is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return name;
    });

    /// <inheritdoc />
    public override List<StudyDirection> GetStudyDirections(int studyId) => ReadSnapshot(ctx =>
    {
        EnsureStudyExists(ctx, studyId);
        return ctx.StudyDirections.AsNoTracking()
            .Where(d => d.StudyId == studyId).OrderBy(d => d.Objective)
            .Select(d => d.Direction).AsEnumerable()
            .Select(RdbModels.DirectionFromDb).ToList();
    });

    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId) => ReadSnapshot(ctx =>
    {
        EnsureStudyExists(ctx, studyId);
        var attrs = new OrderedDict<string, object?>();
        var rows = ctx.StudyUserAttributes.AsNoTracking().Where(a => a.StudyId == studyId);
        foreach (var row in AttributesInKeyOrder ? rows.OrderBy(a => a.Key) : rows.OrderBy(a => a.StudyUserAttributeId))
            attrs[row.Key!] = PyJson.Loads(row.ValueJson!);
        return attrs;
    });

    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId) => ReadSnapshot(ctx =>
    {
        EnsureStudyExists(ctx, studyId);
        var attrs = new OrderedDict<string, object?>();
        var rows = ctx.StudySystemAttributes.AsNoTracking().Where(a => a.StudyId == studyId);
        foreach (var row in AttributesInKeyOrder ? rows.OrderBy(a => a.Key) : rows.OrderBy(a => a.StudySystemAttributeId))
            attrs[row.Key!] = PyJson.Loads(row.ValueJson!);
        return attrs;
    });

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
    public override List<FrozenStudy> GetAllStudies() => ReadSnapshot(ctx =>
    {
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
    });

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
    /// <exception cref="StorageInternalError">
    ///     The database rejected the insert, or a lock conflict persisted through every retry, or the server stayed away.
    /// </exception>
    /// <remarks>
    ///     <para>
    ///         Port of Optuna's <c>_create_new_trial</c>: the creating transaction holds the study's row lock (see
    ///         <see cref="FindStudyForUpdate" />), so concurrent creators, from threads or processes, number their trials
    ///         one after another. A deadlock or lock timeout retries the whole creation up to five times, after a random
    ///         sleep of up to two seconds, as Optuna does; that is the rule for every write here
    ///         (<see cref="StorageFailure.Conflict" />). Optuna retries every <c>OperationalError</c> this way, which on
    ///         SQLAlchemy also covers invalid input such as an over-long string; here such errors fail at once and only
    ///         lock conflicts are retried.
    ///     </para>
    ///     <para>
    ///         When the answer to a commit is lost, the next attempt looks for its own trial first. Optuna creates a second one,
    ///         and the first stays <c>RUNNING</c> for good.
    ///     </para>
    /// </remarks>
    public FrozenTrial CreateNewTrialFull(int studyId, FrozenTrial? templateTrial = null)
    {
        // The trial of an attempt whose commit went out, in case its answer does not arrive, and the start time it wrote.
        FrozenTrial? sent = null;
        DateTime? sentStart = null;
        return Mutate(ctx =>
        {
            if (sent is not null)
            {
                // The start time besides the id and number, because a server that crashed may give the id to another worker.
                var row = ctx.Trials.AsNoTracking()
                    .Where(t => t.TrialId == sent.TrialId && t.StudyId == studyId && t.Number == sent.Number)
                    .Select(t => new { t.DatetimeStart }).FirstOrDefault();
                if (row is not null && SameMoment(row.DatetimeStart, sentStart))
                    return sent;
                sent = null;
            }
            return CreateNewTrialOnce(ctx, studyId, templateTrial, (created, start) =>
            {
                CheckPublication(ctx, "enqueue", studyId);
                sent = created;
                sentStart = start;
            });
        });
    }

    /// <summary>One attempt of <see cref="CreateNewTrialFull" />, in a transaction of its own.</summary>
    /// <param name="ctx">The attempt's context, without a transaction yet.</param>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <param name="templateTrial">An optional trial snapshot whose attributes, parameters, values, and state initialize the new record.</param>
    /// <param name="beforeCommit">Gets the finished trial and the start time as it was written, right before the commit goes out.</param>
    /// <returns>The newly stored trial including its assigned identifier and study-local number.</returns>
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    private static FrozenTrial CreateNewTrialOnce(
        OptunaRdbContext ctx, int studyId, FrozenTrial? templateTrial, Action<FrozenTrial, DateTime?> beforeCommit)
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
        FrozenTrial created;
        if (templateTrial is not null)
        {
            created = templateTrial.DeepCopy();
            created.SetNumber(number);
            created.SetDatetimeStart(datetimeStart);
            created.TrialId = trialId;
        }
        else
        {
            created = new FrozenTrial(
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
        }
        beforeCommit(created, trial.DatetimeStart);
        tx.Commit();
        return created;
    }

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
        // A parameter's first distribution is a study-wide decision. Lock parent before
        // child, as in deletion. A lookup made before a lock wait must not pin a MySQL
        // snapshot that predates the other writer's commit.
        using var tx = cachedDistribution is null
            ? ctx.Database.BeginTransaction(System.Data.IsolationLevel.ReadCommitted)
            : ctx.Database.BeginTransaction();
        if (cachedDistribution is null)
        {
            var studyId = ctx.Trials.AsNoTracking().Where(t => t.TrialId == trialId)
                .Select(t => (int?)t.StudyId).SingleOrDefault();
            if (studyId is null)
                throw new KeyError(RdbModels.NotFoundMsg);
            FindStudyForUpdate(ctx, studyId.Value);
        }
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
        catch (DbUpdateException e) when (RdbFailures.IsUniqueViolation(e))
        {
            tx.Rollback();
        }
    });

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The trial or requested parameter does not exist.</exception>
    public override double GetTrialParam(int trialId, string paramName) => Run(ctx =>
    {
        EnsureTrialExists(ctx, trialId);
        var value = ctx.TrialParams.AsNoTracking()
            .Where(p => p.TrialId == trialId && p.ParamName == paramName)
            .Select(p => p.ParamValue).FirstOrDefault();
        if (value is null)
            throw new KeyError(RdbModels.NotFoundMsg);
        return value.Value;
    });

    // ------------------------------------------------------------------ trial state / values

    /// <inheritdoc />
    /// <exception cref="NumSharp.KeyError">The trial does not exist.</exception>
    /// <exception cref="UpdateFinishedTrialError">The trial has finished, by another worker's hand or an earlier call.</exception>
    /// <remarks>
    ///     After a lost commit reply, a retry compares the state, timestamp and stored objective bits.
    ///     A queue claim holds its own session lock across retries. Two claimants may otherwise report
    ///     success for a single transition to <c>RUNNING</c> in the same timestamp window.
    /// </remarks>
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
    {
        using var claim = state == TrialState.Running
            ? (DatabaseOperation)AcquireOperation("claim", trialId, default)
            : null;
        DateTime? sent = null; // the time written by an attempt whose commit went out, in case its answer does not arrive
        return Mutate(ctx =>
        {
            using var tx = ctx.Database.BeginTransaction();
            try
            {
                var trial = FindTrialForUpdate(ctx, trialId);
                // The claim must still be ours even on the read-only recovery path.
                claim?.CheckLock(ctx.Database.GetDbConnection(), tx.GetDbTransaction());
                if (sent is not null && trial.State == RdbModels.StateToDb(state)
                    && SameMoment(state == TrialState.Running ? trial.DatetimeStart : trial.DatetimeComplete, sent)
                    && SameObjectives(ctx, trialId, values))
                    return true;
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
                CheckPublication(ctx, "tell", trialId);
                sent = state == TrialState.Running ? trial.DatetimeStart : trial.DatetimeComplete;
                tx.Commit();
            }
            catch (DbUpdateException e) when (RdbFailures.IsUniqueViolation(e))
            {
                tx.Rollback();
                return false;
            }
            return true;
        });
    }

    /// <summary>Disambiguates two finishes in the same timestamp window after a lost commit reply.</summary>
    /// <param name="ctx">The retry transaction holding the trial row lock.</param>
    /// <param name="trialId">The trial being recovered.</param>
    /// <param name="expected">Objectives sent by this worker, in order.</param>
    /// <returns>Whether the stored objectives match every bit, including the number and order of values.</returns>
    private static bool SameObjectives(OptunaRdbContext ctx, int trialId, IReadOnlyList<double>? expected)
    {
        var stored = ctx.TrialValues.AsNoTracking().Where(v => v.TrialId == trialId).OrderBy(v => v.Objective).ToList();
        if (stored.Count != (expected?.Count ?? 0))
            return false;
        for (int i = 0; i < stored.Count; i++)
        {
            var row = stored[i];
            if (row.Objective != i || BitConverter.DoubleToInt64Bits(RdbModels.StoredReprToValue(row.Value, row.ValueType))
                != BitConverter.DoubleToInt64Bits(expected![i]))
                return false;
        }
        return true;
    }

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
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber) => Run(ctx =>
    {
        var trialId = ctx.Trials.AsNoTracking()
            .Where(t => t.Number == trialNumber && t.StudyId == studyId)
            .Select(t => (int?)t.TrialId).FirstOrDefault();
        if (trialId is null)
            throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                $"No trial with trial number {trialNumber} exists in study with study_id {studyId}."));
        return trialId.Value;
    });

    /// <inheritdoc />
    public override FrozenTrial GetTrial(int trialId) => ReadSnapshot(ctx =>
    {
        EnsureTrialExists(ctx, trialId);
        var trials = GetTrialsInternal(ctx, studyId: null, singleTrialId: trialId, states: null,
            includedTrialIds: null, trialIdGreaterThan: -1, AttributesInKeyOrder);
        return trials[0];
    });

    /// <inheritdoc />
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null) => ReadSnapshot(ctx =>
    {
        EnsureStudyExists(ctx, studyId);
        return GetTrialsInternal(ctx, studyId, singleTrialId: null, states, includedTrialIds: null, trialIdGreaterThan: -1,
            AttributesInKeyOrder);
    });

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
        int trialIdGreaterThan) => ReadSnapshot(ctx =>
    {
        EnsureStudyExists(ctx, studyId);
        return GetTrialsInternal(ctx, studyId, singleTrialId: null, states, includedTrialIds, trialIdGreaterThan,
            AttributesInKeyOrder);
    });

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
    public int GetBestTrialId(int studyId, StudyDirection direction) => Run(ctx =>
    {
        int? trialId = BestTrialIdQuery(ctx, studyId, direction).FirstOrDefault();
        if (trialId is null)
            throw new ValueError(RdbModels.NotFoundMsg);
        return trialId.Value;
    });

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
    /// <exception cref="DbException">
    ///     The server is away or refuses the write; the exception may be EF Core's, with the driver's inside.
    /// </exception>
    /// <remarks>
    ///     Does not wait for a server that is away, unlike every other operation: a heartbeat thread has a rhythm of its own and
    ///     tries again a few seconds later, and it has to notice meanwhile that its trial has ended. It is written twice at most,
    ///     at once, because one failure is usually a pooled connection that was closed while it was idle.
    /// </remarks>
    public void RecordHeartbeat(int trialId)
    {
        string sql = _provider == RdbProvider.PostgreSql
            ? "INSERT INTO trial_heartbeats (trial_id, heartbeat) VALUES ({0}, CURRENT_TIMESTAMP) " +
              "ON CONFLICT (trial_id) DO UPDATE SET heartbeat = CURRENT_TIMESTAMP"
            : "INSERT INTO trial_heartbeats (trial_id, heartbeat) VALUES ({0}, CURRENT_TIMESTAMP) " +
              "ON DUPLICATE KEY UPDATE heartbeat = CURRENT_TIMESTAMP";
        for (bool again = false; ; again = true)
        {
            try
            {
                RunOnce(ctx =>
                {
                    if (_primaryEpoch is null)
                        return ctx.Database.ExecuteSqlRaw(sql, trialId);
                    return ctx.Database.CreateExecutionStrategy().Execute(() =>
                    {
                        using var transaction = ctx.Database.BeginTransaction();
                        int written = ctx.Database.ExecuteSqlRaw(sql, trialId);
                        transaction.Commit();
                        return written;
                    });
                });
                _watch.Answered();
                return;
            }
            catch (Exception e) when (_watch.Tolerance > TimeSpan.Zero && _classify(e) != StorageFailure.Permanent)
            {
                if (!again)
                    continue;
                if (_classify(e) == StorageFailure.Outage)
                    _watch.Noticed(e);
                throw;
            }
        }
    }

    /// <summary>Finds running trials whose recorded heartbeat is older than the configured grace period.</summary>
    /// <param name="studyId">The storage-wide study identifier, not its display name.</param>
    /// <returns>Identifiers of running trials whose existing heartbeat has expired.</returns>
    public List<int> GetStaleTrialIds(int studyId) => Run(ctx =>
    {
        int gracePeriod = _gracePeriod ?? 2 * _heartbeatInterval!.Value;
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
    });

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

    /// <summary>
    ///     Disposes an injected data source passed with <c>ownsDataSource: true</c> (and its
    ///     pooled connections). Everything else is left open: an injected data source with
    ///     <c>ownsDataSource: false</c> stays the caller's, and the URL / connection-string constructors use a
    ///     data source shared per connection string for the life of the process (see
    ///     <see cref="RdbDataSources" />), so disposing one storage never breaks another on the same
    ///     database. MySQL keeps no per-storage resource then (MySqlConnector pools by connection string).
    /// </summary>
    /// <remarks>
    ///     A DI container calls this when it disposes a scope synchronously. The owned data source closes its pooled
    ///     physical connections on the calling thread; in async code prefer <see cref="DisposeAsync" />.
    /// </remarks>
    public void Dispose() => _ownedDataSource?.Dispose();

    /// <summary>
    ///     The asynchronous form of <see cref="Dispose" />: disposes an injected data source passed with
    ///     <c>ownsDataSource: true</c> through the driver's asynchronous close, which shuts its pooled physical connections
    ///     without blocking a thread. Everything <see cref="Dispose" /> leaves open stays open here too: a data source
    ///     the caller owns, the per-connection-string shared data source, and MySQL's pools.
    /// </summary>
    /// <returns>A task that completes once the owned data source is closed, or at once when the storage owns none.</returns>
    /// <remarks>
    ///     Used by <c>await using</c> and by DI scopes that are disposed asynchronously (ASP.NET Core request scopes,
    ///     <c>AsyncServiceScope</c>). Safe to combine with <see cref="Dispose" />: the drivers' data sources ignore a second
    ///     disposal, so whichever method runs first closes it.
    /// </remarks>
    public ValueTask DisposeAsync() => _ownedDataSource?.DisposeAsync() ?? default;
}
