using System;
using System.Collections.Generic;
using System.Data.Common;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Internal;
using MySqlConnector;
using Npgsql;
using Npgsql.NameTranslation;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     The schema that each of Optuna's four PostgreSQL enum types lives in, as one storage sees them. <c>default</c> names none,
///     so that the types are looked up by their bare names.
/// </summary>
/// <param name="StudyDirection">The schema of <c>studydirection</c>, or null for the bare name.</param>
/// <param name="TrialState">The schema of <c>trialstate</c>, or null for the bare name.</param>
/// <param name="TrialValueType">The schema of <c>trialvaluetype</c>, or null for the bare name.</param>
/// <param name="TrialIntermediateValueType">The schema of <c>trialintermediatevaluetype</c>, or null for the bare name.</param>
/// <remarks>
///     PostgreSQL resolves the tables' bare names through the session's <c>search_path</c>, but Npgsql looks an enum type up in
///     the whole database and refuses a name that occurs twice. Two teams with Optuna in a schema each therefore need the
///     types mapped with their schema.
/// </remarks>
internal readonly record struct EnumSchemas(
    string? StudyDirection, string? TrialState, string? TrialValueType, string? TrialIntermediateValueType)
{
    /// <summary>All four types in one schema, which is how both Optuna and OptunaSharp create them.</summary>
    /// <param name="schema">The schema, or null for the bare names.</param>
    /// <returns>The value for <see cref="RdbDataSources.MapEnums(NpgsqlDataSourceBuilder, EnumSchemas)" />.</returns>
    internal static EnumSchemas AllIn(string? schema) => new(schema, schema, schema, schema);
}

/// <summary>
///     Builds the drivers' data sources, from which every connection of a storage comes, and shares them between the storages of
///     a process.
/// </summary>
/// <remarks>
///     <para>
///         Why shared instead of one per storage: Npgsql's EF Core 8 provider (the net8.0 build) gives every
///         distinct <see cref="NpgsqlDataSource" /> <i>instance</i> its own EF internal service provider
///         (<c>ShouldUseSameServiceProvider</c> compares it by reference), EF caches those providers for the
///         life of the process, and once more than twenty exist EF Core throws
///         <c>ManyServiceProvidersCreatedWarning</c> as an <see cref="InvalidOperationException" /> from every
///         new context — PostgreSQL and MySQL alike. Per-storage data sources therefore capped a .NET 8 process
///         at about twenty PostgreSQL storages over its whole lifetime (disposing them did not help). Sharing
///         bounds providers by the number of distinct databases. EF Core 9's provider (net10.0) no longer keys
///         on the instance, but the sharing applies on both targets so storage lifetime does not depend on the
///         target framework.
///     </para>
///     <para>
///         A shared data source is never disposed, like the per-connection-string pools of classic ADO.NET and of
///         MySqlConnector. Idle physical connections are still closed by the drivers' idle pruning.
///     </para>
/// </remarks>
internal static class RdbDataSources
{
    private static readonly NpgsqlNullNameTranslator _verbatim = new();

    // Per connection string and password provider, one data source for each set of schemas the enum types were found in. That is
    // one in practice; a second appears when tables are created, while the process runs, in a schema earlier in the search path.
    private static readonly Dictionary<(string ConnectionString, Func<CancellationToken, ValueTask<string>>? Password),
        List<(EnumSchemas Schemas, NpgsqlDataSource Source)>> _postgres = new();

    private static readonly Dictionary<(string ConnectionString, Func<CancellationToken, ValueTask<string>> Password),
        DbDataSource> _mySql = new();

    // For each enum type the schema of the column that uses it, else of the type the session sees by its bare name, else the
    // schema in which the type is about to be created. The column comes first because the tables decide which types are Optuna's.
    private const string FindEnumSchemasSql = """
        SELECT COALESCE(
            (SELECT n.nspname FROM pg_catalog.pg_attribute a
                JOIN pg_catalog.pg_type t ON t.oid = a.atttypid AND t.typtype = 'e'
                JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace
             WHERE a.attrelid = to_regclass(e.table_name) AND a.attname = e.column_name AND NOT a.attisdropped),
            (SELECT n.nspname FROM pg_catalog.pg_type t
                JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace
             WHERE t.oid = to_regtype(e.type_name)),
            current_schema())::text
        FROM (VALUES
            (1, 'studydirection', 'study_directions', 'direction'),
            (2, 'trialstate', 'trials', 'state'),
            (3, 'trialvaluetype', 'trial_values', 'value_type'),
            (4, 'trialintermediatevaluetype', 'trial_intermediate_values', 'intermediate_value_type')
        ) AS e(position, type_name, table_name, column_name)
        ORDER BY e.position
        """;

    /// <summary>
    ///     The data source that every storage on <paramref name="connectionString" /> shares for the life of the process, with
    ///     Optuna's enum types mapped to the schema in which this session finds them.
    /// </summary>
    /// <param name="connectionString">The final connection string, after <see cref="EFCoreRdbOptions.ConfigureConnectionString" />.</param>
    /// <param name="password">Supplies the password for each new connection, or null to use the connection string's.</param>
    /// <returns>The shared data source, which the caller must not dispose, and the schemas it maps the types to.</returns>
    /// <remarks>
    ///     Asks the server each time, one short query, because the answer can change while a process runs: the tables of a schema
    ///     that comes earlier in the search path may have been created since. Nothing is remembered about a failed attempt.
    /// </remarks>
    /// <exception cref="ArgumentException">The connection string is invalid.</exception>
    /// <exception cref="NpgsqlException">The server does not answer or refuses the login.</exception>
    internal static (NpgsqlDataSource Source, EnumSchemas Schemas) SharedPostgres(
        string connectionString, Func<CancellationToken, ValueTask<string>>? password)
    {
        List<(EnumSchemas Schemas, NpgsqlDataSource Source)>? sources;
        NpgsqlDataSource? known;
        lock (_postgres)
        {
            if (!_postgres.TryGetValue((connectionString, password), out sources))
                _postgres[(connectionString, password)] = sources = new List<(EnumSchemas, NpgsqlDataSource)>();
            known = sources.Count > 0 ? sources[^1].Source : null;
        }

        EnumSchemas schemas;
        if (known is not null)
        {
            schemas = FindEnumSchemas(known);
        }
        else
        {
            // The mapping belongs to the data source, so the question has to be asked before there is one: over a connection that
            // is closed right after it, and that skips Npgsql's loading of the type catalog.
            var once = new NpgsqlConnectionStringBuilder(connectionString)
            {
                Pooling = false,
                Multiplexing = false, // needs the pool
                ServerCompatibilityMode = ServerCompatibilityMode.NoTypeLoading,
            };
            using NpgsqlDataSource temporary = BuildPostgres(once.ConnectionString, password, default);
            schemas = FindEnumSchemas(temporary);
        }

        // Building opens no connection, so the lock is held for a moment only, and two threads never build the same one.
        lock (_postgres)
        {
            foreach (var entry in sources)
                if (entry.Schemas == schemas)
                    return (entry.Source, schemas);
            NpgsqlDataSource source = BuildPostgres(connectionString, password, schemas);
            sources.Add((schemas, source));
            return (source, schemas);
        }
    }

    /// <summary>
    ///     Replaces the shared data source of an address by a new one, which reads each host's types when it first connects to
    ///     it. The old one is left to the storages that still use it; its idle connections close by themselves.
    /// </summary>
    /// <param name="connectionString">The final connection string, as for <see cref="SharedPostgres" />.</param>
    /// <param name="password">The password provider, as for <see cref="SharedPostgres" />.</param>
    /// <param name="schemas">The schemas that the types are mapped to.</param>
    /// <param name="stale">The data source to replace.</param>
    /// <returns>The new data source, or the one that another storage has put in the old one's place already.</returns>
    /// <exception cref="ArgumentException">The connection string is invalid.</exception>
    internal static NpgsqlDataSource RenewPostgres(
        string connectionString, Func<CancellationToken, ValueTask<string>>? password, EnumSchemas schemas, NpgsqlDataSource stale)
    {
        lock (_postgres)
        {
            var sources = _postgres[(connectionString, password)];
            int i = sources.FindIndex(entry => entry.Schemas == schemas);
            if (i >= 0 && !ReferenceEquals(sources[i].Source, stale))
                return sources[i].Source;
            NpgsqlDataSource renewed = BuildPostgres(connectionString, password, schemas);
            if (i >= 0)
                sources[i] = (schemas, renewed);
            else
                sources.Add((schemas, renewed));
            return renewed;
        }
    }

    /// <summary>
    ///     Whether a data source chooses among several hosts. Npgsql then keeps a type catalog for each of them, which cannot
    ///     be read again.
    /// </summary>
    /// <param name="source">The data source, ours or the application's.</param>
    /// <returns><c>true</c> when its address names more than one host; one host named twice counts, too.</returns>
    internal static bool HasSeveralHosts(NpgsqlDataSource source)
        => new NpgsqlConnectionStringBuilder(source.ConnectionString).Host?.Contains(',') == true;

    /// <summary>Whether a data source can send Optuna's enum values, tried out on the host that it connects to now.</summary>
    /// <param name="source">The data source, with the enum types mapped.</param>
    /// <returns><c>false</c> when the driver does not know at least one of the types.</returns>
    /// <exception cref="NpgsqlException">The server does not answer.</exception>
    internal static bool KnowsEnumTypes(NpgsqlDataSource source)
    {
        using NpgsqlConnection connection = source.OpenConnection();
        using var command = new NpgsqlCommand("SELECT $1, $2, $3, $4", connection);
        command.Parameters.Add(new NpgsqlParameter { Value = default(DbStudyDirection) });
        command.Parameters.Add(new NpgsqlParameter { Value = default(DbTrialState) });
        command.Parameters.Add(new NpgsqlParameter { Value = default(DbTrialValueType) });
        command.Parameters.Add(new NpgsqlParameter { Value = default(DbTrialIntermediateValueType) });
        try
        {
            command.ExecuteNonQuery();
            return true;
        }
        catch (Exception e) when (RdbFailures.IsUnknownType(e))
        {
            return false;
        }
    }

    /// <summary>Asks a PostgreSQL server in which schemas a session of this data source finds Optuna's enum types.</summary>
    /// <param name="source">The data source; its role and connection string decide the session's search path.</param>
    /// <returns>
    ///     The schemas. A type that does not exist yet gets the schema in which it would be created. A name with a period in it is
    ///     left out, since neither driver can tell it from a qualified name; such a schema works as long as it is the only one.
    /// </returns>
    /// <exception cref="NpgsqlException">The server does not answer or refuses the login.</exception>
    internal static EnumSchemas FindEnumSchemas(NpgsqlDataSource source)
    {
        var found = new string?[4];
        using NpgsqlConnection connection = source.OpenConnection();
        using var command = new NpgsqlCommand(FindEnumSchemasSql, connection);
        try
        {
            using NpgsqlDataReader reader = command.ExecuteReader();
            for (int i = 0; reader.Read(); i++)
                if (!reader.IsDBNull(0) && reader.GetString(0) is var name && !name.Contains('.'))
                    found[i] = name;
        }
        catch (PostgresException e) when (e.SqlState.StartsWith("42", StringComparison.Ordinal))
        {
            // Not a complete PostgreSQL (a compatible server without these catalog functions): map by the bare names, which is
            // right for every database with one Optuna in it.
            return default;
        }
        return new EnumSchemas(found[0], found[1], found[2], found[3]);
    }

    /// <summary>
    ///     Builds a PostgreSQL data source with Optuna's enum types mapped, for one host or several, including a connection
    ///     string that asks for a kind of server (<c>Target Session Attributes=read-write</c> finds the primary of a cluster).
    /// </summary>
    /// <param name="connectionString">The final connection string. Several hosts are separated by commas and tried in order.</param>
    /// <param name="password">Supplies the password for each new connection, or null to use the connection string's.</param>
    /// <param name="schemas">Where the enum types live.</param>
    /// <returns>The data source, not opened yet; the caller owns it.</returns>
    /// <remarks>
    ///     Npgsql takes the wanted kind of server from the data source and refuses it in the connection string, and it knows it for
    ///     several hosts only. libpq, and so Python Optuna, checks a single host as well: a worker pointed at a standby with
    ///     <c>read-write</c> is refused when it connects, not at its first write. Naming the single host twice gives the same
    ///     check here; the second entry never opens a connection of its own unless the first is unsuitable.
    /// </remarks>
    /// <exception cref="ArgumentException">The connection string is invalid, or names an unknown kind of server.</exception>
    internal static NpgsqlDataSource BuildPostgres(
        string connectionString, Func<CancellationToken, ValueTask<string>>? password, EnumSchemas schemas)
    {
        var csb = new NpgsqlConnectionStringBuilder(connectionString);
        string? wanted = csb.TargetSessionAttributes;
        if (wanted is null or "any")
            return Builder(connectionString, password, schemas).Build();

        csb.TargetSessionAttributes = null;
        if (csb.Host is { } host && !host.Contains(','))
        {
            // An IPv6 address needs brackets before a port; a Unix socket folder may hold a colon of its own.
            string named = (host.Contains(':') && !System.IO.Path.IsPathRooted(host) ? "[" + host + "]" : host)
                           + ":" + csb.Port.ToString(System.Globalization.CultureInfo.InvariantCulture);
            csb.Host = named + "," + named;
        }
        return Builder(csb.ConnectionString, password, schemas).BuildMultiHost().WithTargetSession(wanted switch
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

    /// <summary>The builder that both kinds of PostgreSQL data source start from.</summary>
    /// <param name="connectionString">The connection string, without a wanted kind of server.</param>
    /// <param name="password">Supplies the password for each new connection, or null.</param>
    /// <param name="schemas">Where the enum types live.</param>
    /// <returns>The builder.</returns>
    /// <exception cref="ArgumentException">The connection string is invalid.</exception>
    private static NpgsqlDataSourceBuilder Builder(
        string connectionString, Func<CancellationToken, ValueTask<string>>? password, EnumSchemas schemas)
    {
        var builder = new NpgsqlDataSourceBuilder(connectionString);
        if (password is not null)
        {
            // Npgsql refuses a provider beside a password. The provider was set on purpose, so a password that came along with
            // the address, most often the first one of a rotation, is dropped.
            builder.ConnectionStringBuilder.Password = null;
            builder.ConnectionStringBuilder.Passfile = null;
            var refresh = new PasswordRefresh(password);
            builder.UsePasswordProvider(_ => refresh.Ask(), (_, stop) => password(stop));
        }
        MapEnums(builder, schemas);
        return builder;
    }

    /// <summary>Maps Optuna's four enum types on a data source, by the labels' exact names.</summary>
    /// <param name="b">The builder on which the mappings are registered.</param>
    /// <param name="schemas">Where the types live; <c>default</c> maps the bare names.</param>
    internal static void MapEnums(NpgsqlDataSourceBuilder b, EnumSchemas schemas)
    {
        b.MapEnum<DbStudyDirection>(Qualified("studydirection", schemas.StudyDirection), _verbatim);
        b.MapEnum<DbTrialState>(Qualified("trialstate", schemas.TrialState), _verbatim);
        b.MapEnum<DbTrialValueType>(Qualified("trialvaluetype", schemas.TrialValueType), _verbatim);
        b.MapEnum<DbTrialIntermediateValueType>(
            Qualified("trialintermediatevaluetype", schemas.TrialIntermediateValueType), _verbatim);

        // Npgsql compares the name with "schema.type" as the catalog spells it, so nothing is quoted here.
        static string Qualified(string name, string? schema) => string.IsNullOrEmpty(schema) ? name : schema + "." + name;
    }

#if !NET8_0
    /// <summary>
    ///     Registers the Optuna schema enum types on the PostgreSQL EF Core provider (net10.0 / EF Core 9).
    ///     Uses the v9-only <c>NpgsqlDbContextOptionsBuilder.MapEnum</c>. On net8.0 (EF Core 8) this API does
    ///     not exist: there the EF provider reads the mappings, schema included, from the data source.
    /// </summary>
    /// <param name="b">The provider builder on which Optuna database enum mappings are registered.</param>
    /// <param name="schemas">Where the types live; <c>default</c> maps the bare names.</param>
    internal static void MapEnums(
        global::Npgsql.EntityFrameworkCore.PostgreSQL.Infrastructure.NpgsqlDbContextOptionsBuilder b, EnumSchemas schemas)
    {
        b.MapEnum<DbStudyDirection>("studydirection", schemas.StudyDirection, _verbatim);
        b.MapEnum<DbTrialState>("trialstate", schemas.TrialState, _verbatim);
        b.MapEnum<DbTrialValueType>("trialvaluetype", schemas.TrialValueType, _verbatim);
        b.MapEnum<DbTrialIntermediateValueType>("trialintermediatevaluetype", schemas.TrialIntermediateValueType, _verbatim);
    }
#endif

    /// <summary>
    ///     The MySQL data source that every storage with this connection string and password provider shares for the life of the
    ///     process. Without a provider MySQL needs none: MySqlConnector pools by connection string.
    /// </summary>
    /// <param name="connectionString">The final connection string; a password in it is dropped, because the driver would prefer it to the provider.</param>
    /// <param name="password">Supplies the password for each new connection.</param>
    /// <returns>The shared data source; the caller must not dispose it.</returns>
    /// <exception cref="ArgumentException">The connection string is invalid.</exception>
    internal static DbDataSource SharedMySql(string connectionString, Func<CancellationToken, ValueTask<string>> password)
    {
        lock (_mySql)
        {
            if (!_mySql.TryGetValue((connectionString, password), out DbDataSource? source))
            {
                var csb = new MySqlConnectionStringBuilder(connectionString) { Password = "" };
                _mySql[(connectionString, password)] = source = new MySqlPasswordDataSource(csb.ConnectionString, password);
            }
            return source;
        }
    }

    /// <summary>
    ///     Shares a pending synchronous driver lookup only within the pool that requested it.
    ///     Each waiter has its own budget. The last waiter cancels a provider that is still running.
    /// </summary>
    /// <param name="password">The provider configured for this data source.</param>
    private sealed class PasswordRefresh(Func<CancellationToken, ValueTask<string>> password)
    {
        private readonly object _gate = new();
        private Request? _current;

        /// <summary>One provider invocation shared by concurrent connection attempts.</summary>
        private sealed class Request
        {
            /// <summary>Upper bound for one application invocation.</summary>
            internal readonly CancellationTokenSource Stop = new(TimeSpan.FromSeconds(15));

            /// <summary>Shared result of this in-flight lookup.</summary>
            internal readonly Task<string> Result;

            /// <summary>Active physical opens, counted under the source lock.</summary>
            internal int Waiters;

            /// <summary>Starts the provider off the caller's synchronization context.</summary>
            /// <param name="provider">The application's password function.</param>
            internal Request(Func<CancellationToken, ValueTask<string>> provider)
            {
                var token = Stop.Token;
                Result = Task.Run(() => provider(token).AsTask(), token);
            }

            /// <summary>Releases the provider and observes late errors without blocking a departing caller.</summary>
            /// <returns>Completion of cancellation and cleanup, including any late result.</returns>
            internal async Task Release()
            {
                try
                {
                    if (!Result.IsCompleted)
                        await Stop.CancelAsync().ConfigureAwait(false);
                }
                catch (AggregateException) { } // A callback cannot replace the original failure.
                try { await Result.ConfigureAwait(false); }
                catch (Exception) { } // Already reported to any remaining caller by WaitAsync.
                finally { Stop.Dispose(); }
            }
        }

        /// <summary>Obtains a password. No finished password is reused for a subsequent connection.</summary>
        /// <returns>The password supplied to this connection.</returns>
        internal string Ask()
        {
            var stop = OutageWatch.DispatchStop;
            stop.ThrowIfCancellationRequested();
            var limit = RetryWindow.Remaining;
            if (limit <= TimeSpan.Zero || limit > TimeSpan.FromSeconds(15))
                limit = TimeSpan.FromSeconds(15);
            Request request;
            lock (_gate)
            {
                if (_current is null || _current.Result.IsCompleted)
                    _current = new Request(password);
                request = _current;
                request.Waiters++;
            }
            try { return request.Result.WaitAsync(limit, stop).GetAwaiter().GetResult(); }
            catch (OperationCanceledException) when (!stop.IsCancellationRequested && request.Stop.IsCancellationRequested)
            {
                throw new TimeoutException("Credential lookup exceeded the connection budget.");
            }
            finally
            {
                bool last;
                lock (_gate)
                {
                    last = --request.Waiters == 0;
                    if (last && ReferenceEquals(request, _current))
                        _current = null;
                }
                if (last)
                    _ = request.Release();
            }
        }
    }

    /// <summary>
    ///     Creates MySQL connections that ask for the password when they connect. MySqlConnector's own data source has only a
    ///     provider that is called on a timer, so a rotated password would be used up to one period too late.
    /// </summary>
    private sealed class MySqlPasswordDataSource : DbDataSource
    {
        private readonly Func<MySqlProvidePasswordContext, string> _password;

        /// <summary>Creates the source; opens nothing.</summary>
        /// <param name="connectionString">The connection string without a password; it also identifies the driver's pool.</param>
        /// <param name="password">The application's provider.</param>
        public MySqlPasswordDataSource(string connectionString, Func<CancellationToken, ValueTask<string>> password)
        {
            ConnectionString = connectionString;
            var refresh = new PasswordRefresh(password);
            _password = _ => refresh.Ask();
        }

        /// <summary>The connection string, which EF Core's provider checks for the two flags it needs.</summary>
        public override string ConnectionString { get; }

        /// <summary>Creates a closed connection; the driver calls the provider only when it has to open a new physical one.</summary>
        /// <returns>The connection, owned by the caller.</returns>
        protected override DbConnection CreateDbConnection()
            => new MySqlConnection(ConnectionString) { ProvidePasswordCallback = _password };
    }
}
