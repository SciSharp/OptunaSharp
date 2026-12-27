using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Microsoft.EntityFrameworkCore;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     The provider-specific DDL that creates Optuna's RDB schema, reproducing what SQLAlchemy's
///     <c>metadata.create_all</c> emits for PostgreSQL and MySQL <em>verbatim</em> (verified against
///     the dialect compiler for Optuna 5.0.0.dev): native <c>ENUM</c> types + <c>SERIAL</c> +
///     <c>TIMESTAMP WITHOUT TIME ZONE</c> on PostgreSQL; inline <c>ENUM(...)</c> + <c>AUTO_INCREMENT</c>
///     + <c>DATETIME</c> on MySQL; <c>FLOAT(53)</c>, <c>VARCHAR(512/256)</c>, <c>TEXT</c> on both.
///
///     <para>Only the statements of tables that are missing are sent, so opening a database created by
///     Python Optuna (or by an earlier OptunaSharp run) changes nothing in it and needs no right to
///     create anything, which is what lets the same PostgreSQL/MySQL database be used from both languages
///     and by a role that may only read and write rows. The statements themselves are idempotent —
///     <c>CREATE TABLE IF NOT EXISTS</c> (and, on PostgreSQL, <c>CREATE TYPE</c> guarded by a <c>DO</c>
///     block plus <c>CREATE INDEX IF NOT EXISTS</c>) — for two storages that open a new database at once.
///     MySQL inlines the two indexes into their <c>CREATE TABLE</c> (MySQL has no
///     <c>CREATE INDEX IF NOT EXISTS</c>).</para>
/// </summary>
internal static class RdbSchema
{
    /// <summary>
    ///     Takes the transaction-scoped advisory lock under which PostgreSQL schema creation runs. The key is an arbitrary
    ///     constant, 0x6F7074756E612D73 (the ASCII of "optuna-s"), written out in decimal so the statement is a constant;
    ///     another application using the same key on the same database only makes the two wait for each other briefly.
    /// </summary>
    private const string PostgreSqlSchemaLockSql = "SELECT pg_advisory_xact_lock(8030046183313452403)";

    /// <summary>One server lock per database, within MySQL's limit of 64 characters.</summary>
    private const string MySqlSchemaLockName = "CONCAT('optuna:', SHA2(DATABASE(), 224))";

    /// <summary>
    ///     Creates Optuna's tables that the context's database does not have yet. With all of them in place it only looks, so a
    ///     worker's role needs no right to create anything once an administrator, a migration job or the first worker has
    ///     created the schema.
    /// </summary>
    /// <param name="ctx">The operation-scoped EF Core context; the caller owns its lifetime and transaction.</param>
    /// <param name="provider">The relational database dialect whose connection and SQL rules apply.</param>
    /// <exception cref="System.Data.Common.DbException">
    ///     Tables are missing and the role may not create them (PostgreSQL 42501, MySQL 1142), or the server is not available.
    /// </exception>
    /// <remarks>
    ///     <para>
    ///         Port of SQLAlchemy's <c>create_all</c>, which asks for each table first (<c>checkfirst</c>). Both servers check
    ///         the right to create before they look at <c>IF NOT EXISTS</c>, so sending the statements anyway fails for a role
    ///         with least privileges, for a read-only role and on a replica, although there is nothing to create.
    ///     </para>
    ///     <para>
    ///         [Misaligned] Storages opening a fresh PostgreSQL database at once, as a fleet of workers starting together
    ///         does, used to race: each statement's "if not exists" check passed in several sessions, and all but one then
    ///         failed with <c>23505 duplicate key value violates unique constraint "pg_type_typname_nsp_index"</c>.
    ///         Optuna 5.0 fails the same way (15 of 16 storages opening one fresh database; on MySQL its
    ///         <c>create_all</c> also fails 15 of 16 with "Table 'studies' already exists"). On PostgreSQL the DDL now runs
    ///         in one transaction holding an advisory lock, and DDL is transactional there, so a later session waits, then
    ///         finds every type and table in place. MySQL commits DDL implicitly. A session lock spans the entire
    ///         sequence so concurrent workers cannot race to install a parent table and its foreign keys.
    ///     </para>
    /// </remarks>
    internal static void EnsureCreated(OptunaRdbContext ctx, RdbProvider provider)
    {
        HashSet<string> missing = MissingTables(ctx, provider);
        if (missing.Count == 0)
            return;
        if (provider != RdbProvider.PostgreSql)
        {
            ctx.Database.CreateExecutionStrategy().Execute(() => CreateMySqlSchema(ctx));
            return;
        }

        // Under the context's execution strategy, so a storage configured with EnableRetryOnFailure may start this
        // transaction (a retrying strategy refuses user transactions begun outside it) and retries it whole.
        ctx.Database.CreateExecutionStrategy().Execute(() =>
        {
            using var tx = ctx.Database.BeginTransaction();
            ctx.Database.ExecuteSqlRaw(PostgreSqlSchemaLockSql);
            // Asked again under the lock: whoever held it before may have created everything.
            Create(ctx, PostgreSql, MissingTables(ctx, provider));
            tx.Commit();
        });
    }

    /// <summary>Holds the MySQL schema lock on one physical connection across the DDL commits.</summary>
    /// <param name="ctx">The context for this attempt at initializing a database.</param>
    /// <exception cref="TimeoutException">The server did not grant the schema lock.</exception>
    private static void CreateMySqlSchema(OptunaRdbContext ctx)
    {
        ctx.Database.OpenConnection();
        try
        {
            using var command = ctx.Database.GetDbConnection().CreateCommand();
            command.CommandTimeout = ctx.Database.GetCommandTimeout() ?? command.CommandTimeout;
            int seconds = command.CommandTimeout == 0 ? int.MaxValue : command.CommandTimeout;
            command.CommandText = string.Create(CultureInfo.InvariantCulture,
                $"SELECT GET_LOCK({MySqlSchemaLockName}, {seconds})");
            var acquired = command.ExecuteScalar();
            if (acquired is null or DBNull || Convert.ToInt32(acquired, CultureInfo.InvariantCulture) != 1)
                throw new TimeoutException("MySQL did not grant the Optuna schema lock.");
            try
            {
                Create(ctx, MySql, MissingTables(ctx, RdbProvider.MySql));
            }
            finally
            {
                // Even a failed DDL statement must release the lock before returning a pooled session.
                command.CommandText = $"SELECT RELEASE_LOCK({MySqlSchemaLockName})";
                command.ExecuteScalar();
            }
        }
        finally
        {
            ctx.Database.CloseConnection();
        }
    }

    /// <summary>Asks which of Optuna's tables a session does not see, the way SQLAlchemy looks for them.</summary>
    /// <param name="ctx">The context whose connection asks.</param>
    /// <param name="provider">PostgreSQL finds a table through the session's search path, MySQL in the connection's database.</param>
    /// <returns>The missing tables' names; empty when the schema is complete.</returns>
    /// <remarks>
    ///     On PostgreSQL the question goes to <c>pg_class</c>, as SQLAlchemy's does. The shorter <c>to_regclass(name)</c> answers
    ///     from the session's own cache, which is only refreshed when a statement touches a table: asked again under the lock,
    ///     it still said "missing" for tables that another session had committed meanwhile.
    /// </remarks>
    /// <exception cref="System.Data.Common.DbException">The server is not available.</exception>
    private static HashSet<string> MissingTables(OptunaRdbContext ctx, RdbProvider provider)
    {
        bool postgres = provider == RdbProvider.PostgreSql;
        var missing = (postgres ? PostgreSql : MySql).Select(s => s.Table).OfType<string>().ToHashSet();
        // The names are constants of this file, so they can stand in the text. EF Core reads a scalar from a column "Value".
        string names = string.Join(',', missing.Select(name => "'" + name + "'"));
        missing.ExceptWith(ctx.Database.SqlQueryRaw<string>(postgres
            ? $"SELECT c.relname::text AS \"Value\" FROM pg_catalog.pg_class c WHERE c.relname IN ({names}) " +
              "AND c.relkind IN ('r', 'p', 'f', 'v', 'm') AND pg_catalog.pg_table_is_visible(c.oid)"
            : $"SELECT TABLE_NAME AS `Value` FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME IN ({names})"));
        return missing;
    }

    /// <summary>Sends the statements of the missing tables, in the order that their foreign keys need.</summary>
    /// <param name="ctx">The context whose connection sends them, inside a transaction where DDL can have one.</param>
    /// <param name="statements">The dialect's statements; one without a table is a type, created when any table is missing.</param>
    /// <param name="missing">The tables to create.</param>
    /// <exception cref="System.Data.Common.DbException">The role may not create them, or the server is not available.</exception>
    private static void Create(
        OptunaRdbContext ctx, IReadOnlyList<(string? Table, string Sql)> statements, HashSet<string> missing)
    {
        if (missing.Count == 0)
            return;
        foreach (var (table, sql) in statements)
            if (table is null || missing.Contains(table))
                ctx.Database.ExecuteSqlRaw(sql);
    }

    // ------------------------------------------------------------------ PostgreSQL

    // Each statement with the table it belongs to; the enum types come first and belong to none.
    private static readonly IReadOnlyList<(string? Table, string Sql)> PostgreSql = new (string?, string)[]
    {
        // Native ENUM types (SQLAlchemy Enum(PyEnum) → a type named after the lowercased class). No
        // CREATE TYPE IF NOT EXISTS in PostgreSQL, so each is guarded by a catalog check.
        (null, EnumType("studydirection", "'NOT_SET','MINIMIZE','MAXIMIZE'")),
        (null, EnumType("trialstate", "'RUNNING','COMPLETE','PRUNED','FAIL','WAITING'")),
        (null, EnumType("trialvaluetype", "'FINITE','INF_POS','INF_NEG'")),
        (null, EnumType("trialintermediatevaluetype", "'FINITE','INF_POS','INF_NEG','NAN'")),

        ("studies", """
        CREATE TABLE IF NOT EXISTS studies (
            study_id SERIAL NOT NULL,
            study_name VARCHAR(512) NOT NULL,
            PRIMARY KEY (study_id)
        )
        """),
        ("studies", "CREATE UNIQUE INDEX IF NOT EXISTS ix_studies_study_name ON studies (study_name)"),

        ("version_info", """
        CREATE TABLE IF NOT EXISTS version_info (
            version_info_id INTEGER NOT NULL,
            schema_version INTEGER,
            library_version VARCHAR(256),
            PRIMARY KEY (version_info_id),
            CHECK (version_info_id=1)
        )
        """),

        ("alembic_version", """
        CREATE TABLE IF NOT EXISTS alembic_version (
            version_num VARCHAR(32) NOT NULL,
            CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
        )
        """),

        ("study_directions", """
        CREATE TABLE IF NOT EXISTS study_directions (
            study_direction_id SERIAL NOT NULL,
            direction studydirection NOT NULL,
            study_id INTEGER NOT NULL,
            objective INTEGER NOT NULL,
            PRIMARY KEY (study_direction_id),
            UNIQUE (study_id, objective),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("study_user_attributes", """
        CREATE TABLE IF NOT EXISTS study_user_attributes (
            study_user_attribute_id SERIAL NOT NULL,
            study_id INTEGER,
            "key" VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (study_user_attribute_id),
            UNIQUE (study_id, "key"),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("study_system_attributes", """
        CREATE TABLE IF NOT EXISTS study_system_attributes (
            study_system_attribute_id SERIAL NOT NULL,
            study_id INTEGER,
            "key" VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (study_system_attribute_id),
            UNIQUE (study_id, "key"),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("trials", """
        CREATE TABLE IF NOT EXISTS trials (
            trial_id SERIAL NOT NULL,
            number INTEGER,
            study_id INTEGER,
            state trialstate NOT NULL,
            datetime_start TIMESTAMP WITHOUT TIME ZONE,
            datetime_complete TIMESTAMP WITHOUT TIME ZONE,
            PRIMARY KEY (trial_id),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),
        ("trials", "CREATE INDEX IF NOT EXISTS ix_trials_study_id ON trials (study_id)"),

        ("trial_user_attributes", """
        CREATE TABLE IF NOT EXISTS trial_user_attributes (
            trial_user_attribute_id SERIAL NOT NULL,
            trial_id INTEGER,
            "key" VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (trial_user_attribute_id),
            UNIQUE (trial_id, "key"),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_system_attributes", """
        CREATE TABLE IF NOT EXISTS trial_system_attributes (
            trial_system_attribute_id SERIAL NOT NULL,
            trial_id INTEGER,
            "key" VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (trial_system_attribute_id),
            UNIQUE (trial_id, "key"),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_params", """
        CREATE TABLE IF NOT EXISTS trial_params (
            param_id SERIAL NOT NULL,
            trial_id INTEGER,
            param_name VARCHAR(512),
            param_value FLOAT(53),
            distribution_json TEXT,
            PRIMARY KEY (param_id),
            UNIQUE (trial_id, param_name),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_values", """
        CREATE TABLE IF NOT EXISTS trial_values (
            trial_value_id SERIAL NOT NULL,
            trial_id INTEGER NOT NULL,
            objective INTEGER NOT NULL,
            value FLOAT(53),
            value_type trialvaluetype NOT NULL,
            PRIMARY KEY (trial_value_id),
            UNIQUE (trial_id, objective),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_intermediate_values", """
        CREATE TABLE IF NOT EXISTS trial_intermediate_values (
            trial_intermediate_value_id SERIAL NOT NULL,
            trial_id INTEGER NOT NULL,
            step INTEGER NOT NULL,
            intermediate_value FLOAT(53),
            intermediate_value_type trialintermediatevaluetype NOT NULL,
            PRIMARY KEY (trial_intermediate_value_id),
            UNIQUE (trial_id, step),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_heartbeats", """
        CREATE TABLE IF NOT EXISTS trial_heartbeats (
            trial_heartbeat_id SERIAL NOT NULL,
            trial_id INTEGER NOT NULL,
            heartbeat TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (trial_heartbeat_id),
            UNIQUE (trial_id),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),
    };

    /// <summary>Builds PostgreSQL DDL that creates an enum type only when the session does not see one of that name.</summary>
    /// <param name="name">The identifier used by the provider or schema operation.</param>
    /// <param name="labels">The SQL enum labels included in the type declaration.</param>
    /// <returns>The PostgreSQL enum-creation statement.</returns>
    /// <remarks>
    ///     Only a type that is visible counts, because that is where <c>CREATE TABLE</c> will look, in the session's search path.
    ///     Without that condition the type of another team's schema in the same database is found, and the tables then have
    ///     none. <c>to_regtype(name)</c> would be shorter, and wrong for the reason given at <see cref="MissingTables" />.
    /// </remarks>
    private static string EnumType(string name, string labels) =>
        $"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_type WHERE typname = '{name}' AND pg_catalog.pg_type_is_visible(oid)) " +
        $"THEN CREATE TYPE {name} AS ENUM ({labels}); END IF; END $$;";

    // ------------------------------------------------------------------ MySQL

    private static readonly IReadOnlyList<(string? Table, string Sql)> MySql = new (string?, string)[]
    {
        // Indexes are inlined into CREATE TABLE (MySQL has no CREATE INDEX IF NOT EXISTS), which
        // produces the same named indexes SQLAlchemy creates separately (ix_studies_study_name,
        // ix_trials_study_id). Enum columns are inline ENUM('NAME',...) storing the member name.
        ("studies", """
        CREATE TABLE IF NOT EXISTS studies (
            study_id INTEGER NOT NULL AUTO_INCREMENT,
            study_name VARCHAR(512) NOT NULL,
            PRIMARY KEY (study_id),
            UNIQUE KEY ix_studies_study_name (study_name)
        )
        """),

        ("version_info", """
        CREATE TABLE IF NOT EXISTS version_info (
            version_info_id INTEGER NOT NULL,
            schema_version INTEGER,
            library_version VARCHAR(256),
            PRIMARY KEY (version_info_id),
            CHECK (version_info_id=1)
        )
        """),

        ("alembic_version", """
        CREATE TABLE IF NOT EXISTS alembic_version (
            version_num VARCHAR(32) NOT NULL,
            CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
        )
        """),

        ("study_directions", """
        CREATE TABLE IF NOT EXISTS study_directions (
            study_direction_id INTEGER NOT NULL AUTO_INCREMENT,
            direction ENUM('NOT_SET','MINIMIZE','MAXIMIZE') NOT NULL,
            study_id INTEGER NOT NULL,
            objective INTEGER NOT NULL,
            PRIMARY KEY (study_direction_id),
            UNIQUE (study_id, objective),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("study_user_attributes", """
        CREATE TABLE IF NOT EXISTS study_user_attributes (
            study_user_attribute_id INTEGER NOT NULL AUTO_INCREMENT,
            study_id INTEGER,
            `key` VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (study_user_attribute_id),
            UNIQUE (study_id, `key`),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("study_system_attributes", """
        CREATE TABLE IF NOT EXISTS study_system_attributes (
            study_system_attribute_id INTEGER NOT NULL AUTO_INCREMENT,
            study_id INTEGER,
            `key` VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (study_system_attribute_id),
            UNIQUE (study_id, `key`),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("trials", """
        CREATE TABLE IF NOT EXISTS trials (
            trial_id INTEGER NOT NULL AUTO_INCREMENT,
            number INTEGER,
            study_id INTEGER,
            state ENUM('RUNNING','COMPLETE','PRUNED','FAIL','WAITING') NOT NULL,
            datetime_start DATETIME,
            datetime_complete DATETIME,
            PRIMARY KEY (trial_id),
            KEY ix_trials_study_id (study_id),
            FOREIGN KEY(study_id) REFERENCES studies (study_id)
        )
        """),

        ("trial_user_attributes", """
        CREATE TABLE IF NOT EXISTS trial_user_attributes (
            trial_user_attribute_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER,
            `key` VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (trial_user_attribute_id),
            UNIQUE (trial_id, `key`),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_system_attributes", """
        CREATE TABLE IF NOT EXISTS trial_system_attributes (
            trial_system_attribute_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER,
            `key` VARCHAR(512),
            value_json TEXT,
            PRIMARY KEY (trial_system_attribute_id),
            UNIQUE (trial_id, `key`),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_params", """
        CREATE TABLE IF NOT EXISTS trial_params (
            param_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER,
            param_name VARCHAR(512),
            param_value FLOAT(53),
            distribution_json TEXT,
            PRIMARY KEY (param_id),
            UNIQUE (trial_id, param_name),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_values", """
        CREATE TABLE IF NOT EXISTS trial_values (
            trial_value_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER NOT NULL,
            objective INTEGER NOT NULL,
            value FLOAT(53),
            value_type ENUM('FINITE','INF_POS','INF_NEG') NOT NULL,
            PRIMARY KEY (trial_value_id),
            UNIQUE (trial_id, objective),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_intermediate_values", """
        CREATE TABLE IF NOT EXISTS trial_intermediate_values (
            trial_intermediate_value_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER NOT NULL,
            step INTEGER NOT NULL,
            intermediate_value FLOAT(53),
            intermediate_value_type ENUM('FINITE','INF_POS','INF_NEG','NAN') NOT NULL,
            PRIMARY KEY (trial_intermediate_value_id),
            UNIQUE (trial_id, step),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),

        ("trial_heartbeats", """
        CREATE TABLE IF NOT EXISTS trial_heartbeats (
            trial_heartbeat_id INTEGER NOT NULL AUTO_INCREMENT,
            trial_id INTEGER NOT NULL,
            heartbeat DATETIME NOT NULL,
            PRIMARY KEY (trial_heartbeat_id),
            UNIQUE (trial_id),
            FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
        )
        """),
    };
}
