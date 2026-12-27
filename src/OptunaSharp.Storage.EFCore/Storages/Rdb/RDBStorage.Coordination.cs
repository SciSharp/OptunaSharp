using System;
using System.Collections.Generic;
using System.Data;
using System.Data.Common;
using System.Diagnostics;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using MySqlConnector;
using Npgsql;

namespace OptunaSharp.Storages.EFCore;

/// <summary>Coordinates study operations with other sessions on the database server.</summary>
public sealed partial class RDBStorage
{
    private const string PostgresWritable = "NOT pg_is_in_recovery() AND current_setting('transaction_read_only') = 'off'";
    private bool _changingPassword;

    // A lock owner may synchronously depend on another trial. Use the separate lock pool
    // only while a slot is available. An overflow session is short-lived and never pooled.
    // Count by database across all storages including separate proxy endpoints.
    private static readonly Dictionary<string, int> Active = new(StringComparer.Ordinal);

    /// <inheritdoc />
    internal override IStorageOperation AcquireOperation(string operation, int id, CancellationToken stop)
        => Run(ctx =>
        {
            string key = _coordinationKey!;
            int count;
            lock (Active)
                Active[key] = count = Active.GetValueOrDefault(key) + 1;
            try
            {
                var session = NewLockSession(ctx.Database.GetDbConnection(), count);
                try
                {
                    if (stop.CanBeCanceled)
                        session.OpenAsync(stop).GetAwaiter().GetResult();
                    else
                        session.Open();
                    _primaryEpoch?.Check(session, null);
                    return new DatabaseOperation(this, session, key, operation, id, stop);
                }
                catch
                {
                    session.Dispose();
                    throw;
                }
            }
            catch
            {
                Detach(key);
                throw;
            }
        });

    /// <summary>Forgets finished sessions, including those that failed during setup.</summary>
    /// <param name="key">The database identity used for local coordination.</param>
    private static void Detach(string key)
    {
        lock (Active)
        {
            if (--Active[key] == 0)
                Active.Remove(key);
        }
    }

    /// <summary>Opens locks outside the pool needed by the owner and the other trials.</summary>
    /// <param name="connection">The unopened connection with the effective driver settings.</param>
    /// <param name="count">Concurrent operations using this database, including the new owner.</param>
    /// <returns>A separate connection retaining driver callbacks, outside any ambient transaction.</returns>
    private DbConnection NewLockSession(DbConnection connection, int count)
    {
        if (connection is NpgsqlConnection pg)
        {
            var options = new NpgsqlConnectionStringBuilder(pg.ConnectionString);
            options.ApplicationName = (options.ApplicationName ?? "") + "/OptunaSharp-operations";
            options.Enlist = false;
            options.MinPoolSize = 0;
            options.Multiplexing = false;
            options.NoResetOnClose = false;
            options.KeepAlive = 0; // only a successful operation heartbeat should keep an idle lock alive
            options.Pooling &= !_changingPassword && count <= options.MaxPoolSize;
            return pg.CloneWith(options.ConnectionString);
        }
        var mysql = (MySqlConnection)connection;
        var settings = new MySqlConnectionStringBuilder(mysql.ConnectionString);
        settings["Application Name"] = settings["Application Name"] + "/OptunaSharp-operations";
        settings.AutoEnlist = false;
        settings.ConnectionReset = true;
        settings.MinimumPoolSize = 0;
        settings.Pooling &= !_changingPassword && count <= settings.MaximumPoolSize;
        return mysql.CloneWith(settings.ConnectionString);
    }

    /// <summary>
    ///     Checks the lock from the session about to commit. An earlier check on the owner connection
    ///     cannot authorize a replay after a disconnect, or a write routed to a different primary.
    /// </summary>
    /// <param name="ctx">The current write transaction's context.</param>
    /// <param name="operation">The mutation about to commit.</param>
    /// <param name="id">The trial or study id.</param>
    private void CheckPublication(OptunaRdbContext ctx, string operation, int id)
    {
        if (StudyOperationScope.Current is DatabaseOperation grant && grant.Matches(this, operation, id))
            grant.CheckLock(ctx.Database.GetDbConnection(), ctx.Database.CurrentTransaction!.GetDbTransaction());
    }

    /// <summary>Holds a database session lock across a compound operation, outside any data transaction.</summary>
    private sealed class DatabaseOperation : IStorageOperation
    {
        private readonly RDBStorage _owner;
        private readonly string _operation;
        private readonly long _sessionId;
        private readonly DbConnection _session;
        private readonly string _database;
        private readonly string _key;
        private readonly int _id;
        private readonly OperationHeartbeat _heartbeat;
        private readonly string _resetTimeout;

        /// <summary>Waits in the server's lock queue. Closing the owning session also drops its lock.</summary>
        /// <param name="owner">Storage that owns this operation.</param>
        /// <param name="session">A dedicated session, owned by the caller until construction succeeds.</param>
        /// <param name="database">The local identity registered before opening the session.</param>
        /// <param name="operation">Enqueue, tell or a waiting trial claim.</param>
        /// <param name="id">The study or trial id.</param>
        /// <param name="stop">Cancellation when a remote client disconnects.</param>
        internal DatabaseOperation(RDBStorage owner, DbConnection session, string database, string operation, int id, CancellationToken stop)
        {
            _owner = owner;
            _operation = operation;
            _session = session;
            _database = database;
            _id = id;
            // Limit idle time on this dedicated session only. A TCP connection can stay
            // established for hours after a worker or network route has disappeared.
            if (session is NpgsqlConnection pg)
            {
                // Use the physical table identity so clients sharing a schema agree even
                // when their host names or search paths differ.
                _key = operation switch
                {
                    "tell" => "'trials'::regclass::oid::int",
                    "claim" => "'trial_values'::regclass::oid::int",
                    _ => "'studies'::regclass::oid::int"
                };
                bool canExpire = pg.PostgreSqlVersion.Major >= 14;
                string setup = canExpire
                    ? FormattableString.Invariant($"SET idle_session_timeout = '{OperationHeartbeat.IdleSeconds}s'; ")
                    : "";
                _resetTimeout = canExpire ? "; RESET idle_session_timeout" : "";
                string acquire = $"SELECT pg_backend_pid() FROM pg_advisory_lock({_key}, @id)";
                if (owner._primaryEpoch is not null)
                    acquire = "SET lock_timeout = '1s'; " + acquire + "; RESET lock_timeout";
                _sessionId = WaitForLock(setup + acquire, stop);
            }
            else
            {
                _key = operation switch
                {
                    "tell" => "':tell:'",
                    "claim" => "':claim:'",
                    _ => "':enqueue:'"
                };
                string setup = FormattableString.Invariant($"SET SESSION wait_timeout = {OperationHeartbeat.IdleSeconds}; ");
                _resetTimeout = "; SET SESSION wait_timeout = DEFAULT";
                string wait = owner._primaryEpoch is null ? "30" : "1";
                string acquire = $"{setup}SELECT CASE GET_LOCK({MySqlName}, {wait}) WHEN 1 THEN CONNECTION_ID() WHEN 0 THEN 0 END";
                _sessionId = WaitForLock(acquire, stop);
            }
            try
            {
                // Advisory locks can be granted on a read-only replica. Check after
                // the wait and before the caller is allowed to run its sampler.
                using var command = session.CreateCommand();
                command.CommandText = CheckSession;
                object? current = command.ExecuteScalar();
                if (current is null or DBNull)
                {
                    if (session is MySqlConnection mysql)
                        MySqlConnection.ClearPool(mysql);
                    else
                        NpgsqlConnection.ClearPool((NpgsqlConnection)session);
                    throw new ReadOnlyPrimaryException();
                }
                EnsureSameSession(current);
                _owner._primaryEpoch?.Check(session, null);
                _heartbeat = new OperationHeartbeat(Renew);
            }
            catch
            {
                ReleaseLock();
                throw;
            }
        }

        /// <summary>
        ///     Take the id from the lock statement itself. A proxy can assign a different client id.
        ///     Guarded workers recheck authority between bounded waits in the native queue.
        /// </summary>
        /// <param name="sql">The lock attempt on the dedicated session.</param>
        /// <param name="stop">Cancellation of the waiting operation.</param>
        /// <returns>The physical session id returned by the grant.</returns>
        /// <exception cref="TimeoutException">The total lock wait budget expired.</exception>
        private long WaitForLock(string sql, CancellationToken stop)
        {
            using var command = _session.CreateCommand();
            command.CommandText = sql;
            AddParam(command, "@id", _id);
            int seconds = command.CommandTimeout;
            if (_session is MySqlConnection && (seconds == 0 || seconds > 30))
                seconds = 30;
            var authority = _owner._primaryEpoch;
            long start = authority is null ? 0 : Stopwatch.GetTimestamp();
            while (true)
            {
                stop.ThrowIfCancellationRequested();
                try
                {
                    object? result = stop.CanBeCanceled
                        ? command.ExecuteScalarAsync(stop).GetAwaiter().GetResult()
                        : command.ExecuteScalar();
                    if (result is null or DBNull)
                        throw new TimeoutException("The database did not grant the study operation lock.");
                    long id = Convert.ToInt64(result, CultureInfo.InvariantCulture);
                    if (id > 0)
                        return id;
                    if (authority is null)
                        throw new TimeoutException("MySQL did not grant the study operation lock.");
                }
                catch (PostgresException e) when (authority is not null && e.SqlState == "55P03")
                {
                    // The PostgreSQL lock timeout plays the same role as GET_LOCK returning zero.
                }

                stop.ThrowIfCancellationRequested();
                authority.Check(_session, null);
                if (seconds > 0 && Stopwatch.GetElapsedTime(start).TotalSeconds >= seconds)
                    throw new TimeoutException("Timed out waiting for the study operation lock.");
            }
        }

        /// <summary>Returns a null id when the route is read-only.</summary>
        private string CheckSession => $"SELECT CASE WHEN {Writable} THEN " +
            (_session is NpgsqlConnection ? "pg_backend_pid()" : "CONNECTION_ID()") + " END";

        /// <summary>Rejects a proxy that reassigned its backend during the operation.</summary>
        /// <param name="current">The server id observed on the dedicated lock connection.</param>
        /// <exception cref="InvalidOperationException">The connection no longer represents the owner.</exception>
        private void EnsureSameSession(object current)
        {
            if (Convert.ToInt64(current, CultureInfo.InvariantCulture) != _sessionId)
                throw new InvalidOperationException("The database session holding the study operation lock changed.");
        }

        /// <summary>Checks the server role without changing any study data.</summary>
        private string Writable => _session is NpgsqlConnection
            ? PostgresWritable
            : "@@GLOBAL.read_only = 0";

        /// <summary>Refreshes only the connection holding the advisory lock, without opening a transaction.</summary>
        /// <param name="stop">Deadline for hearing back from the server.</param>
        /// <returns>Completion of one session round trip.</returns>
        private async Task Renew(CancellationToken stop)
        {
            using var command = _session.CreateCommand();
            command.CommandText = CheckSession;
            command.CommandTimeout = OperationHeartbeat.ReplySeconds;
            object? current = await command.ExecuteScalarAsync(stop).ConfigureAwait(false);
            if (current is null or DBNull)
                throw new ReadOnlyPrimaryException();
            EnsureSameSession(current);
            try
            {
                _owner._primaryEpoch?.Check(_session, null);
            }
            catch (InvalidOperationException) when (_owner._primaryEpoch is { Retired: true })
            {
                // Renewal, Verify and Dispose are serialized by OperationHeartbeat. A confirmed
                // successor can proceed even if this worker never returns from the sampler.
                using (_session)
                    ReleaseLock();
                throw;
            }
        }

        /// <summary>The database name and operation form a bounded name in MySQL's server-wide namespace.</summary>
        private string MySqlName => $"CONCAT('optuna:', SHA2(CONCAT(DATABASE(), {_key}, @id), 224))";

        /// <inheritdoc />
        public void Verify() => _heartbeat.Check(() => CheckLock(_session, null));

        /// <summary>Distinguishes this write from unrelated storage calls nested in a sampler.</summary>
        /// <param name="storage">The backend about to write.</param>
        /// <param name="operation">The mutation about to commit.</param>
        /// <param name="id">The trial or study id.</param>
        /// <returns>Whether this lock protects the write.</returns>
        internal bool Matches(RDBStorage storage, string operation, int id)
            => _owner == storage && _operation == operation && _id == id;

        /// <summary>Confirms that the original session still holds the specific lock on this server.</summary>
        /// <param name="connection">The owner or the connection making the write.</param>
        /// <param name="transaction">The transaction about to commit, when checking a write.</param>
        /// <exception cref="InvalidOperationException">The lock is no longer held.</exception>
        internal void CheckLock(DbConnection connection, DbTransaction? transaction)
        {
            _owner._primaryEpoch?.Check(connection, transaction);
            using var command = connection.CreateCommand();
            command.Transaction = transaction;
            if (command.CommandTimeout == 0 || command.CommandTimeout > OperationHeartbeat.ReplySeconds)
                command.CommandTimeout = OperationHeartbeat.ReplySeconds;
            command.CommandText = connection is NpgsqlConnection
                ? $"SELECT {Writable} AND EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND pid = @owner " +
                    $"AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) " +
                    $"AND classid = ({_key})::oid AND objid = @id::oid AND objsubid = 2 AND granted)"
                : $"SELECT {Writable} AND IS_USED_LOCK({MySqlName}) = @owner";
            if (transaction is null)
                command.CommandText += connection is NpgsqlConnection
                    ? " AND pg_backend_pid() = @owner" : " AND CONNECTION_ID() = @owner";
            AddParam(command, "@id", _id);
            AddParam(command, "@owner", _sessionId);
            object? result = command.ExecuteScalar();
            if (result is null or DBNull || !Convert.ToBoolean(result, CultureInfo.InvariantCulture))
                throw new InvalidOperationException("The database session lost its study operation lock.");
        }

        /// <summary>Releases a granted lock even when the role check failed after acquisition.</summary>
        private void ReleaseLock()
        {
            if (_session.State != ConnectionState.Open)
                return;
            using var command = _session.CreateCommand();
            if (command.CommandTimeout == 0 || command.CommandTimeout > OperationHeartbeat.ReplySeconds)
                command.CommandTimeout = OperationHeartbeat.ReplySeconds;
            command.CommandText = _session is NpgsqlConnection
                ? $"SELECT CASE WHEN pg_backend_pid() = @owner THEN pg_advisory_unlock({_key}, @id) END{_resetTimeout}"
                : $"SELECT CASE WHEN CONNECTION_ID() = @owner THEN RELEASE_LOCK({MySqlName}) END{_resetTimeout}";
            AddParam(command, "@id", _id);
            AddParam(command, "@owner", _sessionId);
            command.ExecuteScalar();
        }

        /// <inheritdoc />
        public void Dispose()
        {
            try
            {
                _heartbeat.Dispose();
                using (_session)
                    ReleaseLock();
            }
            finally { Detach(_database); }
        }
    }
}
