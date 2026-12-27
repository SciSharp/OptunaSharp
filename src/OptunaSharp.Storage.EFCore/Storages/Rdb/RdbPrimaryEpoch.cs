using System;
using System.Data.Common;
using System.Threading;
using Microsoft.EntityFrameworkCore.Diagnostics;
using MySqlConnector;
using Npgsql;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     Pins one storage, including its cached study and trial ids, to one externally confirmed
///     leadership term. The provider must identify the actual server behind the open connection.
/// </summary>
/// <param name="resolve">Returns the elected writer's current term, or null if this connection cannot be trusted.</param>
/// <param name="fenceToken">Expected operator-managed token, held under a shared row lock through each write commit.</param>
internal sealed class RdbPrimaryEpoch(Func<DbConnection, DbTransaction?, string?>? resolve, long? fenceToken)
    : DbConnectionInterceptor
{
    private string? _epoch;
    private volatile bool _retired;

    /// <summary>A different election term or newer token was observed, even if a later route is stale.</summary>
    internal bool Retired => _retired;

    /// <summary>Validates every checkout, including a pooled connection reused after a routing change.</summary>
    /// <param name="connection">The connection about to serve this operation.</param>
    /// <param name="eventData">The EF Core connection event.</param>
    public override void ConnectionOpened(DbConnection connection, ConnectionEndEventData eventData)
        => Check(connection, null);

    /// <summary>Requires the same confirmed election term for this operation's entire lifetime.</summary>
    /// <param name="connection">The actual storage or dedicated advisory lock connection.</param>
    /// <param name="transaction">The transaction about to commit, if any.</param>
    /// <param name="publishing">Take a shared row lock for the final check in a write transaction.</param>
    /// <exception cref="InvalidOperationException">Leadership cannot be confirmed or has changed.</exception>
    internal void Check(DbConnection connection, DbTransaction? transaction, bool publishing = false)
    {
        if (_retired)
            throw new InvalidOperationException("This writer has retired. Reopen the storage and reload the study.");
        if (resolve is not null)
        {
            string? current = resolve(connection, transaction);
            if (string.IsNullOrWhiteSpace(current))
                throw new InvalidOperationException("The database connection is not confirmed as the elected primary.");
            string? original = Interlocked.CompareExchange(ref _epoch, current, null);
            if (original is not null && !StringComparer.Ordinal.Equals(original, current))
                _retired = true;
            if (_retired)
                throw new InvalidOperationException("The primary election term changed. Reopen the storage and reload the study.");
        }

        if (fenceToken is not long expected)
            return;

        // A locking read sees the current InnoDB row even under repeatable read. A normal
        // SELECT could see an old snapshot and would leave a gap before COMMIT on both engines.
        // Never keep a row lock across sampler callbacks or while waiting for an advisory lock.
        using var command = connection.CreateCommand();
        command.Transaction = transaction;
        if (command.CommandTimeout == 0 || command.CommandTimeout > OperationHeartbeat.ReplySeconds)
            command.CommandTimeout = OperationHeartbeat.ReplySeconds;
        command.CommandText = "SELECT token FROM optunasharp_write_fence WHERE fence_id = 1";
        if (publishing)
            command.CommandText += connection is MySqlConnection && connection.ServerVersion.Contains("MariaDB", StringComparison.OrdinalIgnoreCase)
                ? " LOCK IN SHARE MODE NOWAIT" : " FOR SHARE NOWAIT";
        try
        {
            object? value = command.ExecuteScalar();
            if (value is long observed && observed > expected)
                _retired = true;
            if (_retired || value is not long actual || actual != expected)
                throw new InvalidOperationException("The database writer token changed or is missing. Reopen the storage with the current token.");
        }
        catch (DbException e) when (publishing && e is PostgresException { SqlState: "55P03" or "40001" }
            or MySqlException { Number: 3572 or 1205 or 1020 })
        {
            // NOWAIT can report contention. Snapshot isolation can instead report a changed
            // row (MariaDB 1020, PostgreSQL 40001). Neither authorizes replaying the write.
            throw new InvalidOperationException("The database writer fence changed or is locked for a handoff.");
        }
    }

    /// <summary>Checks again inside the transaction after the application's own interceptors have run.</summary>
    /// <param name="authority">The same authority used on connection checkout.</param>
    internal sealed class BeforeCommit(RdbPrimaryEpoch authority) : DbTransactionInterceptor
    {
        /// <inheritdoc />
        public override InterceptionResult TransactionCommitting(DbTransaction transaction,
            TransactionEventData eventData, InterceptionResult result)
        {
            if (!result.IsSuppressed)
                authority.Check(transaction.Connection!, transaction,
                    publishing: eventData.Context is not OptunaRdbContext { ReadingSnapshot: true });
            return result;
        }
    }
}
