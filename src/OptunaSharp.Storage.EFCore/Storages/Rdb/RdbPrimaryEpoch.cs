using System;
using System.Data.Common;
using System.Threading;
using Microsoft.EntityFrameworkCore.Diagnostics;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     Pins one storage, including its cached study and trial ids, to one externally confirmed
///     leadership term. The provider must identify the actual server behind the open connection.
/// </summary>
/// <param name="resolve">Returns the elected writer's current term, or null if this connection cannot be trusted.</param>
internal sealed class RdbPrimaryEpoch(Func<DbConnection, DbTransaction?, string?> resolve) : DbConnectionInterceptor
{
    private string? _epoch;

    /// <summary>Validates every checkout, including a pooled connection reused after a routing change.</summary>
    /// <param name="connection">The connection about to serve this operation.</param>
    /// <param name="eventData">The EF Core connection event.</param>
    public override void ConnectionOpened(DbConnection connection, ConnectionEndEventData eventData)
        => Check(connection, null);

    /// <summary>Requires the same confirmed election term for this operation's entire lifetime.</summary>
    /// <param name="connection">The actual storage or dedicated advisory lock connection.</param>
    /// <param name="transaction">The transaction about to commit, if any.</param>
    /// <exception cref="InvalidOperationException">Leadership cannot be confirmed or has changed.</exception>
    internal void Check(DbConnection connection, DbTransaction? transaction)
    {
        string? current = resolve(connection, transaction);
        if (string.IsNullOrWhiteSpace(current))
            throw new InvalidOperationException("The database connection is not confirmed as the elected primary.");
        string? original = Interlocked.CompareExchange(ref _epoch, current, null);
        if (original is not null && !StringComparer.Ordinal.Equals(original, current))
            throw new InvalidOperationException("The primary election term changed. Reopen the storage and reload the study.");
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
                authority.Check(transaction.Connection!, transaction);
            return result;
        }
    }
}
