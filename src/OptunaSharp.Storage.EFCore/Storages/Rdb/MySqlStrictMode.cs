using System;
using System.Data.Common;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore.Diagnostics;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     Makes a MySQL server refuse a value that does not fit its column instead of storing the part that fits, whatever the
///     server's own setting is. Without it one user attribute above 65,535 bytes leaves half a JSON text in the database, and
///     from then on no worker, in .NET or Python, can load the study.
/// </summary>
/// <remarks>
///     <para>
///         MySQL has been strict by default since 5.7, but Amazon Aurora MySQL 3 starts with an empty <c>sql_mode</c>, and many
///         older parameter groups switch it off. The storage's first connection asks once; on a strict server that is all it
///         costs. Otherwise the mode is set each time a connection is opened, one short statement per operation, because the
///         driver resets a pooled connection's settings when it hands it out.
///     </para>
///     <para>
///         [Misaligned] Python Optuna takes the server's setting as it is and loses the study in the same way.
///         <see cref="EFCoreRdbOptions.EnforceStrictMode" /> switches this off.
///     </para>
/// </remarks>
internal sealed class MySqlStrictMode : DbConnectionInterceptor
{
    // CONCAT_WS leaves an empty mode out, which CONCAT would turn into a leading comma that the server refuses.
    private const string Enforce =
        "SET SESSION sql_mode = CONCAT_WS(',', NULLIF(@@SESSION.sql_mode, ''), 'STRICT_TRANS_TABLES')";

    // null until the first connection has asked. Two threads may ask at once, and both get the same answer.
    private volatile object? _serverIsStrict;

    /// <summary>Asks the server for its mode once, and sets the strict one on each connection that needs it.</summary>
    /// <param name="connection">The connection EF Core has just opened, or taken from the pool.</param>
    /// <param name="eventData">EF Core's description of the event; not needed.</param>
    /// <exception cref="DbException">The connection broke meanwhile; EF Core reports it like a failure to open it.</exception>
    public override void ConnectionOpened(DbConnection connection, ConnectionEndEventData eventData)
    {
        if (_serverIsStrict is not bool strict)
        {
            using DbCommand ask = connection.CreateCommand();
            ask.CommandText = "SELECT @@SESSION.sql_mode";
            string mode = Convert.ToString(ask.ExecuteScalar(), CultureInfo.InvariantCulture) ?? "";
            strict = IsStrict(mode);
            _serverIsStrict = strict;
        }
        if (strict)
            return;
        using DbCommand set = connection.CreateCommand();
        set.CommandText = Enforce;
        set.ExecuteNonQuery();
    }

    /// <summary>
    ///     The same for a connection opened asynchronously. The storage opens none that way; without this override a future
    ///     asynchronous path would lose the protection without anybody noticing.
    /// </summary>
    /// <param name="connection">The opened connection.</param>
    /// <param name="eventData">EF Core's description of the event; not needed.</param>
    /// <param name="cancellationToken">Not needed: the statements are short, and a connection without the mode must not be used.</param>
    /// <returns>A completed task.</returns>
    /// <exception cref="DbException">The connection broke meanwhile.</exception>
    public override Task ConnectionOpenedAsync(
        DbConnection connection, ConnectionEndEventData eventData, CancellationToken cancellationToken = default)
    {
        ConnectionOpened(connection, eventData);
        return Task.CompletedTask;
    }

    /// <summary>
    ///     Whether a mode makes the server refuse a value that is too long for an InnoDB column: either of the two strict modes
    ///     does, and <c>TRADITIONAL</c> contains them.
    /// </summary>
    /// <param name="mode">The server's comma-separated <c>sql_mode</c>.</param>
    /// <returns><c>true</c> when nothing has to be set.</returns>
    internal static bool IsStrict(string mode)
        => mode.Contains("STRICT_TRANS_TABLES", StringComparison.OrdinalIgnoreCase)
           || mode.Contains("STRICT_ALL_TABLES", StringComparison.OrdinalIgnoreCase)
           || mode.Contains("TRADITIONAL", StringComparison.OrdinalIgnoreCase);
}
