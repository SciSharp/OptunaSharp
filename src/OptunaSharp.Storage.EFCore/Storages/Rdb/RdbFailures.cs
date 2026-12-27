using System;
using System.Data.Common;
using System.IO;
using System.Net.Sockets;
using Microsoft.EntityFrameworkCore;
using MySqlConnector;
using Npgsql;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.EFCore;

/// <summary>
///     Tells the errors of PostgreSQL and MySQL apart: a mistake in a statement or its data, two workers in each other's way, and a
///     server that is away. Every method reads the whole chain of inner exceptions, because EF Core wraps what the drivers throw,
///     more than once when the application has switched on EF Core's own retries.
/// </summary>
internal static class RdbFailures
{
    /// <summary>Decides what a failed operation means for <see cref="OutageWatch" />.</summary>
    /// <param name="failure">The failure, as EF Core or the driver threw it.</param>
    /// <param name="hasWritten">
    ///     Whether this storage has written to its server before. Only then is "read-only" the sign of a failover, in which the old
    ///     primary refuses writes until the address points to the new one; a storage that never wrote is more likely connected to a
    ///     replica by mistake, and waiting would only delay that message.
    /// </param>
    /// <param name="changingPassword">
    ///     Whether the password comes from the application each time a connection is opened. A refused password then may be a
    ///     rotation that is under way, and the next one may fit; a fixed password that is refused stays refused.
    /// </param>
    /// <returns><see cref="StorageFailure.Permanent" /> for everything that is not recognized.</returns>
    /// <remarks>
    ///     The drivers' own <c>IsTransient</c> is the base, and not enough: MySqlConnector does not count a connection that breaks
    ///     during a statement or a commit, nor a server that is shutting down, and neither driver counts a primary that has become
    ///     read-only.
    /// </remarks>
    internal static StorageFailure Classify(Exception failure, bool hasWritten, bool changingPassword)
    {
        for (Exception? e = failure; e is not null; e = e.InnerException)
        {
            switch (e)
            {
                case ReadOnlyPrimaryException:
                    return hasWritten ? StorageFailure.Outage : StorageFailure.Permanent;

                case PostgresException postgres:
                    return Classify(postgres, hasWritten, changingPassword);

                case NpgsqlException { IsTransient: true }:
                    return StorageFailure.Outage; // the network, a time limit, an exhausted connection pool

                case NpgsqlException { InnerException: AggregateException hosts }:
                    // Several hosts, none of which would do, each for its own reason: one that is only away is worth waiting for.
                    foreach (Exception host in hosts.InnerExceptions)
                        if (Classify(host, hasWritten, changingPassword) == StorageFailure.Outage)
                            return StorageFailure.Outage;
                    return StorageFailure.Permanent;

                case NpgsqlException { InnerException: null }
                    when e.Message.StartsWith("No suitable host was found", StringComparison.Ordinal):
                    return StorageFailure.Outage; // hosts that answer, but none is a primary at the moment

                case NpgsqlException when changingPassword && e.Message.Contains("password provider", StringComparison.Ordinal):
                    return StorageFailure.Outage; // the service that hands out the passwords has an outage of its own

                case MySqlException mySql:
                    return Classify(mySql, hasWritten, changingPassword);

                case InvalidOperationException when e.Message.StartsWith("Connection must be Open", StringComparison.Ordinal):
                    return StorageFailure.Outage; // MySqlConnector, for the next statement on a connection that broke in the last one
            }
        }
        return StorageFailure.Permanent;
    }

    /// <summary>Identifies a demoted server even when EF Core wrapped the driver's refusal.</summary>
    /// <param name="failure">One failed operation.</param>
    /// <returns>Whether the server specifically refused writes because it is read-only.</returns>
    internal static bool IsReadOnly(Exception failure)
    {
        for (Exception? error = failure; error is not null; error = error.InnerException)
            if (error is PostgresException { SqlState: "25006" } or MySqlException { Number: 1290 or 1792 or 1836 })
                return true;
        return false;
    }

    /// <summary>The meaning of an error that a PostgreSQL server, or a pooler in front of it, reported.</summary>
    /// <param name="e">The server's error.</param>
    /// <param name="hasWritten">Whether this storage has written before.</param>
    /// <param name="changingPassword">Whether the password may change.</param>
    /// <returns>The meaning.</returns>
    private static StorageFailure Classify(PostgresException e, bool hasWritten, bool changingPassword) => e.SqlState switch
    {
        // A serialization failure (also a replica's conflict with recovery), a deadlock, a lock that was not free in time.
        "40001" or "40P01" or "55P03" => StorageFailure.Conflict,
        // The server is shutting down, was shut down, is starting or recovering, or closed a session that was idle too long.
        "57P01" or "57P02" or "57P03" or "57P05" => StorageFailure.Outage,
        "25006" => hasWritten ? StorageFailure.Outage : StorageFailure.Permanent, // read_only_sql_transaction
        "28P01" or "28000" => changingPassword ? StorageFailure.Outage : StorageFailure.Permanent, // the login was refused
        // Class 08 is the connection. PgBouncer reports everything that goes wrong between it and the server with 08P01.
        _ when e.SqlState.StartsWith("08", StringComparison.Ordinal) => StorageFailure.Outage,
        // Too many connections, no memory, a full disk (which managed servers extend by themselves), an I/O error of the server.
        _ => e.IsTransient ? StorageFailure.Outage : StorageFailure.Permanent,
    };

    /// <summary>The meaning of an error that MySqlConnector threw: the server's number, or the driver's own.</summary>
    /// <param name="e">The driver's exception.</param>
    /// <param name="hasWritten">Whether this storage has written before.</param>
    /// <param name="changingPassword">Whether the password may change.</param>
    /// <returns>The meaning.</returns>
    private static StorageFailure Classify(MySqlException e, bool hasWritten, bool changingPassword)
    {
        switch (e.Number)
        {
            case 1205: // a lock was not free in time
            case 1213: // a deadlock; also how Galera and Percona clusters report a conflict at commit
            case 3101: // group replication rolled the transaction back because another member changed the same row
                return StorageFailure.Conflict;

            case 1021: // the disk is full
            case 1040: // too many connections
            case 1041: // out of memory
            case 1042: // no connection to the server
            case 1047: // a Galera node that has lost its cluster ("WSREP has not yet prepared node for application use")
            case 1053: // the server is shutting down
            case 1152: // the server dropped the connection
            case 1158: // to 1161: the network, as the server saw it
            case 1159:
            case 1160:
            case 1161:
            case 1184:
            case 1203: // too many connections of this user
            case 1226: // a limit of this user is used up for the hour
            case 1927: // MariaDB: the connection was killed
            case 2006: // the server has gone away; the numbers 20xx come from proxies built on MySQL's client library
            case 2013: // the connection was lost during a query
            case 3100: // group replication refuses a commit because this member has left the group
            case 4031: // the server closed a session that was idle too long
            case -1: // the command's time limit, which is also how a connection ends that the network dropped without a word
                return StorageFailure.Outage;

            case 1290: // --read-only, --super-read-only
            case 1792: // a read-only transaction
            case 1836: // the server is in read-only mode
                return hasWritten ? StorageFailure.Outage : StorageFailure.Permanent;

            case 1045: // the login was refused
                return changingPassword ? StorageFailure.Outage : StorageFailure.Permanent;
        }
        if (changingPassword && e.ErrorCode == MySqlErrorCode.ProvidePasswordCallbackFailed)
            return StorageFailure.Outage; // the service that hands out the passwords has an outage of its own
        // Without a number of its own: "Failed to read the result set" and the like, caused by the broken connection inside.
        for (Exception? inner = e.InnerException; inner is not null; inner = inner.InnerException)
            if (inner is IOException or SocketException or TimeoutException)
                return StorageFailure.Outage;
        return e.IsTransient ? StorageFailure.Outage : StorageFailure.Permanent;
    }

    /// <summary>
    ///     Whether a failure can come from Npgsql not knowing one of the database's enum types. A guess by the kind of
    ///     exception, since the driver has no special one: <see cref="RdbDataSources.KnowsEnumTypes" /> gives the answer.
    /// </summary>
    /// <param name="failure">The failure.</param>
    /// <returns><c>true</c> when it is worth asking.</returns>
    internal static bool IsUnknownType(Exception failure)
    {
        for (Exception? e = failure; e is not null; e = e.InnerException)
            if (e is NotSupportedException or InvalidCastException // on writing a value, and on reading one
                // The types were dropped and created anew: the server does not know the numbers that the driver remembers
                // ("cache lookup failed for type 17428").
                or PostgresException { SqlState: "XX000" or "42704" })
                return true;
        return false;
    }

    /// <summary>
    ///     Whether a failure comes from the database at all, whatever wraps it. EF Core reports a lost connection as an
    ///     <see cref="InvalidOperationException" /> on PostgreSQL and as a <see cref="DbException" /> on MySQL.
    /// </summary>
    /// <param name="failure">The failure.</param>
    /// <returns><c>true</c> when a database driver's exception, or EF Core's for a failed save, is in the chain.</returns>
    internal static bool IsDatabaseError(Exception failure)
    {
        for (Exception? e = failure; e is not null; e = e.InnerException)
            if (e is DbException or DbUpdateException)
                return true;
        return Classify(failure, hasWritten: true, changingPassword: false) != StorageFailure.Permanent;
    }

    /// <summary>
    ///     Whether a database error is what SQLAlchemy reports as <c>IntegrityError</c>, which Optuna's scoped session
    ///     re-raises instead of wrapping: SQLSTATE class 23 on PostgreSQL (psycopg2's mapping), and on MySQL exactly the
    ///     seven numbers PyMySQL maps to <c>IntegrityError</c> (1048 null in a NOT NULL column, 1062 duplicate entry, 1215
    ///     to 1217 and 1451 / 1452 foreign keys); PyMySQL reports every other number, a check-constraint failure
    ///     included, as <c>OperationalError</c>, which Optuna wraps.
    /// </summary>
    /// <param name="e">The error, possibly wrapping the provider's exception.</param>
    /// <returns><c>true</c> for an integrity violation.</returns>
    internal static bool IsIntegrityError(Exception e)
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

    /// <summary>Recognizes provider-specific uniqueness failures so duplicate studies can be translated consistently.</summary>
    /// <param name="e">The provider exception to classify or translate.</param>
    /// <returns>Whether the exception denotes a uniqueness-constraint violation.</returns>
    internal static bool IsUniqueViolation(DbUpdateException e)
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
}

/// <summary>A replica answered an advisory lock request but cannot serve as a study writer.</summary>
internal sealed class ReadOnlyPrimaryException() : InvalidOperationException("The server is read-only and cannot own a study operation.");
