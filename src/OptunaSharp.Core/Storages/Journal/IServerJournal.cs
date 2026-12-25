using System;
using System.Collections.Generic;
using OptunaSharp.Collections;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     A journal that lives on a server: one that can be away for a while (<see cref="IOutageAware" />) and that can come back
///     without its last records. <see cref="JournalStorage" /> reads and writes such a backend through this contract, with the
///     storage's own memory of the journal's end; other callers use <see cref="BaseJournalBackend" />'s plain methods.
/// </summary>
/// <remarks>
///     A backend repairs by itself what it can: records that this storage has read, that the server has lost and that nobody has
///     written over yet are put back as they were, so that every worker, Python's included, finds the journal it knows. What is left
///     is reported with <see cref="JournalRewoundException" />, and the storage sorts it out.
/// </remarks>
internal interface IServerJournal : IOutageAware
{
    /// <summary>What the log calls the server, for example <c>Redis at cache.example.com:6379</c>; never with a password in it.</summary>
    string Server { get; }

    /// <summary>
    ///     Begins a storage's memory after a snapshot, with the last records that the snapshot contains. Without them the storage could not
    ///     tell the server's history from another one until it has read some more.
    /// </summary>
    /// <param name="next">The number of the first record that the snapshot does not contain.</param>
    /// <returns>The memory.</returns>
    /// <exception cref="JournalRewoundException">The server does not have the history that the snapshot was taken from.</exception>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    JournalTail Remember(int next);

    /// <summary>Reads what was written since the storage last read, and adds it to the storage's memory.</summary>
    /// <param name="tail">The storage's memory of the journal's end; it grows by each record before that record is handed out.</param>
    /// <returns>The records in order. The caller may stop anywhere and read on later.</returns>
    /// <exception cref="JournalRewoundException">The server's history is no longer the one that was read.</exception>
    /// <exception cref="StorageInternalError">Records are missing in the middle of the journal.</exception>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    IEnumerable<OrderedDict<string, object?>> ReadOn(JournalTail tail);

    /// <summary>
    ///     Appends records, exactly once even when an answer is lost, and only to the history that was read. Each one is announced to
    ///     <see cref="JournalTail.Expect" />, so that reading on shows whether the server has kept it.
    /// </summary>
    /// <param name="logs">The records; those that fit into one request become visible to the other workers at once.</param>
    /// <param name="tail">The storage's memory; the records are not added to it, because reading brings them back.</param>
    /// <exception cref="JournalRewoundException">
    ///     The server's history is no longer the one that was read. Of several records some may have been written by then.
    /// </exception>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    void Append(IReadOnlyList<OrderedDict<string, object?>> logs, JournalTail tail);

    /// <summary>
    ///     Called when the server has lost one of this storage's own records: waits until the other workers have noticed as well and put back what
    ///     they had read, because that record may be among it.
    /// </summary>
    /// <exception cref="OperationCanceledException">The run was told to stop meanwhile.</exception>
    void WaitForOthers();

    /// <summary>
    ///     Waits for this storage's turn to repair the journal. After a server has lost records all workers of a fleet want to put them
    ///     back, and two that do it at the same time would both add the same trial. Ordinary reading and writing goes on meanwhile.
    /// </summary>
    /// <returns>The turn; it ends when it is disposed, and by itself after a minute, should the worker die.</returns>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    IDisposable TakeTurnToRepair();

    /// <summary>Replaces the stored snapshot, provided that the server's history is still the one the snapshot was taken from.</summary>
    /// <param name="snapshot">The serialized replay state.</param>
    /// <param name="tail">The storage's memory at the moment of the snapshot.</param>
    /// <exception cref="Exception">The snapshot cannot be stored. Nothing waits for the server here: a snapshot can be done without.</exception>
    void SaveSnapshot(byte[] snapshot, JournalTail tail);

    /// <summary>
    ///     Warns in the log about settings of the server that endanger a journal. Asked once, when a storage has been opened; a server
    ///     that does not tell its settings is trusted.
    /// </summary>
    void CheckServer();

    /// <summary>
    ///     The exception for a storage that cannot be opened, with the reason in front: a client library tends to begin with its own
    ///     timeout and to hide a wrong password at the end of a chain.
    /// </summary>
    /// <param name="failure">What the first operation failed with.</param>
    /// <returns>An exception of the client library's own kind, or <paramref name="failure" /> itself when it needs no explanation.</returns>
    Exception CannotOpen(Exception failure);
}

/// <summary>
///     The server's journal is not the one that a storage has read: records are missing at its end, or others stand in their place.
///     Never leaves <see cref="JournalStorage" />.
/// </summary>
internal sealed class JournalRewoundException : Exception
{
    /// <summary>Creates the exception.</summary>
    public JournalRewoundException() : base("The journal has lost records that this storage had read.")
    {
    }
}
