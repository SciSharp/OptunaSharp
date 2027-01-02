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

    /// <summary>Loads the stored snapshot together with the mark that was stored with it.</summary>
    /// <returns>
    ///     The snapshot, and what tells from which history it was taken, for <see cref="Remember" />: null for one that an older version has
    ///     saved. Null when there is no snapshot, or when others replace it faster than it can be read.
    /// </returns>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    (byte[] Snapshot, string? Mark)? LoadSnapshot();

    /// <summary>
    ///     Begins a storage's memory after a snapshot, with the last records that the snapshot contains. Without them the storage could not
    ///     tell the server's history from another one until it has read some more.
    /// </summary>
    /// <param name="next">The number of the first record that the snapshot does not contain.</param>
    /// <param name="mark">The mark that <see cref="LoadSnapshot" /> returned with it.</param>
    /// <param name="anchor">The fingerprint saved inside the snapshot, covered by its checksum.</param>
    /// <returns>The memory, or null if the snapshot belongs to a different journal.</returns>
    /// <exception cref="JournalRewoundException">The server does not have the history that the snapshot was taken from.</exception>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    JournalTail? Remember(int next, string? mark, byte[] anchor);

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
    /// <param name="sign">
    ///     A piece of the single record's text by which it is recognized when an earlier attempt had reached the journal, was lost there, and
    ///     another worker who had read it has put it back in its own words; empty for a record that has none, or that may be there twice. Only
    ///     records of repairs are looked at for it, which are those whose writer's id contains <c>-repair</c>.
    /// </param>
    /// <param name="repeated">
    ///     Whether the storage has appended these records before. They are looked for among the unread ones then, as they are after an attempt
    ///     whose answer was lost.
    /// </param>
    /// <param name="onlyNext">
    ///     Whether the records are only right for the journal as it was read to its end, like those of a repair: they are not written when
    ///     anybody has written something since.
    /// </param>
    /// <returns><c>false</c> when <paramref name="onlyNext" /> has kept some of the records, or all, from being written.</returns>
    /// <exception cref="JournalRewoundException">
    ///     The server's history is no longer the one that was read. Of several records some may have been written by then.
    /// </exception>
    /// <exception cref="Exception">The server has not come back in time, or refuses the call.</exception>
    bool Append(IReadOnlyList<OrderedDict<string, object?>> logs, JournalTail tail, string sign = "", bool repeated = false, bool onlyNext = false);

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
