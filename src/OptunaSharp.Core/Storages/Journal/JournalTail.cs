using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The end of a journal as one storage has read it: how far it has read, the last records byte for byte as the server stores
///     them, and which of its own records it has not read back yet. With it the storage notices when the server comes back with
///     another history, and can put lost records back.
/// </summary>
/// <remarks>
///     <para>
///         A Redis replica receives its master's writes a moment later. When the master dies and the replica takes its place, the
///         last records are gone although they were acknowledged, and a worker that had read them would go on in the middle of a
///         history that is not its own: its trials would get other trials' values. Every worker still has those records, though.
///     </para>
///     <para>Used under the storage's lock; not thread-safe by itself.</para>
/// </remarks>
internal sealed class JournalTail
{
    // Replication is behind by well under a second as a rule, by some seconds when it is under strain. That is a few thousand
    // records for a busy fleet; the size bounds what records with large attributes may take.
    private const int MaxRecords = 10_000;
    private const long MaxBytes = 16 * 1024 * 1024;

    // By how many records the server recognizes a history, and how long they may be together. One would not do: a worker that repeats a lost record,
    // or writes the same attribute twice, can put the very same bytes under the same number of another history.
    internal const int MarkRecords = 8;
    private const int MarkBytes = 4096;

    private readonly Queue<(long Number, byte[] Record)> _expected = new();
    private bool _lost;
    private byte[][] _ring = new byte[64][];
    private int _head; // the place of the oldest record in the ring
    private int _count;
    private long _bytes;
    private string? _mark;

    /// <summary>Starts at a position in the journal, with nothing remembered.</summary>
    /// <param name="next">The number of the next record to read: 0, or what a snapshot already contains.</param>
    public JournalTail(int next = 0) => Next = next;

    /// <summary>The number of the next record to read, which is also how many the storage has read.</summary>
    public int Next { get; private set; }

    /// <summary>The number of the oldest record that is still remembered; <see cref="Next" /> when there is none.</summary>
    public int First => Next - _count;

    /// <summary>
    ///     The mark of the last record read (<see cref="MarkAt" />), by which the server can tell whether it still has the history that was
    ///     read; empty when no record is remembered, as after a snapshot was restored.
    /// </summary>
    public string Mark => _count == 0 ? "" : _mark ??= MarkAt(Next - 1);

    /// <summary>A note of the backend's: how many disruptions of its connections it had seen when it last compared this memory with the server.</summary>
    public int Disruptions { get; set; }

    /// <summary>
    ///     What identifies the history up to a record: the number of the last records it covers, and the SHA-1 of their bytes in a row, as
    ///     <c>redis.sha1hex</c> writes it. The hash tells histories apart and protects nothing.
    /// </summary>
    /// <param name="last">The record's number; it must be a remembered one.</param>
    /// <returns>For example <c>8:</c> and forty hexadecimal digits.</returns>
    public string MarkAt(long last)
    {
        int count = 0, bytes = 0;
        while (count < MarkRecords && TryGet(last - count, out byte[] record) && (count == 0 || bytes + record.Length <= MarkBytes))
        {
            bytes += record.Length;
            count++;
        }
        var row = new byte[bytes];
        for (int i = 0, at = 0; i < count; i++)
        {
            TryGet(last - count + 1 + i, out byte[] record);
            record.CopyTo(row, at);
            at += record.Length;
        }
        return string.Create(CultureInfo.InvariantCulture, $"{count}:{Convert.ToHexString(SHA1.HashData(row)).ToLowerInvariant()}");
    }

    /// <summary>
    ///     Whether the last record read is one that the present operation has written. A lost record of an earlier operation can come back at any time,
    ///     put back by a worker that had read it, and concerns nobody any more then.
    /// </summary>
    public bool LastWasExpected { get; private set; }

    /// <summary>Notes that a record has been read.</summary>
    /// <param name="record">Its bytes, which must not change afterwards; they are kept, not copied.</param>
    public void Add(byte[] record)
    {
        // The storage's own records come back in the order in which they were written. Another record in the place of one of them
        // means that the server had lost it before this storage read it.
        LastWasExpected = false;
        while (_expected.TryPeek(out var own) && own.Number <= Next)
        {
            _expected.Dequeue();
            LastWasExpected = own.Number == Next && own.Record.AsSpan().SequenceEqual(record);
            _lost |= !LastWasExpected;
        }

        while (_count > 0 && (_count >= MaxRecords || _bytes + record.Length > MaxBytes))
        {
            _bytes -= _ring[_head].Length;
            _ring[_head] = null!;
            _head = (_head + 1) % _ring.Length;
            _count--;
        }
        if (_count == _ring.Length)
        {
            var larger = new byte[_ring.Length * 2][];
            for (int i = 0; i < _count; i++)
                larger[i] = _ring[(_head + i) % _ring.Length];
            (_ring, _head) = (larger, 0);
        }
        _ring[(_head + _count) % _ring.Length] = record;
        _count++;
        _bytes += record.Length;
        _mark = null;
        Next++;
    }

    /// <summary>Looks a remembered record up.</summary>
    /// <param name="number">The record's number in the journal.</param>
    /// <param name="record">Its bytes when it is remembered.</param>
    /// <returns><c>false</c> when it is older than what is remembered, or was never read.</returns>
    public bool TryGet(long number, out byte[] record)
    {
        if (number < First || number >= Next)
        {
            record = null!;
            return false;
        }
        record = _ring[(_head + (int)(number - First)) % _ring.Length];
        return true;
    }

    /// <summary>
    ///     Notes that the server has acknowledged one of the storage's own records. Reading on has to bring it back at its number;
    ///     otherwise the server has lost it, and <see cref="TakeLoss" /> says so.
    /// </summary>
    /// <param name="number">The number under which the server has stored it.</param>
    /// <param name="record">Its bytes; they contain the writer's id, so that nobody else's record is taken for it.</param>
    public void Expect(long number, byte[] record) => _expected.Enqueue((number, record));

    /// <summary>
    ///     Whether the server has lost one of the storage's own records after acknowledging it. Ask once the journal has been read to its
    ///     end: what has not come back by then never will. The answer is given once.
    /// </summary>
    /// <returns><c>true</c> when the caller has to write its records again.</returns>
    public bool TakeLoss()
    {
        bool lost = _lost || _expected.Count > 0;
        Forget();
        return lost;
    }

    /// <summary>Stops waiting for the storage's own records, because the operation that wrote them has failed and says so itself.</summary>
    public void Forget()
    {
        _expected.Clear();
        _lost = false;
    }
}
