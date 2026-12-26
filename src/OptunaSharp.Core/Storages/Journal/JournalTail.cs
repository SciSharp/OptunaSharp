using System;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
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

    /// <summary>By how many records at most the server recognizes a history (<see cref="MarkAt" />).</summary>
    internal const int MarkRecords = 8;

    // And by how many at least, where there are that many.
    private const int LeastMarkRecords = 3;

    // How much of a record counts. Of a longer one it is the beginning and the end, because the server reads and hashes this at every operation.
    private const int MarkHead = 1024, MarkEnd = 64;

    private readonly Queue<(long Number, byte[] Record)> _expected = new();
    private bool _lost;
    private byte[][] _ring = new byte[64][];
    private int _head; // the place of the oldest record in the ring
    private int _count;
    private long _bytes;
    private string? _mark;
    private byte[]? _origin;

    /// <summary>Starts at a position in the journal, with nothing remembered.</summary>
    /// <param name="next">The number of the next record to read: 0, or what a snapshot already contains.</param>
    /// <param name="first">The original first record when resuming beyond the start of the journal.</param>
    public JournalTail(int next = 0, byte[]? first = null)
    {
        Next = next;
        if (first is not null)
            _origin = SHA256.HashData(first);
    }

    /// <summary>Identifies the journal and the last record included in a snapshot, independently of the server's mark.</summary>
    /// <returns>The fingerprint, or null when the server has lost either record.</returns>
    public byte[]? SnapshotAnchor()
    {
        if (_origin is null || !TryGet(Next - 1, out byte[] last))
            return null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(_origin);
        hash.AppendData(last);
        return hash.GetHashAndReset();
    }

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
    ///     <c>redis.sha1hex</c> writes it; of a record of more than 1,024 bytes the first 1,024 and the last 64. The hash tells histories apart and
    ///     protects nothing.
    /// </summary>
    /// <param name="last">The record's number; it must be a remembered one.</param>
    /// <returns>For example <c>3:</c> and forty hexadecimal digits.</returns>
    /// <remarks>
    ///     The last record alone would not do. A worker whose answer got lost in a failover repeats its records, and the very same bytes can land on the
    ///     same numbers behind others that are new. So the mark goes back beyond everything that may have been written in one call with the last
    ///     record, which is what the same worker has written with the same operation, and covers three records at least. Each one costs the server a few
    ///     microseconds at every operation of every worker, so eight are the most.
    /// </remarks>
    public string MarkAt(long last)
    {
        TryGet(last, out byte[] record);
        ReadOnlySpan<byte> origin = OriginOf(record);
        bool beyond = false;
        int count = 1;
        while (count < MarkRecords && !(beyond && count >= LeastMarkRecords) && TryGet(last - count, out record))
        {
            beyond |= !origin.IsEmpty && !record.AsSpan().StartsWith(origin);
            count++;
        }

        var row = new List<byte>(count * 256);
        for (int i = count - 1; i >= 0; i--)
        {
            TryGet(last - i, out record);
            row.AddRange(record.AsSpan(0, Math.Min(record.Length, MarkHead)));
            if (record.Length > MarkHead)
                row.AddRange(record.AsSpan(record.Length - MarkEnd)); // a log that grows has the same beginning every time
        }
        string hash = Convert.ToHexString(SHA1.HashData(CollectionsMarshal.AsSpan(row))).ToLowerInvariant();
        return string.Create(CultureInfo.InvariantCulture, $"{count}:{hash}");
    }

    /// <summary>The beginning of a record up to the worker's id: the same for all records that one call of a worker has written.</summary>
    /// <param name="record">The record; Python and OptunaSharp write the operation first and the worker second.</param>
    /// <returns>The beginning; empty when the record names no worker there.</returns>
    private static ReadOnlySpan<byte> OriginOf(ReadOnlySpan<byte> record)
    {
        ReadOnlySpan<byte> name = "\"worker_id\":"u8, head = record[..Math.Min(record.Length, 256)];
        int at = head.IndexOf(name), open = at < 0 ? -1 : head[(at + name.Length)..].IndexOf((byte)'"');
        if (open < 0)
            return default;
        int begin = at + name.Length + open + 1, length = head[begin..].IndexOf((byte)'"');
        return length < 0 ? default : head[..(begin + length + 1)];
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
        if (Next == 0)
            _origin = SHA256.HashData(record);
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
