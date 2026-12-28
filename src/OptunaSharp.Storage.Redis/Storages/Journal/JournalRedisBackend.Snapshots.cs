using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The snapshots of a journal's replay state. They grow with the study, to many megabytes, so they travel in pieces: a client gives a
///     command five seconds, and a study must not become impossible to open because its snapshot takes six.
/// </summary>
public abstract partial class JournalRedisBackend
{
    // Up to this size a snapshot is stored with one command. It is a script, whose arguments Redis copies several times.
    private const int SmallSnapshot = 64 * 1024;

    // How long the parts of a snapshot are kept that is never completed.
    private static readonly TimeSpan _partsLifetime = TimeSpan.FromMinutes(10);

    // By its beginning one snapshot is told from another: it contains the number of the records it was taken from.
    private const int HeadBytes = 128;

    /// <summary>
    ///     Replaces OptunaSharp's snapshot of this journal (<see cref="RedisJournalProtocol.OwnSnapshotKey" />) with the
    ///     supplied opaque serialized bytes. Python Optuna's snapshot key is never written.
    /// </summary>
    /// <param name="snapshot">The serialized journal-state snapshot to store as opaque bytes.</param>
    /// <exception cref="Exception">
    ///     The client's exception when the server is away or refuses the value; nothing waits here, because a snapshot can be done
    ///     without. The largest value that Redis accepts is 512 MB.
    /// </exception>
    public void SaveSnapshot(byte[] snapshot) => Save(snapshot, tail: null);

    /// <inheritdoc />
    void IServerJournal.SaveSnapshot(byte[] snapshot, JournalTail tail) => Save(snapshot, tail);

    /// <summary>Reads OptunaSharp's latest snapshot of this journal, if one has been saved.</summary>
    /// <returns>The saved snapshot bytes, or null when there is none of OptunaSharp's.</returns>
    /// <remarks>
    ///     When <see cref="RedisJournalProtocol.OwnSnapshotKey" /> is empty, Python Optuna's key is checked too, for a
    ///     snapshot an older OptunaSharp saved there; the next save goes to the own key. Only its first byte is read at
    ///     first (<c>GETRANGE 0 0</c>): Python's pickle there counts as no snapshot
    ///     (<see cref="RedisJournalProtocol.IsOptunaSharpSnapshot" />), so the storage replays the journal without
    ///     logging a failed restore, and a C# worker that only reads a Python study does not download Python's whole
    ///     pickle at every start.
    /// </remarks>
    public byte[]? LoadSnapshot()
    {
        if (Fetch(RedisJournalProtocol.OwnSnapshotKey(_prefix)) is { } own)
            return own;

        // A missing key reads back as an empty range, like a pickle's first byte it is not OptunaSharp's.
        string legacyKey = RedisJournalProtocol.SnapshotKey(_prefix);
        if (!RedisJournalProtocol.IsOptunaSharpSnapshot(Run(_ => _redis.GetRange(legacyKey, 0, 0))))
            return null;
        // Checked again: a Python worker may have replaced the old snapshot between the two reads.
        return Fetch(legacyKey) is { } legacy && RedisJournalProtocol.IsOptunaSharpSnapshot(legacy) ? legacy : null;
    }

    /// <inheritdoc />
    /// <remarks>
    ///     The two are written in one step but read in several, and a mark that belongs to a newer snapshot would vouch for an older one from a
    ///     history that is lost. So the mark is read before the snapshot and after it.
    /// </remarks>
    (byte[] Snapshot, string? Mark)? IServerJournal.LoadSnapshot()
    {
        for (int attempt = 0; attempt < 3; attempt++)
        {
            string? mark = ReadMark();
            if (LoadSnapshot() is not { } snapshot)
                return null;
            if (ReadMark() == mark)
                return (snapshot, mark);
        }
        return null; // the journal is read from its beginning then

        string? ReadMark()
            => _scripted && Run(_ => _redis.Get(RedisJournalProtocol.SnapshotMarkKey(_prefix))) is { } mark ? Encoding.ASCII.GetString(mark) : null;
    }

    /// <summary>Reads a value piece by piece. A small one takes a single command.</summary>
    /// <param name="key">The key.</param>
    /// <returns>The value; null when there is none, or when it is replaced faster than it can be read.</returns>
    private byte[]? Fetch(string key)
    {
        for (int attempt = 0; attempt < 3; attempt++)
        {
            var parts = new List<byte[]>();
            long read = 0;
            while (true)
            {
                int asked = 0;
                byte[] part = Run(_ => _pace.Transfer(
                    bytes => _redis.GetRange(key, read, read + (asked = bytes) - 1), size: found => found.Length));
                if (part.Length > 0)
                    parts.Add(part);
                read += part.Length;
                if (part.Length < asked)
                    break;
            }
            if (parts.Count <= 1)
                return parts.FirstOrDefault();

            // Another worker may have saved a new snapshot while this one was read, so that its pieces belong to two.
            byte[] head = Run(_ => _redis.GetRange(key, 0, HeadBytes - 1));
            if (!parts[0].AsSpan(0, Math.Min(HeadBytes, parts[0].Length)).SequenceEqual(head))
                continue;
            var whole = new byte[read];
            int at = 0;
            foreach (byte[] part in parts)
            {
                part.CopyTo(whole, at);
                at += part.Length;
            }
            return whole;
        }
        return null; // the journal is read from its beginning then, which takes longer and gives the same
    }

    /// <summary>Stores a snapshot.</summary>
    /// <param name="snapshot">The bytes.</param>
    /// <param name="tail">
    ///     What had been read when it was taken. The server must still have that, or the snapshot is dropped: it would begin new workers with
    ///     trials that are lost. Null stores it in any case.
    /// </param>
    /// <exception cref="Exception">The client's exception when the server is away or refuses the value.</exception>
    private void Save(byte[] snapshot, JournalTail? tail)
    {
        using var budget = new RetryWindow(RetryWindow.Min(_watch.Tolerance, StorageOutage.StartupTolerance));
        bool publishing = false;
        Run(attempt =>
        {
            if (attempt > 0 && publishing)
            {
                // A lost swap reply can mean the rename consumed its source. Never issue
                // a second publication over another writer, even for an optional snapshot.
                byte[]? found = Fetch(RedisJournalProtocol.OwnSnapshotKey(_prefix));
                if (found is not null)
                {
                    if (found.AsSpan().SequenceEqual(snapshot) || tail is not null)
                        return true;
                    throw new InvalidOperationException("Another Redis snapshot is present after an interrupted publication.");
                }
            }
            Stage(snapshot, tail, ref publishing);
            return true;
        });
    }

    /// <summary>Builds one snapshot under a new key. An incomplete APPEND is never replayed on that key.</summary>
    /// <param name="snapshot">The original bytes.</param>
    /// <param name="tail">History to check on the server before publishing.</param>
    /// <param name="publishing">Whether publication may already have reached the server.</param>
    private void Stage(byte[] snapshot, JournalTail? tail, ref bool publishing)
    {
        string key = RedisJournalProtocol.OwnSnapshotKey(_prefix);
        bool test = _scripted && tail is not null;
        bool conditional = publishing;
        if (snapshot.Length <= SmallSnapshot)
        {
            publishing = true;
            if (test)
                Put([], snapshot);
            else
                Single();
            return;
        }

        // The pieces go to a key that lives for ten minutes at most, and take the old snapshot's place in one step once they are complete.
        // In a cluster the two keys must be on one node: the braces give the new one the slot of the old one.
        string parts = _useCluster && !_scripted ? "{" + SlotTag(key) + "}:" + Guid.NewGuid().ToString("N") : key + ":" + Guid.NewGuid().ToString("N");
        try
        {
            MakeEmpty(parts, _partsLifetime);
            for (int sent = 0; sent < snapshot.Length;)
            {
                sent += _pace.Transfer(
                    bytes =>
                    {
                        byte[] part = snapshot[sent..Math.Min(snapshot.Length, sent + bytes)];
                        if (_redis.Append(parts, part) != sent + part.Length)
                        {
                            // The key was gone, and this command has made a new one that would stay for ever. Or the client library has sent a part twice.
                            MakeEmpty(parts, TimeSpan.FromMilliseconds(1));
                            throw Incomplete();
                        }
                        return part.Length;
                    },
                    size: length => length);
            }
            publishing = true;
            Put(Bytes(parts), Bytes(snapshot.Length));
        }
        catch (Exception e) when (RedisFailures.IsRefused(e))
        {
            // A user who may only do what Python's Optuna needs has no APPEND and no RENAME. In one piece it may take too long, but it is allowed.
            publishing = true;
            if (test)
                Put([], snapshot); // Check history even when this account cannot APPEND or RENAME.
            else
                Single();
        }

        void Single()
        {
            if (!conditional)
                _redis.Set(key, snapshot);
            else if (!_redis.SetIfAbsent(key, snapshot) && tail is null)
                throw new InvalidOperationException("The snapshot changed during publication.");
        }

        void Put(byte[] from, byte[] what)
        {
            byte[][] reply = _redis.Evaluate(
                test ? RedisJournalProtocol.SaveSnapshotScript : RedisJournalProtocol.SwapSnapshotScript, Route(key),
                Bytes(_prefix), Bytes(tail?.Next ?? 0), Bytes(tail?.Mark ?? ""), Bytes(key), from, what, Bytes(conditional ? 1 : 0));
            if (Says(reply, "superseded") && tail is null)
                throw new InvalidOperationException("The snapshot changed during publication.");
            if (Says(reply, "incomplete"))
                throw Incomplete();
        }

        void MakeEmpty(string temporary, TimeSpan lifetime)
            => _redis.Evaluate(RedisJournalProtocol.EmptyKeyScript, Route(temporary), Bytes(temporary), Bytes((long)lifetime.TotalMilliseconds));

        StorageInternalError Incomplete() => new($"{_server} did not keep the parts of the snapshot, as a server does that is short of memory");
    }
}
