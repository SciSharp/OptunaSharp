using System;
using System.Collections.Generic;
using System.Linq;
using OptunaSharp.Collections;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The journal in a cluster whose keys are spread over the nodes, because the prefix has no hash tag. A record's number and the record are
///     written in two steps there, as Python's Optuna does it, and each node fails over on its own.
/// </summary>
/// <remarks>
///     Two things follow. A writer can lose its node between the two steps, which leaves a number without a record: it goes on trying, and readers
///     do not wait for it for ever (<see cref="WaitForRecord" />). And a replica that takes over without the last writes leaves gaps in
///     the middle of the journal, or sets the counter back, which no single command can notice. So a worker whose connections were
///     disturbed compares what it remembers with what is there, before it reads or writes on.
/// </remarks>
public abstract partial class JournalRedisBackend
{
    // How many keys go out without waiting for the replies in between.
    private const int KeysAtOnce = 100;

    // How many records are compared after a disturbance: a node's replica is behind by milliseconds, or by seconds under strain.
    private const int RecordsToCompare = 1000;

    /// <summary>Reads on record by record, waiting for one that the counter already covers.</summary>
    /// <param name="tail">The memory of what was read; it grows.</param>
    /// <param name="repair">Whether the caller is a storage that can fill abandoned reservations.</param>
    /// <returns>The decoded records, in log order.</returns>
    /// <exception cref="TimeoutException">A direct read reached a gap that did not close.</exception>
    /// <exception cref="JournalRewoundException">Another record stands in the place of one that was read.</exception>
    /// <exception cref="NumSharp.ValueError">A nonfinal journal record contains malformed JSON.</exception>
    /// <exception cref="StorageInternalError">The server has thrown away a part of the journal.</exception>
    private IEnumerable<OrderedDict<string, object?>> ReadByKey(JournalTail tail, bool repair)
    {
        if (_redis.Disruptions + _watch.Outages != tail.Disruptions)
            Compare(tail);
        long last = Run(_ => Counter());
        if (last < 0 || last < tail.Next - 1)
            last = Compare(tail); // a new journal, as a rule
        while (tail.Next <= last)
        {
            var keys = new List<string>();
            for (long number = tail.Next; number <= last && keys.Count < KeysAtOnce; number++)
                keys.Add(RedisJournalProtocol.LogKey(_prefix, number));
            foreach (byte[]? found in Run(_ => _redis.GetMany(keys)))
            {
                byte[] record = found ?? WaitForRecord(tail.Next, last, repair);
                if (!TryParse(record, tail.Next, last, out var log))
                    yield break;
                tail.Add(record);
                yield return log;
            }
        }
    }

    /// <summary>
    ///     Reserves a log number once even when the caller cannot tell whether the INCR ran.
    ///     Redis Cluster hashes the text between braces, so the short-lived receipt shares
    ///     the counter's node without changing any key or record consumed by Optuna.
    /// </summary>
    /// <param name="counter">The untagged counter key.</param>
    /// <returns>The number reserved for this exact append.</returns>
    private long Allocate(string counter)
    {
        string tag = _reservationTag ??= SlotTag(counter);
        byte[] receipt = Bytes("{" + tag + "}:optunasharp:reserve:" + Guid.NewGuid().ToString("N"));
        byte[] key = Bytes(counter);
        long ttl = (long)Math.Clamp(_watch.Tolerance.TotalMilliseconds + 60_000, 60_000, 86_400_000);
        long started = _clock.Now;
        return Run(attempt =>
        {
            if (attempt > 0 && _clock.Since(started).TotalMilliseconds >= ttl - 1000)
                throw new InvalidOperationException("The Redis reservation expired before it could be verified.");
            return Number(_redis.Evaluate(RedisJournalProtocol.AllocateScript, counter, key, receipt, Bytes(ttl))[0]);
        });
    }

    /// <summary>Redis Cluster tag for this namespace's untagged counter.</summary>
    private string? _reservationTag;

    /// <summary>Finds a tag for the same Redis Cluster slot, even for a key containing literal closing braces.</summary>
    /// <param name="key">A key without a usable hash tag.</param>
    /// <returns>The text inside the temporary key's braces.</returns>
    private static string SlotTag(string key)
    {
        if (!key.Contains('}'))
            return key;

        // Redis uses CRC16/XMODEM modulo 16384. Decimal tags through 109757 cover all slots.
        int target = Slot(Bytes(key));
        Span<byte> digits = stackalloc byte[6];
        for (int i = 0; i <= 109757; i++)
        {
            System.Buffers.Text.Utf8Formatter.TryFormat(i, digits, out int count);
            if (Slot(digits[..count]) == target)
                return System.Text.Encoding.ASCII.GetString(digits[..count]);
        }
        throw new InvalidOperationException("No tag for the Redis key.");

        static int Slot(ReadOnlySpan<byte> bytes)
        {
            int crc = 0;
            foreach (byte b in bytes)
            {
                crc ^= b << 8;
                for (int bit = 0; bit < 8; bit++)
                    crc = ((crc << 1) ^ ((crc & 0x8000) == 0 ? 0 : 0x1021)) & 0xffff;
            }
            return crc & 0x3fff;
        }
    }

    /// <summary>Appends records one by one: takes a number, then writes the record under it.</summary>
    /// <param name="records">The records as they are stored.</param>
    /// <param name="tail">What the caller has read; null for a caller who has read nothing.</param>
    /// <exception cref="JournalRewoundException">Another record stands in the place of one that was read.</exception>
    private void AppendByKey(List<byte[]> records, JournalTail? tail)
    {
        if (tail is not null && _redis.Disruptions + _watch.Outages != tail.Disruptions)
            Compare(tail);
        string counter = RedisJournalProtocol.LogNumberKey(_prefix);
        Run(_ => _redis.SetIfAbsent(counter, Bytes(RedisJournalProtocol.InitialLogNumber)));
        foreach (byte[] record in records)
        {
            long number;
            while (true)
            {
                number = Allocate(counter);
                if (number < tail?.Next)
                {
                    Compare(tail); // a number of the past, whose record must not be replaced if it is gone
                    continue;
                }
                string key = RedisJournalProtocol.LogKey(_prefix, number);
                // Never over an existing record. It is this one when the answer to an earlier attempt was lost; otherwise the counter's node
                // has failed over and gives out numbers for the second time.
                if (Run(_ => _redis.SetIfAbsent(key, record)) || Run(_ => _redis.Get(key)) is { } there && there.AsSpan().SequenceEqual(record))
                    break;
                CorrectCounter(number);
            }
            tail?.Expect(number, record);
        }
    }

    /// <summary>
    ///     After a disturbance: writes the last records that were read once more where they are missing, so that every worker reads the same
    ///     journal, and corrects the counter when it was set back.
    /// </summary>
    /// <param name="tail">The memory of what was read.</param>
    /// <returns>The last record's number.</returns>
    /// <exception cref="JournalRewoundException">
    ///     Another record stands in the place of one that was read, or more is missing than is remembered.
    /// </exception>
    private long Compare(JournalTail tail)
    {
        // Taken before the comparison, so that a disturbance in the middle of it leads to another one.
        int disruptions = _redis.Disruptions + _watch.Outages;
        long first = Math.Max(tail.First, tail.Next - RecordsToCompare);
        if (tail.Next > 0 && first == tail.Next && Run(_ => _redis.Get(RedisJournalProtocol.LogKey(_prefix, first - 1))) is null)
            throw new JournalRewoundException(); // a snapshot was read and nothing else, and its last record is not there

        var missing = new List<long>();
        bool parted = false;
        for (long from = first; from < tail.Next && !parted; from += KeysAtOnce)
        {
            List<string> keys = Enumerable.Range(0, (int)Math.Min(KeysAtOnce, tail.Next - from))
                .Select(i => RedisJournalProtocol.LogKey(_prefix, from + i)).ToList();
            byte[]?[] there = Run(_ => _redis.GetMany(keys));
            for (int i = 0; i < there.Length && !parted; i++)
            {
                tail.TryGet(from + i, out byte[] record);
                if (there[i] is null)
                    missing.Add(from + i);
                else
                    parted = !there[i].AsSpan().SequenceEqual(record);
            }
        }
        // What is missing before the point where another record begins a history of its own is put back in its place. What comes after that point
        // refers to trials by numbers that mean others there; the storage sorts that out.
        if (missing.Count > 0)
        {
            // When the oldest of them is among the missing ones, others before it may be, too. Nothing is written then that would make
            // the journal look complete.
            if (missing[0] == first && first > 0)
                throw new JournalRewoundException();
            foreach (long number in missing)
            {
                tail.TryGet(number, out byte[] record);
                string key = RedisJournalProtocol.LogKey(_prefix, number);
                if (!Run(_ => _redis.SetIfAbsent(key, record))
                    && Run(_ => _redis.Get(key)) is { } found && !found.AsSpan().SequenceEqual(record))
                    throw new JournalRewoundException(); // somebody was quicker, with another record
            }
            _logger.Warning(
                $"A node of the cluster ({_server}) has come back without {missing.Count} records of the journal. They have been put back from this " +
                $"worker's memory. With a hash tag in the prefix, for example {{{_prefix.Trim('{', '}')}}}, the journal would be on one node and safer.");
        }
        if (parted)
            throw new JournalRewoundException();
        long last = Run(_ => Counter());
        if (last < 0 || last < tail.Next - 1)
            last = CorrectCounter(tail.Next);
        tail.Disruptions = disruptions;
        return last;
    }

    /// <summary>Raises the counter to the last record of an unbroken row, when it has been lost or set back.</summary>
    /// <param name="next">A number up to which everything is known to exist, itself excluded.</param>
    /// <returns>The last record's number, -1 for an empty journal.</returns>
    /// <exception cref="StorageInternalError">There is a gap, and records behind it.</exception>
    private long CorrectCounter(long next)
    {
        long last = next - 1;
        while (true)
        {
            var keys = Enumerable.Range(0, KeysAtOnce).Select(i => RedisJournalProtocol.LogKey(_prefix, last + 1 + i)).ToList();
            byte[]?[] there = Run(_ => _redis.GetMany(keys));
            int row = Array.FindIndex(there, record => record is null);
            if (row < 0)
            {
                last += there.Length;
                continue;
            }
            if (Array.FindIndex(there, row, record => record is not null) >= 0 && last + row < 0)
                throw Torn(0, EvictionPolicy()); // the beginning is gone; a gap later on may be a writer that is about to fill it
            last += row;
            break;
        }
        if (last >= 0)
        {
            string counter = RedisJournalProtocol.LogNumberKey(_prefix);
            Run(_ => _redis.Evaluate(RedisJournalProtocol.RaiseCounterScript, counter, Bytes(counter), Bytes(last)));
        }
        return last;
    }
}
