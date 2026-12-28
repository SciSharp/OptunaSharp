using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading;
using NumSharp;                     // ValueError
using OptunaSharp.Collections;      // OrderedDict<,>
using OptunaSharp.Internal;         // PyJson, OutageWatch, MonitorGate
using OptunaSharp.Logging;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     A journal in Redis: the port of Optuna's <c>optuna/storages/journal/_redis.py: JournalRedisBackend</c> (experimental since
///     Optuna 3.1.0) without the client library. The three client packages derive from it and add how to connect
///     (<c>StackExchangeJournalRedisBackend</c>, <c>NRedisStackJournalRedisBackend</c>, <c>ServiceStackJournalRedisBackend</c>).
/// </summary>
/// <remarks>
///     <para>
///         A study is byte-identical whichever of the three writes it, and Python Optuna workers can share it (see
///         <see cref="RedisJournalProtocol" />).
///     </para>
///     <para>
///         <b>When the server goes away.</b> A <see cref="JournalStorage" /> on this backend waits for a server that restarts, fails over or is
///         full, keeps the running trials and stores their results afterwards (<see cref="OutageTolerance" />). When the server
///         comes back without the last records, because a replica took over that had not received them yet, or because an older copy was loaded
///         from disk, the workers put back what they had read and go on; without that their trials would get other trials' values. Workers in
///         Python Optuna do neither: they end at the first failure, or go on with the wrong numbers.
///     </para>
///     <para>
///         <b>In a cluster</b> give the prefix a hash tag, for example <c>{study-42}</c>. All keys of the journal are then on one node, and
///         everything above holds. Without one every record is on a node of its own: a number and its record are written in two steps, as
///         Python does it, records cost a round trip each to write, and a worker notices lost records only after its own connection was disturbed.
///     </para>
///     <para>
///         <b>Memory.</b> The server must not throw the journal's keys away on its own: <c>maxmemory-policy noeviction</c>, or one of the
///         <c>volatile</c> policies, which only take keys that have an expiry. With an <c>allkeys</c> policy it can throw away parts of a study at
///         any time; opening a storage logs a warning then.
///     </para>
/// </remarks>
public abstract partial class JournalRedisBackend : BaseJournalBackend, IBaseJournalSnapshot, IJournalSnapshotInterval, IServerJournal
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages.journal._redis");

    // What one append request takes at most. Large enough for a trial's attributes in one step, small enough for a slow line.
    private const int AppendBytes = 1024 * 1024;

    /// <inheritdoc />
    internal override string? CoordinationKey { get; }

    private readonly IRedisCommands _redis;
    private readonly string _prefix;
    private readonly bool _useCluster;
    private readonly bool _scripted; // whether one script reaches all keys of the journal
    private readonly string? _route; // leads such a script to the right node of a cluster
    private readonly string _server;
    private readonly OutageWatch _watch;
    private readonly TimeSpan? _outageTolerance;
    private readonly WaitClock _clock = WaitClock.Real;
    private readonly Pace _pace;
    private volatile bool _suspect; // the connection leads to a server that is a replica now, or does not lead anywhere
    private long _quietUntil; // Stopwatch ticks
    private int _serverChecked;

    /// <summary>Binds a client library to a journal.</summary>
    /// <param name="redis">The library's commands.</param>
    /// <param name="useCluster">Whether the server is a Redis Cluster.</param>
    /// <param name="prefix">The prefix of the journal's keys.</param>
    internal JournalRedisBackend(IRedisCommands redis, bool useCluster, string prefix)
    {
        // Optuna decorates JournalRedisBackend with @experimental_class("3.1.0"), which raises an
        // ExperimentalWarning on construction. OptunaSharp targets the Optuna 5.x surface and treats
        // it as stable, so that warning is intentionally omitted (deliberate divergence).
        _redis = redis;
        _prefix = prefix;
        _useCluster = useCluster;
        _scripted = !useCluster || HasHashTag(prefix);
        _route = useCluster && _scripted ? RedisJournalProtocol.LogNumberKey(prefix) : null;
        _server = redis.Address.Length == 0 ? "Redis" : "Redis at " + redis.Address;
        if (redis.Address.Length != 0 && redis.Database is long db)
            CoordinationKey = StudyOperationScope.Key("redis", string.Create(CultureInfo.InvariantCulture,
                $"{redis.Address.ToUpperInvariant()}\0{db}\0{prefix}"));
        else if (redis.SupportsCoordination)
            // An injected manager can hide its destination. The server token still covers all clients.
            CoordinationKey = StudyOperationScope.Key("redis", Guid.NewGuid().ToString("N"));
        _watch = new OutageWatch(_server, tolerance: null, RedisFailures.Reason);
        _pace = new Pace(this);
    }

    /// <summary>
    ///     How long an operation of a <see cref="JournalStorage" /> waits for a server that does not answer or cannot serve before it
    ///     fails; <c>null</c>, the default, follows <see cref="StorageOutage.DefaultTolerance" />. <see cref="TimeSpan.Zero" /> fails at
    ///     once, like Python Optuna.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Set it where the backend is created:
    ///         <c>new StackExchangeJournalRedisBackend(url) { OutageTolerance = TimeSpan.FromMinutes(30) }</c>. Initial reads also respect
    ///         <see cref="StorageOutage.StartupTolerance" />. Invalid credentials fail immediately.
    ///     </para>
    ///     <para>
    ///         Zero also keeps this worker from putting records back that the server has lost in a failover. It ends with a
    ///         <see cref="StorageInternalError" /> instead; Python's workers go on, and store results in other workers' trials.
    ///     </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan? OutageTolerance
    {
        get => _outageTolerance;
        init
        {
            _outageTolerance = value;
            _watch = new OutageWatch(_server, value, RedisFailures.Reason, _clock);
        }
    }

    /// <summary>
    ///     The snapshot interval a <see cref="JournalStorage" /> over this backend uses when its constructor is not given
    ///     one: Optuna's 100 in both read modes (<see cref="RedisJournalProtocol.StandaloneSnapshotInterval" /> on a
    ///     standalone server, <see cref="RedisJournalProtocol.ClusterSnapshotInterval" /> in cluster mode).
    /// </summary>
    /// <remarks>
    ///     The owner's choice of 2026-11-07, after the binary snapshot of plan 10, item 2.7, made a snapshot cheap to save
    ///     and to restore. Until then a standalone server used 1000. The two constants stay separate so the read modes
    ///     can diverge again.
    /// </remarks>
    public int DefaultSnapshotInterval
        => _useCluster ? RedisJournalProtocol.ClusterSnapshotInterval : RedisJournalProtocol.StandaloneSnapshotInterval;

    /// <summary>
    ///     How long nothing new is written after the server was found to have lost records. All workers put back what they remember in this time,
    ///     each up to where it had read, and the one that had read the farthest completes the journal. It lasts as long as the longest pause between
    ///     two attempts of a worker that was waiting for the server. Tests shorten it.
    /// </summary>
    internal TimeSpan QuietTime { get; init; } = TimeSpan.FromSeconds(4);

    /// <summary>How long a reader waits for a record whose number has been given out before it finds out whether more are missing. Tests shorten it.</summary>
    internal TimeSpan LookAfter { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>How long a reader waits for such a record in all before it fills the place. Tests shorten it.</summary>
    internal TimeSpan FillAfter { get; init; } = TimeSpan.FromSeconds(15);

    /// <summary>The clock by which everything here waits. A test puts in its own, in which the times above pass in no time.</summary>
    internal WaitClock Clock
    {
        get => _clock;
        init
        {
            _clock = value;
            _watch = new OutageWatch(_server, _outageTolerance, RedisFailures.Reason, value);
        }
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">A nonfinal journal record contains malformed JSON.</exception>
    /// <exception cref="StorageInternalError">The server has thrown away a part of the journal.</exception>
    /// <exception cref="TimeoutException">A reserved record is still missing after ten seconds. Direct reads leave the gap untouched.</exception>
    /// <remarks>
    ///     On a standalone server the counter and up to <see cref="RedisJournalProtocol.ReadLogsBatchLimit" /> records
    ///     arrive in one round trip (<see cref="RedisJournalProtocol.ReadLogsScript" />), where Python sends one
    ///     <c>GET</c> for the counter and one per record. In a cluster, where the keys span hash slots, the records are asked for one by
    ///     one, but a hundred at a time without waiting in between. Either way the read ends at the counter value it saw first and applies
    ///     Python's rule for a corrupt record: only the last one may be incomplete.
    /// </remarks>
    public override IEnumerable<OrderedDict<string, object?>> ReadLogs(int logNumberFrom)
    {
        var tail = new JournalTail(logNumberFrom);
        return _scripted ? ReadByScript(tail, sameHistory: false) : ReadByKey(tail, repair: false);
    }

    /// <inheritdoc />
    /// <remarks>
    ///     On a standalone server the records of one call go out together (<see cref="RedisJournalProtocol.AppendLogScript" />), where Python sends
    ///     two commands for each. Without a hash tag a cluster needs two or three per record. An empty append creates the
    ///     counter at -1, as Python's does.
    /// </remarks>
    public override void AppendLogs(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        if (logs.Count == 0)
        {
            Run(_ => _redis.SetIfAbsent(RedisJournalProtocol.LogNumberKey(_prefix), Bytes(RedisJournalProtocol.InitialLogNumber)));
            return;
        }
        List<byte[]> records = Encode(logs);
        if (_scripted)
            AppendByScript(records, tail: null, sign: "", repeated: false, onlyNext: false);
        else
            AppendByKey(records, tail: null);
    }

    // ------------------------------------------------------------------ for JournalStorage

    /// <summary>The watch over the server, shared by all storages on this backend.</summary>
    OutageWatch? IOutageAware.Outages => _watch;

    /// <inheritdoc />
    string IServerJournal.Server => _server;

    /// <inheritdoc />
    JournalTail? IServerJournal.Remember(int next, string? mark, byte[] anchor)
    {
        int count = Math.Min(next, JournalTail.MarkRecords);
        List<string> keys = Enumerable.Range(next - count, count).Select(number => RedisJournalProtocol.LogKey(_prefix, number)).ToList();
        // Include the first key in the same request. A snapshot and the server's separate mark can be replaced independently.
        if (next > count)
            keys.Add(RedisJournalProtocol.LogKey(_prefix, 0));
        byte[]?[] records = count == 0 ? [] : Run(_ => _redis.GetMany(keys));
        int gap = Array.FindLastIndex(records, count - 1, count, record => record is null);
        // In a cluster whose keys are spread over the nodes a record may be missing for a moment, or for good; Compare looks after that.
        if (gap >= 0 && _scripted)
            throw new JournalRewoundException();
        var tail = new JournalTail(next - count + gap + 1, next > count ? records[count] : null);
        for (int i = gap + 1; i < count; i++)
            tail.Add(records[i]!);
        // Missing records still go through failover recovery. Two present but different records disqualify the cache.
        if (tail.SnapshotAnchor() is { } actual && !actual.AsSpan().SequenceEqual(anchor))
            return null;
        // A mark for another number was left behind by a snapshot that a worker of an older version has replaced since. That one has no mark of its
        // own, and is believed.
        if (count > 0 && mark?.Split(' ') is [var number, var hash]
            && number == next.ToString(CultureInfo.InvariantCulture) && hash != tail.Mark)
            throw new JournalRewoundException();
        return tail;
    }

    /// <inheritdoc />
    IEnumerable<OrderedDict<string, object?>> IServerJournal.ReadOn(JournalTail tail)
        => _scripted ? ReadByScript(tail, sameHistory: true) : ReadByKey(tail, repair: true);

    /// <inheritdoc />
    bool IServerJournal.Append(IReadOnlyList<OrderedDict<string, object?>> logs, JournalTail tail, string sign, bool repeated, bool onlyNext)
    {
        List<byte[]> records = Encode(logs);
        if (_scripted)
            return AppendByScript(records, tail, sign, repeated, onlyNext);
        // Nothing can be compared and written in one step here, but a look right before keeps nearly every other writer out.
        if (onlyNext && Run(_ => Counter()) != tail.Next - 1)
            return false;
        AppendByKey(records, tail);
        return true;
    }

    /// <inheritdoc />
    void IServerJournal.WaitForOthers()
    {
        BeginQuietTime();
        WaitQuietly();
    }

    /// <inheritdoc />
    IDisposable IServerJournal.TakeTurnToRepair()
    {
        // A single repair record can look exactly like the final append to the
        // read-back optimization. Hold the operation through the entire replay
        // and its retries. Dispose will release it after the caller's own write.
        if (StudyOperationScope.Current is Operation operation && operation.Owner == this)
        {
            operation.Publishing = false;
            operation.ReadBack = null;
        }
        string key = RedisJournalProtocol.RepairKey(_prefix);
        byte[] token = Bytes(Guid.NewGuid().ToString("N"));
        long since = _clock.Now;
        while (!Says(Run(_ => _redis.Evaluate(RedisJournalProtocol.TakeTurnScript, Route(key), Bytes(key), token, Bytes(60_000))), "ok"))
        {
            // A turn ends after a minute even when its worker has died, so this is only for a server that forgets lifetimes.
            if (_clock.Since(since) > TimeSpan.FromSeconds(90))
                break;
            Sleep(TimeSpan.FromSeconds(0.1 + 0.3 * _clock.Chance()));
        }
        return new Turn(this, key, token);
    }

    /// <inheritdoc />
    void IServerJournal.CheckServer()
    {
        if (Interlocked.Exchange(ref _serverChecked, 1) == 0 && EvictionPolicy() is { } policy)
            _logger.Warning(
                $"{_server} throws away keys of its own choice when its memory is full (maxmemory-policy {policy}), and parts of a study can be " +
                "among them. Set the policy to noeviction, or keep studies on a server that is not used as a cache.");
    }

    /// <inheritdoc />
    Exception IServerJournal.CannotOpen(Exception failure) => _redis.CannotOpen(_server, failure);

    // ------------------------------------------------------------------ on one node

    /// <summary>Reads on in batches through <see cref="RedisJournalProtocol.ReadLogsScript" />.</summary>
    /// <param name="tail">The memory of what was read; it grows.</param>
    /// <param name="sameHistory">
    ///     Whether the server must still have what was read before. A caller who only gives a number has read nothing, and gets nothing when
    ///     the journal does not reach it.
    /// </param>
    /// <returns>The decoded records, in log order.</returns>
    /// <exception cref="JournalRewoundException">The server has another history, and it could not be repaired here.</exception>
    /// <exception cref="NumSharp.ValueError">A nonfinal journal record contains malformed JSON.</exception>
    /// <exception cref="StorageInternalError">The server has thrown away a part of the journal.</exception>
    private IEnumerable<OrderedDict<string, object?>> ReadByScript(JournalTail tail, bool sameHistory)
    {
        if (sameHistory && StudyOperationScope.Current is Operation operation && operation.Owner == this
            && operation.Checked is { } position)
        {
            operation.Checked = null;
            if (tail.Next == position.Next && tail.Mark == position.Mark)
                yield break;
        }
        long? last = null;
        while (ReadBatch(tail, last, sameHistory) is { } reply)
        {
            // The first call reads up to the counter's current value and reports it; the later ones stop at that value,
            // so the read ends where Python's would, however many records other workers append meanwhile.
            last ??= Number(reply[1]);
            for (int i = 3; i < reply.Length; i++)
            {
                if (!TryParse(reply[i], tail.Next, last.Value, out var log))
                    yield break;
                tail.Add(reply[i]);
                yield return log;
            }
            if (tail.Next > last)
                yield break;
            if (Says(reply, "hole"))
            {
                byte[] record = WaitForRecord(tail.Next, last.Value, repair: sameHistory);
                if (!TryParse(record, tail.Next, last.Value, out var log))
                    yield break;
                tail.Add(record);
                yield return log;
                if (tail.Next > last)
                    yield break;
            }
        }
    }

    /// <summary>Reads one batch, after putting back what the server has lost and this backend's caller still remembers.</summary>
    /// <param name="tail">The memory of what was read.</param>
    /// <param name="last">The number to read up to; null for the counter's value.</param>
    /// <param name="sameHistory">See <see cref="ReadByScript" />.</param>
    /// <returns>The script's reply; null when the journal does not reach the number to read from.</returns>
    /// <exception cref="JournalRewoundException">The server has another history, and it could not be repaired here.</exception>
    /// <exception cref="StorageInternalError">The server has thrown away a part of the journal.</exception>
    private byte[][]? ReadBatch(JournalTail tail, long? last, bool sameHistory)
    {
        while (true)
        {
            var operation = StudyOperationScope.Current as Operation;
            byte[]? expected = sameHistory && operation?.Owner == this ? operation.ReadBack : null;
            byte[][] reply = Run(_ => _pace.Transfer(bytes =>
            {
                byte[][] args = [Bytes(_prefix), Bytes(tail.Next), Bytes(tail.Mark),
                    Bytes(RedisJournalProtocol.ReadLogsBatchLimit), last is null ? [] : Bytes(last.Value), Bytes(bytes)];
                return expected is null
                    ? _redis.Evaluate(RedisJournalProtocol.ReadLogsScript, _route, args)
                    : _redis.Evaluate(ReadAndRelease, _route, [.. args, operation!.Key, operation.Token, expected]);
            }, size: parts => parts.Sum(part => part.Length)));
            if (expected is not null)
            {
                operation!.ReadBack = null;
                operation.Released = Says(reply, "released");
            }
            if (Says(reply, "rewound"))
            {
                if (!sameHistory)
                    return null;
                if (!PutBack(tail, Number(reply[1])))
                    throw new JournalRewoundException();
                continue;
            }
            if (Says(reply, "torn"))
                throw Torn(Number(reply[1]), EvictionPolicy());
            if (reply[2].Length > 0)
                _logger.Warning($"{_server} had lost the journal's counter, but none of its records. The counter has been corrected.");
            return reply;
        }
    }

    /// <summary>Appends records through <see cref="RedisJournalProtocol.AppendLogScript" />, in one step as far as they fit into a request.</summary>
    /// <param name="records">The records as they are stored.</param>
    /// <param name="tail">What the caller has read; null for a caller who has read nothing and wants no test.</param>
    /// <param name="sign">By what a single record is recognized that another worker has put back in its own words; empty for nothing.</param>
    /// <param name="repeated">Whether the records may be in the journal already before the first attempt made here.</param>
    /// <param name="onlyNext">Whether to write nothing once somebody else has written since <paramref name="tail" /> was read on.</param>
    /// <returns><c>false</c> when somebody has, so that the records, or the last requests of many, were not written.</returns>
    /// <exception cref="JournalRewoundException">The server has another history, and it could not be repaired here.</exception>
    /// <exception cref="StorageInternalError">The server has thrown away a part of the journal.</exception>
    private bool AppendByScript(List<byte[]> records, JournalTail? tail, string sign, bool repeated, bool onlyNext)
    {
        int written = 0;
        foreach (List<byte[]> batch in InBatches(records))
        {
            while (true)
            {
                if (tail is not null)
                    WaitQuietly();
                byte[][] reply = Run(attempt =>
                {
                    // Of these the second attempt after a lost answer is refused as well. The caller reads on then, and finds them.
                    if (onlyNext)
                        return _redis.Evaluate(
                            RedisJournalProtocol.AppendLogScript, _route,
                            [Bytes(_prefix), Bytes(tail!.Next), Bytes(tail.Mark), Bytes("exact"), Bytes(tail.Next - 1 + written), .. batch]);
                    // An answer may have been lost, so the records may be there already. That stays true when the journal is put back in between:
                    // somebody may have read them before they were lost. A caller who has read nothing cannot say from where on to look; ten
                    // thousand records are more than a fleet writes in the time that an attempt takes.
                    repeated |= attempt > 0;
                    bool look = repeated || (tail is not null && _redis.RepeatsCommands);
                    long from = tail?.Next ?? (look ? Math.Max(0, Counter() - 10_000) : 0);
                    if (StudyOperationScope.Current is Operation operation && operation.Owner == this)
                        return _redis.Evaluate(GuardedAppend, _route,
                            [Bytes(_prefix), Bytes(from), Bytes(tail?.Mark ?? ""), Bytes(look ? "again" : ""), Bytes(sign),
                                .. batch, operation.Key, operation.Token]);
                    return _redis.Evaluate(
                        RedisJournalProtocol.AppendLogScript, _route,
                        [Bytes(_prefix), Bytes(from), Bytes(tail?.Mark ?? ""), Bytes(look ? "again" : ""), Bytes(sign), .. batch]);
                });
                if (Says(reply, "lost"))
                    throw Operation.Lost();
                if (Says(reply, "torn"))
                    throw Torn(Number(reply[1]), EvictionPolicy());
                if (Says(reply, "moved"))
                    return false;
                if (Says(reply, "rewound"))
                {
                    if (tail is null)
                        continue; // the counter moved between the two commands of a repeated attempt
                    if (!PutBack(tail, Number(reply[1])))
                        throw new JournalRewoundException();
                    continue;
                }
                long number = Number(reply[1]) - batch.Count;
                if (StudyOperationScope.Current is Operation { Publishing: true } owner && owner.Owner == this
                    && tail?.Next == number + 1 && records.Count == 1 && records[0].Length <= 4096)
                    owner.ReadBack = records[0];
                foreach (byte[] record in batch)
                    tail?.Expect(++number, record);
                written += batch.Count;
                break;
            }
        }
        return true;
    }

    /// <summary>The counter's present value, without waiting or repairing anything.</summary>
    /// <returns>The last record's number; -1 when there is none.</returns>
    private long Counter() => _redis.Get(RedisJournalProtocol.LogNumberKey(_prefix)) is { } value ? Number(value) : -1;

    // ------------------------------------------------------------------ lost records

    /// <summary>
    ///     Puts records back that the server has lost, exactly as they were, so that the journal is again the one that every worker knows.
    /// </summary>
    /// <param name="tail">The memory of what was read.</param>
    /// <param name="last">The last record that the server has.</param>
    /// <returns>
    ///     <c>true</c> when it is worth asking the server again: the records are back, or other workers have had their time to put them back.
    ///     <c>false</c> when the journal has gone another way, or when nothing is put back because waiting for outages is switched off.
    /// </returns>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private bool PutBack(JournalTail tail, long last)
    {
        if (_watch.Tolerance == TimeSpan.Zero)
            return false; // the storage decides: a worker at work ends, and one that starts reads what the server has
        BeginQuietTime();
        if (TryPutBack(tail, last))
            return true;
        // This worker does not remember enough, or somebody was quicker with a new record. Another worker may still complete the journal.
        return WaitQuietly();
    }

    /// <summary>Notes that the server has lost records, so that nothing new is written for a while (<see cref="QuietTime" />).</summary>
    private void BeginQuietTime()
    {
        long now = _clock.Now, until = Volatile.Read(ref _quietUntil);
        // One loss is met by several operations; only a later one is another loss, which gets a quiet time of its own.
        if (until == 0 || Stopwatch.GetElapsedTime(until, now) > QuietTime * 5)
            Interlocked.CompareExchange(ref _quietUntil, now + (long)(QuietTime.TotalSeconds * Stopwatch.Frequency), until);
    }

    /// <summary>Puts the remembered records back after the last one that the server has.</summary>
    /// <param name="tail">The memory of what was read.</param>
    /// <param name="last">The last record that the server has.</param>
    /// <returns><c>false</c> when they do not follow on what the server has.</returns>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private bool TryPutBack(JournalTail tail, long last)
    {
        if (last >= tail.Next - 1)
            return false; // nothing is missing, but the last record read is another one now
        int count = 0;
        while (last < tail.Next - 1)
        {
            // The records before the first one to put back must be those that were read, or the two histories have parted earlier.
            if (last >= 0 ? last < tail.First : tail.First > 0)
                return false;
            var batch = new List<byte[]>();
            for (int bytes = 0, number = (int)last + 1;
                 number < tail.Next && batch.Count < RedisJournalProtocol.ReadLogsBatchLimit && bytes < AppendBytes; number++)
            {
                tail.TryGet(number, out byte[] record);
                batch.Add(record);
                bytes += record.Length;
            }
            long first = last + 1;
            string mark = last < 0 ? "" : tail.MarkAt(last);
            byte[][] reply = Run(_ => _redis.Evaluate(
                RedisJournalProtocol.AppendLogScript, _route, [Bytes(_prefix), Bytes(first), Bytes(mark), Bytes("exact"), Bytes(last), .. batch]));
            if (Says(reply, "ok"))
                count += batch.Count;
            else if (!Says(reply, "moved")) // moved: another worker puts the same records back
                return false;
            last = Number(reply[1]);
        }
        if (count > 0)
        {
            string lost = count == 1 ? "last record" : string.Create(CultureInfo.InvariantCulture, $"last {count} records");
            _logger.Warning(
                $"{_server} has come back without the {lost} of the journal, as after a failover to a replica that was behind, or a " +
                $"restart from an older copy. {(count == 1 ? "It has" : "They have")} been put back from this worker's memory.");
        }
        return true;
    }

    /// <summary>Waits until the quiet time after a loss is over.</summary>
    /// <returns><c>false</c> when it was over already.</returns>
    /// <exception cref="OperationCanceledException">The run was told to stop meanwhile.</exception>
    private bool WaitQuietly()
    {
        long until = Volatile.Read(ref _quietUntil);
        if (until == 0)
            return false;
        TimeSpan left = Stopwatch.GetElapsedTime(_clock.Now, until);
        if (left <= TimeSpan.Zero)
            return false;
        Sleep(left);
        return true;
    }

    // ------------------------------------------------------------------ missing records

    /// <summary>
    ///     Waits for a record whose number has been given out, as Python's reader does, but not for ever: the writer may have died between
    ///     taking the number and writing the record, and every worker would stand still for it.
    /// </summary>
    /// <param name="number">The record that does not exist.</param>
    /// <param name="last">The last record of this read.</param>
    /// <param name="repair">Only a storage following the journal may fill an abandoned reservation.</param>
    /// <returns>The record's bytes.</returns>
    /// <exception cref="TimeoutException">A direct read reached its deadline with the record still missing.</exception>
    /// <exception cref="StorageInternalError">Records are missing because the server has thrown them away.</exception>
    /// <exception cref="OperationCanceledException">The run was told to stop meanwhile.</exception>
    /// <remarks>
    ///     For a storage, after fifteen seconds the place is filled with a record that says nothing. That is longer than a writer waits between two attempts, so one
    ///     that is alive has written by then; should it come later, it finds the place taken and its record gets another number. Workers in
    ///     Python Optuna skip the filling like any record about a study that does not exist.
    /// </remarks>
    private byte[] WaitForRecord(long number, long last, bool repair)
    {
        string key = RedisJournalProtocol.LogKey(_prefix, number);
        TimeSpan limit = repair ? FillAfter : TimeSpan.FromSeconds(10);
        long since = _clock.Now;
        bool looked = false;
        for (double pause = 0.1; ; pause = Math.Min(pause * 2, 2))
        {
            if (Run(_ => _redis.Get(key)) is { } record)
                return record;
            TimeSpan waited = _clock.Since(since);
            if (!looked && waited > LookAfter)
            {
                looked = true;
                ThrowIfTorn(number, last);
                _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                    $"Record {number} of the journal is missing in {_server}. Its writer has taken the number, and may be waiting for its own " +
                    $"connection; this worker waits for it for {OutageWatch.Text(limit)}."));
            }
            if (!repair)
            {
                TimeSpan remaining = limit - waited;
                if (remaining <= TimeSpan.Zero)
                    throw new TimeoutException($"Redis journal record {number} was still missing after 10 seconds. Replay stopped at the gap.");
                Sleep(TimeSpan.FromSeconds(Math.Min(pause, remaining.TotalSeconds)));
                continue;
            }
            if (waited > limit)
            {
                byte[] nothing = Bytes(PyJson.Dumps(new OrderedDict<string, object?>
                {
                    ["op_code"] = (int)JournalOperation.SetStudyUserAttr,
                    ["worker_id"] = "optunasharp",
                    ["study_id"] = -1,
                    ["user_attr"] = new OrderedDict<string, object?> { ["optunasharp:missing_record"] = number },
                }));
                if (!Run(_ => _redis.SetIfAbsent(key, nothing)))
                    continue; // it has come at the last moment
                _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                    $"Record {number} of the journal never came. Its place has been filled, so that the study can go on; a trial of the worker " +
                    $"that should have written it may stay unfinished."));
                return nothing;
            }
            Sleep(TimeSpan.FromSeconds(pause));
        }
    }

    /// <summary>
    ///     Tells a record that is still to come from records that are gone. In a cache that throws away keys any number may be missing, and
    ///     filling their places would shift the numbers of all trials after them.
    /// </summary>
    /// <param name="number">The record that does not exist.</param>
    /// <param name="last">The last record of this read.</param>
    /// <exception cref="StorageInternalError">The server throws keys away, or more records are missing than writers can have left behind.</exception>
    private void ThrowIfTorn(long number, long last)
    {
        string? policy = EvictionPolicy();
        int missing = 0;
        for (long from = number; from <= Math.Min(last, number + 999); from += 100)
        {
            var keys = new List<string>();
            for (long i = from; i <= Math.Min(last, from + 99); i++)
                keys.Add(RedisJournalProtocol.LogKey(_prefix, i));
            missing += Run(_ => _redis.GetMany(keys)).Count(record => record is null);
        }
        if (policy is not null || missing > 100)
            throw Torn(number, policy);
    }

    /// <summary>The error for a journal that the server has thrown a part of away.</summary>
    /// <param name="number">The first missing record.</param>
    /// <param name="policy">The server's eviction policy when it is one that explains it, or null.</param>
    /// <returns>The exception.</returns>
    private StorageInternalError Torn(long number, string? policy)
        => new(string.Create(CultureInfo.InvariantCulture,
            $"{_server} has thrown away a part of the journal with the prefix \"{_prefix}\": record {number} is missing while later ones exist. ")
            + (policy is null
                ? "Has somebody deleted keys, or does the server throw them away when its memory is full (maxmemory-policy)? "
                : $"It does that by itself when its memory is full (maxmemory-policy {policy}). ")
            + "The study in it cannot be read any more. Use another prefix or delete its keys, and set the policy to noeviction.");

    /// <summary>The server's eviction policy, when it is one by which it may throw away any key.</summary>
    /// <returns>For example <c>allkeys-lru</c>; null when no key without a lifetime is in danger, or when the server does not say.</returns>
    private string? EvictionPolicy()
    {
        try
        {
            string? policy = null;
            bool limited = false;
            byte[][] info = _redis.Evaluate(RedisJournalProtocol.MemoryInfoScript, Route(RedisJournalProtocol.LogNumberKey(_prefix)));
            foreach (string line in Encoding.UTF8.GetString(info[0]).Split('\n'))
            {
                if (line.StartsWith("maxmemory_policy:", StringComparison.Ordinal))
                    policy = line["maxmemory_policy:".Length..].Trim();
                else if (line.StartsWith("maxmemory:", StringComparison.Ordinal))
                    limited = line["maxmemory:".Length..].Trim() != "0";
            }
            return limited && policy is not null && policy.StartsWith("allkeys", StringComparison.Ordinal) ? policy : null;
        }
        catch (Exception e) when (e is not (OutOfMemoryException or ObjectDisposedException))
        {
            return null; // INFO is not for everybody, and an outage is met by the next command that matters
        }
    }

    // ------------------------------------------------------------------ helpers

    /// <summary>Runs a command, and runs it again as long as the server is away.</summary>
    /// <typeparam name="T">The command's result.</typeparam>
    /// <param name="command">The command; gets the number of attempts before this one. It must be safe to repeat.</param>
    /// <returns>The first successful attempt's result.</returns>
    /// <exception cref="Exception">The last attempt's failure, when it is no outage or the time is up.</exception>
    private T Run<T>(Func<int, T> command)
        => _watch.Run(
            attempt =>
            {
                if (attempt == 0)
                    return command(0);
                // The first repetition uses the connection there is, because most failures are over by then.
                if (attempt > 1 && _suspect)
                {
                    _suspect = false;
                    _redis.Renew();
                }
                // While the server is away a command can take as long as the client's time limit. Python's other threads must be able to
                // run meanwhile, so a repetition gives the GIL up like the pauses in between.
                T result = default!;
                MonitorGate.Wait(() => result = command(attempt));
                return result;
            },
            failure =>
            {
                StorageFailure kind = _redis.Classify(failure);
                if (kind == StorageFailure.Outage && (failure is TimeoutException || RedisFailures.IsReadOnly(failure)))
                    _suspect = true;
                return kind;
            });

    /// <summary>Makes a pause that ends early, with an exception, when the run is told to stop.</summary>
    /// <param name="length">The pause.</param>
    /// <exception cref="OperationCanceledException">The run was told to stop.</exception>
    private void Sleep(TimeSpan length)
    {
        if (!_clock.Sleep(length))
            throw new OperationCanceledException($"The run was stopped while it waited for {_server}.");
    }

    /// <summary>Whether a prefix keeps all keys of a journal on one node of a cluster: a node is chosen by what stands in the first braces.</summary>
    /// <param name="prefix">The prefix.</param>
    /// <returns><c>true</c> when the braces are complete and not empty.</returns>
    private static bool HasHashTag(string prefix)
    {
        int open = prefix.IndexOf('{');
        return open >= 0 && prefix.IndexOf('}', open) > open + 1;
    }

    /// <summary>The key to route a script by that uses a single key.</summary>
    /// <param name="key">The key.</param>
    /// <returns>The key in a cluster, null on a single server.</returns>
    private string? Route(string key) => _useCluster ? key : null;

    /// <summary>Encodes records as they are stored: Python's JSON text, which is pure ASCII.</summary>
    /// <param name="logs">The records.</param>
    /// <returns>Their bytes.</returns>
    /// <exception cref="NumSharp.TypeError">A value has no JSON representation.</exception>
    private static List<byte[]> Encode(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        var records = new List<byte[]>(logs.Count);
        foreach (var log in logs)
            records.Add(Bytes(PyJson.Dumps(log)));
        return records;
    }

    /// <summary>Splits records into requests of a size that the script and the line can take.</summary>
    /// <param name="records">The records.</param>
    /// <returns>The batches; a single large record is a batch of its own.</returns>
    private static IEnumerable<List<byte[]>> InBatches(List<byte[]> records)
    {
        var batch = new List<byte[]>();
        int bytes = 0;
        foreach (byte[] record in records)
        {
            if (batch.Count > 0 && (batch.Count == RedisJournalProtocol.ReadLogsBatchLimit || bytes + record.Length > AppendBytes))
            {
                yield return batch;
                (batch, bytes) = (new List<byte[]>(), 0);
            }
            batch.Add(record);
            bytes += record.Length;
        }
        yield return batch;
    }

    /// <summary>Decodes one record, applying Python's rule that only the read's last record may be incomplete.</summary>
    /// <param name="record">The record as Redis returned it.</param>
    /// <param name="number">The record's log number.</param>
    /// <param name="last">The last log number of this read.</param>
    /// <param name="log">The decoded record when this returns <c>true</c>.</param>
    /// <returns><c>false</c> when the last record is incomplete, which ends the read as in Python.</returns>
    /// <exception cref="NumSharp.ValueError">A record other than the last contains malformed JSON.</exception>
    private static bool TryParse(byte[] record, long number, long last, out OrderedDict<string, object?> log)
    {
        try
        {
            // PyJson's value or error, read from the bytes without a string decode first (plan 10, item 2.7).
            log = (OrderedDict<string, object?>)PyJsonUtf8.Loads(record)!;
            return true;
        }
        catch (ValueError)
        {
            // Only the final record may still be incomplete; corruption earlier in the journal cannot be deferred
            // without changing the replayed sequence of storage operations.
            if (number != last)
                throw;
            log = null!;
            return false;
        }
    }

    /// <summary>Whether a script's reply begins with a word.</summary>
    /// <param name="reply">The reply.</param>
    /// <param name="word">The word.</param>
    /// <returns><c>true</c> when it does.</returns>
    private static bool Says(byte[][] reply, string word) => reply[0].AsSpan().SequenceEqual(Encoding.ASCII.GetBytes(word));

    /// <summary>A text as Redis stores it.</summary>
    /// <param name="text">The text.</param>
    /// <returns>Its UTF-8 bytes.</returns>
    private static byte[] Bytes(string text) => Encoding.UTF8.GetBytes(text);

    /// <summary>A number as Redis stores it.</summary>
    /// <param name="number">The number.</param>
    /// <returns>Its decimal digits.</returns>
    private static byte[] Bytes(long number) => Encoding.ASCII.GetBytes(number.ToString(CultureInfo.InvariantCulture));

    /// <summary>Reads a number from a reply or a value.</summary>
    /// <param name="digits">Its decimal digits.</param>
    /// <returns>The number.</returns>
    /// <exception cref="FormatException">The bytes are no number: somebody else uses the key.</exception>
    private static long Number(byte[] digits) => long.Parse(Encoding.ASCII.GetString(digits), CultureInfo.InvariantCulture);

    /// <summary>
    ///     How many bytes to ask for at a time. A client gives up on a command after five seconds, however much of the reply has arrived by then,
    ///     so what is large is fetched in pieces that take about half a second on the line there is.
    /// </summary>
    /// <param name="journal">The backend, for its clock.</param>
    private sealed class Pace(JournalRedisBackend journal)
    {
        private const int Least = 64 * 1024;
        private const int Most = 4 * 1024 * 1024;
        private volatile int _bytes = 256 * 1024;

        /// <summary>Makes one transfer and learns from the time it takes.</summary>
        /// <typeparam name="T">What is transferred.</typeparam>
        /// <param name="transfer">The transfer; gets the number of bytes to ask for.</param>
        /// <param name="size">The size of the result.</param>
        /// <returns>The transfer's result.</returns>
        /// <exception cref="Exception">The transfer has failed; the next one is smaller, in case the size was the reason.</exception>
        public T Transfer<T>(Func<int, T> transfer, Func<T, int> size)
        {
            int bytes = _bytes;
            long started = journal._clock.Now;
            T result;
            try
            {
                result = transfer(bytes);
            }
            catch
            {
                _bytes = Math.Max(Least, bytes / 2);
                throw;
            }
            double seconds = journal._clock.Since(started).TotalSeconds;
            if (seconds > 1)
                _bytes = Math.Max(Least, bytes / 2);
            else if (seconds < 0.25 && size(result) >= bytes)
                _bytes = Math.Min(Most, bytes * 2); // a small result says nothing about the line
            return result;
        }
    }

    /// <summary>This worker's turn to repair the journal.</summary>
    /// <param name="journal">The backend.</param>
    /// <param name="key">The key of the turn.</param>
    /// <param name="token">What marks it as this worker's.</param>
    private sealed class Turn(JournalRedisBackend journal, string key, byte[] token) : IDisposable
    {
        /// <summary>Ends the turn. When the server is away just now, it ends by itself.</summary>
        public void Dispose()
        {
            try
            {
                journal._redis.Evaluate(RedisJournalProtocol.EndTurnScript, journal.Route(key), Bytes(key), token);
            }
            catch (Exception e) when (journal._redis.Classify(e) == StorageFailure.Outage || RedisFailures.IsRefused(e))
            {
                // Its lifetime runs out within a minute.
            }
        }
    }
}
