using System.Globalization;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The on-the-wire Redis journal protocol shared by every client backend: the key layout, the Lua scripts, and the
///     snapshot keys and intervals. Together with the one implementation that uses them (<see cref="JournalRedisBackend" />)
///     these constants keep the three client backends — StackExchange / NRedisStack / ServiceStack — byte-identical
///     against the same Redis, and byte-compatible with Python Optuna's <c>JournalRedisBackend</c>.
/// </summary>
/// <remarks>
///     <para>
///         Everything Python Optuna reads or writes is unchanged: the counter and record keys, the record bytes and
///         the zero-based numbering. Three additions are OptunaSharp's own and invisible to Python workers on the same
///         journal: <see cref="ReadLogsScript" />, which fetches the counter and a batch of records in one round trip instead of
///         one round trip each; <see cref="OwnSnapshotKey" />, a snapshot key of its own so the two languages stop overwriting
///         each other's snapshot (both plan 10, item 2.2); and <see cref="RepairKey" />, which exists only while a worker puts
///         records back that the server has lost.
///     </para>
/// </remarks>
public static class RedisJournalProtocol
{
    /// <summary>The integer log-number counter key: <c>{prefix}:log_number</c>.</summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshot.</param>
    /// <returns>The namespaced Redis journal-counter key.</returns>
    public static string LogNumberKey(string prefix) => $"{prefix}:log_number";

    /// <summary>The key of log <paramref name="logNumber" />: <c>{prefix}:log:{n}</c>.</summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshot.</param>
    /// <param name="logNumber">The zero-based sequence number of the journal entry.</param>
    /// <returns>The namespaced Redis key for the requested journal record.</returns>
    public static string LogKey(string prefix, long logNumber) => string.Create(CultureInfo.InvariantCulture,
        $"{prefix}:log:{logNumber}");

    /// <summary>
    ///     Python Optuna's snapshot key, <c>{prefix}:snapshot</c>, where Python stores a pickle of its replay state.
    ///     OptunaSharp no longer writes it; it looks there only while its own key is empty, for a snapshot of its own
    ///     an older version saved there (see <see cref="OwnSnapshotKey" />).
    /// </summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshot.</param>
    /// <returns>The namespaced Redis snapshot key Python Optuna uses.</returns>
    public static string SnapshotKey(string prefix) => $"{prefix}:snapshot";

    /// <summary>
    ///     OptunaSharp's own snapshot key, <c>{prefix}:snapshot:optunasharp</c>, which holds its replay state: the binary
    ///     v2 format since plan 10, item 2.7, or the v1 JSON an older OptunaSharp saved, which still restores.
    /// </summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshots.</param>
    /// <returns>The namespaced Redis key of OptunaSharp's snapshot.</returns>
    /// <remarks>
    ///     Python pickles its replay state and OptunaSharp writes its own format. While both used <see cref="SnapshotKey" />, each
    ///     language's new workers on a mixed fleet found the other's bytes, logged
    ///     <c>Failed to restore `JournalStorageReplayResult`.</c>, and replayed the whole journal. With a key each, a
    ///     cold start of either language restores its own latest snapshot and reads only the records after it, and
    ///     Python's key is again Python's alone (the owner's decision, 2026-11-07).
    /// </remarks>
    public static string OwnSnapshotKey(string prefix) => $"{prefix}:snapshot:optunasharp";

    /// <summary>
    ///     The key that tells from which history <see cref="OwnSnapshotKey" />'s snapshot was taken: the number of the first record that it does not
    ///     contain, and the mark of the last ones that it does (<see cref="AppendLogScript" />).
    /// </summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshots.</param>
    /// <returns>The namespaced Redis key of the mark.</returns>
    public static string SnapshotMarkKey(string prefix) => OwnSnapshotKey(prefix) + ":mark";

    /// <summary>
    ///     Whether <paramref name="snapshot" />, read from Python's key, can be a snapshot an older OptunaSharp saved
    ///     there: those were v1 JSON, which starts with <c>{</c>, where a Python pickle (protocol 2 or later) starts with
    ///     the byte <c>0x80</c>. OptunaSharp's binary v2 snapshots only ever go to <see cref="OwnSnapshotKey" />.
    /// </summary>
    /// <param name="snapshot">Bytes read from a snapshot key.</param>
    /// <returns><c>true</c> when the bytes may be an OptunaSharp snapshot; the journal storage still checks its format.</returns>
    /// <remarks>
    ///     A backend applies this to the first byte of <see cref="SnapshotKey" /> (<c>GETRANGE 0 0</c>) before it reads
    ///     the whole value, and again to the whole value: a pickle there is Python's, and handing it on would only make
    ///     the storage log a failed restore before it replays the journal anyway.
    /// </remarks>
    public static bool IsOptunaSharpSnapshot(byte[] snapshot) => snapshot.Length > 0 && snapshot[0] == (byte)'{';

    /// <summary>
    ///     The snapshot interval the backends give a journal storage on a standalone server
    ///     (<c>IJournalSnapshotInterval.DefaultSnapshotInterval</c>): Optuna's 100, one OptunaSharp snapshot every 100
    ///     study or trial ids.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         The owner's choice of 2026-11-07, "Optuna's 100 everywhere", after the binary snapshot of plan 10, item 2.7.
    ///         Measured at 20,000 two-parameter trials (Release build, local Redis): a cold start took 109 ms at an interval
    ///         of 100, 170 ms at 1000 and 927 ms with no snapshot, and the writer took 9.76 ms per trial at 100 against
    ///         10.74 with no snapshot, the same within noise, since a snapshot of that study saves in about 20 ms.
    ///     </para>
    ///     <para>
    ///         It was 1000 from item 2.2 until then, chosen from measurements later found to come from builds with the JIT
    ///         optimizer off (an interval of 100 had looked 48% slower for the writer). The constant stays apart from
    ///         <see cref="ClusterSnapshotInterval" /> so the two read modes can diverge again if measurements call for it.
    ///     </para>
    /// </remarks>
    public const int StandaloneSnapshotInterval = 100;

    /// <summary>
    ///     The snapshot interval the backends give a journal storage in cluster mode: Optuna's 100.
    /// </summary>
    /// <remarks>
    ///     In cluster mode a reader fetches every record with its own <c>GET</c>, as Python does, so the records after a
    ///     snapshot cost a round trip each. Measured on 2026-11-07 at 20,000 trials (Release build, local Redis): a cold
    ///     start took 0.43 s with a snapshot every 100 ids, 3.3 s with one every 1000, and 70.8 s with none.
    /// </remarks>
    public const int ClusterSnapshotInterval = 100;

    /// <summary>
    ///     The key that says whose turn it is to repair the journal after the server has lost records, <c>{prefix}:repair</c>. It is
    ///     written with a lifetime of a minute and removed at the end of the turn, so there is none in a healthy journal.
    /// </summary>
    /// <param name="prefix">The journal key namespace, shared by its counter, log records, and snapshots.</param>
    /// <returns>The namespaced Redis key of the turn.</returns>
    public static string RepairKey(string prefix) => $"{prefix}:repair";

    /// <summary>The initial counter value written by SETNX before the first append (first INCR makes it 0).</summary>
    public const long InitialLogNumber = -1;

    // What every script does first: it makes sure that the server still has the history that the caller has read. ARGV[1] is the prefix,
    // ARGV[2] the number of the first record that the caller has not read, ARGV[3] the mark of the records before it: how many of them it covers and
    // the SHA-1 of their bytes in a row, "3:da39a3...", or empty when the caller does not know them. Of a long record the first 1,024 bytes and the last
    // 64 count, and only those are loaded, because this happens at every operation of every worker. A replica that took its master's place without
    // the last records fails this test, whatever has been written to it since.
    //
    // The second part is for a counter that is behind its records or gone. That is no failover, because a replica gets the counter
    // together with the record, but a cache that throws away keys to make room. As long as no record is missing the counter can be found
    // again; a record behind a gap means that the server has thrown away a part of the study as well.
    /// <summary>Common history validation for journal reads, writes and operation grants.</summary>
    internal const string CheckHistory =
        """
        local function key(i) return string.format('%s:log:%d', ARGV[1], i) end
        local function text(i) return string.format('%d', i) end
        local counter = string.format('%s:log_number', ARGV[1])
        local first, raised = tonumber(ARGV[2]), ''
        local last = tonumber(redis.call('get', counter) or '-1')
        if first > 0 then
          local count, mark = string.match(ARGV[3], '^(%d+):(%x+)$')
          local row = {}
          for i = first - (count or 1), first - 1 do
            local record = redis.call('getrange', key(i), 0, 1024)
            if record == '' then return {'rewound', text(last)} end
            if #record > 1024 then record = string.sub(record, 1, 1024) .. redis.call('getrange', key(i), -64, -1) end
            row[#row + 1] = record
          end
          if mark and redis.sha1hex(table.concat(row)) ~= mark then return {'rewound', text(last)} end
        end
        if last < first - 1 or last < 0 then
          local found = first - 1
          while redis.call('get', key(found + 1)) do found = found + 1 end
          for i = found + 2, found + 1000 do
            if redis.call('get', key(i)) then return {'torn', text(found + 1)} end
          end
          if found > last then
            redis.call('set', counter, text(found))
            last, raised = found, '1'
          end
        end

        """;

    /// <summary>
    ///     The append script. Like Optuna's it numbers a record with <c>INCR</c> and stores it in the same step, so that nobody ever sees
    ///     a number without its record; it takes several records at once, and refuses to add to a history that the writer has not read.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         <c>ARGV</c>: the prefix; the first number the writer has not read, and the mark of the records before it, which is how many it
    ///         covers and the SHA-1 of their bytes in a row, of a long record its beginning and its end (empty: not known); how, and an
    ///         argument for that; then the records. The reply is
    ///         <c>ok</c> and the last record's number; <c>rewound</c> when the server's history is another one, and <c>torn</c> when records are
    ///         missing in it; nothing is written then.
    ///     </para>
    ///     <para>
    ///         How: <c>exact</c> adds the records only when the last one in the journal has the number in the next argument (reply <c>moved</c>
    ///         otherwise): lost records go back under their old numbers, and a repair into the very journal it was worked out from.
    ///         <c>again</c> looks for them among those the writer has not read, before it adds them, because an earlier attempt may have
    ///         reached the journal without the writer hearing of it. Empty for neither.
    ///     </para>
    ///     <para>
    ///         The argument for <c>again</c> is the record's sign. When the server has lost the earlier attempt's record, another worker that had
    ///         read it may have put it back, and then it is not the same bytes any more. A trial's time to the microsecond is still in it,
    ///         so a record that contains the sign counts as the one that is looked for, provided that a repair has written it (its writer's id
    ///         contains <c>-repair</c>): two workers can very well start a trial in the same microsecond. Empty: only the same bytes count.
    ///     </para>
    ///     <para>
    ///         The script derives its keys from the prefix. In a cluster it therefore needs a prefix with a hash tag
    ///         (<c>{study}</c>), which keeps all of a journal's keys on one node. Python sends <c>SETNX</c> for the counter as a
    ///         command of its own before every append; here it costs no round trip.
    ///     </para>
    /// </remarks>
    public const string AppendLogScript = CheckHistory +
        """
        if ARGV[4] == 'exact' and last ~= tonumber(ARGV[5]) then return {'moved', text(last)} end
        if ARGV[4] == 'again' then
          for i = first, last do
            local record = redis.call('get', key(i))
            if record == ARGV[6] or (record and ARGV[5] ~= '' and string.find(record, ARGV[5], 1, true)
              and string.find(record, '-repair', 1, true)) then
              return {'ok', text(i + #ARGV - 6)}
            end
          end
        end
        redis.call('setnx', counter, '-1')
        for i = 6, #ARGV do
          last = redis.call('incr', counter)
          redis.call('set', key(last), ARGV[i])
        end
        return {'ok', text(last)}
        """;

    /// <summary>
    ///     The most records one <see cref="ReadLogsScript" /> call returns. A reader catching up on a long journal
    ///     calls the script again for the next batch.
    /// </summary>
    /// <remarks>
    ///     Redis runs a script on its single command thread, so every other client of the server waits while it runs.
    ///     The cap keeps each call short: without it, a worker joining a journal of a million records with no usable
    ///     snapshot would read every key inside one script and build a reply of hundreds of megabytes. A worker that
    ///     is up to date reads only the records since its last sync, which is one call.
    /// </remarks>
    public const int ReadLogsBatchLimit = 1000;

    /// <summary>
    ///     The script that returns the counter and a batch of records in one round trip, where Python sends one <c>GET</c> for the
    ///     counter and one per record.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         <c>ARGV</c>: the prefix; the first number to read, and the mark of the records before it as in <see cref="AppendLogScript" />;
    ///         the most records to return; the highest number to read, or an empty string for the counter's current value; and the number of
    ///         bytes after which the reply is long enough, so that a journal of large records fits through a slow line before the client's time
    ///         limit.
    ///     </para>
    ///     <para>
    ///         The reply is <c>ok</c>, the highest number there is to read (-1 for an empty journal), a <c>1</c> when the counter had to be
    ///         corrected, and the records in order; with <c>hole</c> in place of <c>ok</c> the record after the last returned one does not exist.
    ///         The counter can lead a record only when a writer in cluster mode shares the prefix, between its <c>INCR</c> and its
    ///         <c>SET</c>, or when the server has thrown the record away. <c>rewound</c> and <c>torn</c> as in <see cref="AppendLogScript" />.
    ///     </para>
    ///     <para>
    ///         A reader passes the highest number of its first call to the following calls, so a read ends where Python's would, at the
    ///         counter value it saw first.
    ///     </para>
    /// </remarks>
    public const string ReadLogsScript = CheckHistory +
        """
        if ARGV[5] ~= '' then last = math.min(last, tonumber(ARGV[5])) end
        local reply, size = {'ok', text(last), raised}, 0
        for i = first, math.min(last, first + tonumber(ARGV[4]) - 1) do
          local record = redis.call('get', key(i))
          if not record then
            reply[1] = 'hole'
            break
          end
          reply[#reply + 1] = record
          size = size + #record
          if size >= tonumber(ARGV[6]) then break end
        end
        return reply
        """;

    // Puts a snapshot in its place. ARGV[4] is the snapshot's key. A small one comes as ARGV[6], with ARGV[5] empty. A large one was sent in parts
    // to the temporary key ARGV[5] and must have the length ARGV[6]: a server that is short of memory may have thrown the parts away, because
    // they have a lifetime.
    private const string PutSnapshot =
        """
        if ARGV[5] == '' then
          redis.call('set', ARGV[4], ARGV[6])
          return {'ok'}
        end
        if redis.call('strlen', ARGV[5]) ~= tonumber(ARGV[6]) then return {'incomplete'} end
        redis.call('rename', ARGV[5], ARGV[4])
        redis.call('persist', ARGV[4])
        return {'ok'}
        """;

    /// <summary>
    ///     Stores a snapshot, provided that the server still has the history it was taken from. Otherwise a worker that has not noticed a
    ///     failover yet could leave a snapshot of the lost history, and new workers would begin with trials that do not exist. The mark of that
    ///     history goes next to it (<see cref="SnapshotMarkKey" />), for a snapshot that outlives a later loss.
    /// </summary>
    internal const string SaveSnapshotScript = CheckHistory + CheckSnapshot +
        """
        if ARGV[5] == '' or redis.call('strlen', ARGV[5]) == tonumber(ARGV[6]) then
          redis.call('set', ARGV[4] .. ':mark', ARGV[2] .. ' ' .. ARGV[3])
        end

        """ + PutSnapshot;

    /// <summary>The same without the test, for a cluster that keeps the snapshot and the records on different nodes.</summary>
    internal const string SwapSnapshotScript = CheckSnapshot + PutSnapshot;

    /// <summary>Do not overwrite a concurrent publication after a lost reply.</summary>
    private const string CheckSnapshot =
        """
        if ARGV[7] == '1' and redis.call('getrange', ARGV[4], 0, 0) ~= '' then return {'superseded'} end

        """;

    /// <summary>
    ///     Makes an empty key that lives for <c>ARGV[2]</c> milliseconds: the one to which the parts of a large snapshot are added, so that an abandoned one
    ///     goes by itself. With one millisecond it takes a key away, for a user who may not delete.
    /// </summary>
    /// <remarks>
    ///     The parts themselves are plain <c>APPEND</c>s. Redis copies the arguments of a script several times, which took 8 ms for each
    ///     megabyte, and nobody else is served meanwhile.
    /// </remarks>
    internal const string EmptyKeyScript = "redis.call('set', ARGV[1], '', 'PX', ARGV[2]) return {'ok'}";

    /// <summary>Takes the turn to repair (<see cref="RepairKey" />) for a worker, unless another one has it. Asking again keeps it.</summary>
    internal const string TakeTurnScript =
        """
        if redis.call('get', ARGV[1]) == ARGV[2] then return {'ok'} end
        if redis.call('set', ARGV[1], ARGV[2], 'NX', 'PX', ARGV[3]) then return {'ok'} end
        return {'wait'}
        """;

    /// <summary>
    ///     Ends a worker's own turn, and never another one's that has begun because this one took too long. It lets the key expire
    ///     instead of deleting it, so that a user who may only do what Python's Optuna needs can do it too.
    /// </summary>
    internal const string EndTurnScript =
        """
        if redis.call('get', ARGV[1]) == ARGV[2] then redis.call('set', ARGV[1], '', 'PX', 1) end
        return {'ok'}
        """;

    /// <summary>
    ///     Asks for the server's memory settings. As a script, because StackExchange.Redis lets an application send <c>INFO</c> only when
    ///     it has asked for administrator commands.
    /// </summary>
    internal const string MemoryInfoScript = "return {redis.call('info', 'memory')}";

    /// <summary>
    ///     Reserves one record position. The receipt and counter share a slot even when the
    ///     records themselves do not. A retry after a dropped answer returns the same number.
    /// </summary>
    internal const string AllocateScript =
        """
        local seen = redis.call('get', ARGV[2])
        if seen then return {seen} end
        local n = redis.call('incr', ARGV[1])
        redis.call('set', ARGV[2], tostring(n), 'PX', ARGV[3])
        return {tostring(n)}
        """;

    /// <summary>Raises the counter of a journal whose keys are spread over a cluster, when a failover has set it back.</summary>
    internal const string RaiseCounterScript =
        """
        local last = redis.call('get', ARGV[1])
        if not last or tonumber(last) < tonumber(ARGV[2]) then redis.call('set', ARGV[1], ARGV[2]) end
        return {'ok'}
        """;
}
