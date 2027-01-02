using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Storages.Journal;

/// <summary>Journal operation codes — Optuna's on-disk values.</summary>
public enum JournalOperation
{
    /// <summary>Creates study metadata and assigns its replay identifier.</summary>
    CreateStudy = 0,
    /// <summary>Removes a study from the replayed study registry.</summary>
    DeleteStudy = 1,
    /// <summary>Updates a study user attribute.</summary>
    SetStudyUserAttr = 2,
    /// <summary>Updates an internal study attribute.</summary>
    SetStudySystemAttr = 3,
    /// <summary>Creates a trial and assigns its replay identifier.</summary>
    CreateTrial = 4,
    /// <summary>Records a parameter and its distribution.</summary>
    SetTrialParam = 5,
    /// <summary>Changes trial state and objective values.</summary>
    SetTrialStateValues = 6,
    /// <summary>Records an objective observation at a step.</summary>
    SetTrialIntermediateValue = 7,
    /// <summary>Updates a trial user attribute.</summary>
    SetTrialUserAttr = 8,
    /// <summary>Updates an internal trial attribute.</summary>
    SetTrialSystemAttr = 9,
    /// <summary>Only supported (written) by Rustuna; skipped on replay.</summary>
    DiscardTrials = 10,
}

/// <summary>
///     Storage class for Journal storage backend.
///     Port of <c>optuna/storages/journal/_storage.py: JournalStorage</c>.
///
///     Journal storage writes a record of every operation to the database as it is executed and
///     at the same time, keeps a latest snapshot of the database in-memory. If the database
///     crashes for any reason, the storage can re-establish the contents in memory by replaying
///     the operations stored from the beginning.
/// </summary>
/// <example>
///     <code>
///     var storage = new JournalStorage(new JournalFileBackend("./optuna_journal_storage.log"));
///     var study = Optuna.CreateStudy(storage: storage);
///     study.Optimize(objective);
///     </code>
///     On Windows, prefer the open lock:
///     <code>
///     var filePath = "./optuna_journal_storage.log";
///     var lockObj = new JournalFileOpenLock(filePath);
///     var storage = new JournalStorage(new JournalFileBackend(filePath, lockObj: lockObj));
///     </code>
/// </example>
public partial class JournalStorage : BaseStorage
{
    /// <summary>Message used when journal replay cannot find a requested record.</summary>
    internal const string NotFoundMsg = "Record does not exist.";
    /// <summary>Format string used when a finished trial is modified.</summary>
    internal const string UnupdatableMsgFormat = "Trial#{0} has already finished and can not be updated.";
    // A heuristic interval number to dump snapshots.
    /// <summary>
    ///     Optuna's <c>SNAPSHOT_INTERVAL</c>, the number of study or trial identifiers between replay snapshots: what a
    ///     storage uses when neither its constructor nor its backend (<see cref="IJournalSnapshotInterval" />) chooses.
    /// </summary>
    internal const int OptunaSnapshotInterval = 100;

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages.journal._storage");

    private readonly string _workerIdPrefix = Guid.NewGuid() + "-";
    private readonly BaseJournalBackend _backend;

    /// <inheritdoc />
    internal override string? CoordinationKey => _backend.CoordinationKey;

    /// <inheritdoc />
    internal override IStorageOperation? AcquireOperation(string operation, int id, CancellationToken stop)
    {
        // Capture a hint for the first read. Never wait for another worker under the journal lock.
        (int Next, string Mark)? cursor = null;
        if (_server is not null && !stop.CanBeCanceled)
        {
            using (MonitorGate.Scope(_threadLock))
                cursor = (_tail.Next, _tail.Mark);
        }
        return _backend.AcquireOperation(operation, id, stop, cursor);
    }

    // Held through every round trip to the backend, and so also while a Redis server is away. A thread that holds Python's GIL gives
    // it up for such a wait and needs it back before it lets go of this lock, so nobody may wait for this lock with the GIL in hand:
    // it is entered through MonitorGate everywhere (docs/THREADING.md, section 7.4).
    private readonly object _threadLock = new();
    private readonly int _snapshotInterval;
    private JournalStorageReplayResult _replayResult;
    private (BaseDistribution Distribution, string Json)? _lastNumericDistribution;

    /// <summary>Restores an optional snapshot and replays the journal to initialize a synchronized storage view.</summary>
    /// <param name="logStorage">Shared process-safe journal backend; its lifetime belongs to the caller.</param>
    /// <param name="snapshotInterval">
    ///     For a backend that stores snapshots (<see cref="IBaseJournalSnapshot" />: the Redis backends), how many study
    ///     or trial ids apart this storage saves one: the worker that creates a study or trial whose id is a multiple of
    ///     this value saves the whole replay state. <c>null</c> (the default) lets the backend choose through
    ///     <see cref="IJournalSnapshotInterval" /> (the Redis backends: Optuna's 100 in both read modes),
    ///     and falls back to Optuna's fixed <c>SNAPSHOT_INTERVAL</c> of 100. Optuna has no such parameter. See the
    ///     remarks for the trade-off; <see cref="SnapshotInterval" /> reports the value this storage uses.
    /// </param>
    /// <remarks>
    ///     <para>
    ///         A storage opened over a journal first restores the latest snapshot and then replays only the records
    ///         written after it, so its cold start reads at most about one interval of records. Each snapshot serializes
    ///         every trial of the journal under this storage's lock, so a snapshot costs more the longer the journal grows,
    ///         and a smaller interval saves one more often. Workers that open and close storages often (the
    ///         <c>optunasharp</c> CLI opens one per command) gain from a snapshot when replaying records is expensive;
    ///         long-lived workers sync incrementally and never read one.
    ///     </para>
    ///     <para>
    ///         Measured on 2026-11-07 at 20,000 two-parameter trials on a standalone Redis server (Release build, with the
    ///         binary snapshot of plan 10, item 2.7), where records are read in batches: a cold start took 109 ms, 170 ms
    ///         and 927 ms at an interval of 100, 1000 and no snapshot, and the writer 9.76 ms per trial at 100 against
    ///         10.74 with no snapshot. In cluster mode, where every record costs a round trip, the same cold start took
    ///         0.43 s, 3.3 s and 70.8 s. A snapshot of that study saves in about 20 ms and restores in about 40 ms.
    ///     </para>
    ///     <para>
    ///         OptunaSharp's snapshots are its own (a binary format, under their own Redis key): Python workers on the
    ///         same journal neither read nor write them, whatever interval either side uses.
    ///     </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="snapshotInterval" /> is below 1.</exception>
    /// <exception cref="ArgumentException">
    ///     <paramref name="snapshotInterval" /> is <c>null</c> and the backend's
    ///     <see cref="IJournalSnapshotInterval.DefaultSnapshotInterval" /> is below 1.
    /// </exception>
    /// <exception cref="System.Exception">The backend cannot load a snapshot, read records, or replay their contents.</exception>
    public JournalStorage(BaseJournalBackend logStorage, int? snapshotInterval = null)
    {
        _snapshotInterval = ResolveSnapshotInterval(logStorage, snapshotInterval);
        _backend = logStorage;
        _server = logStorage as IServerJournal;
        _replayResult = new JournalStorageReplayResult(_workerIdPrefix);

        using (MonitorGate.Scope(_threadLock))
        {
            if (_server is not null)
            {
                Use(_replayResult);
                OpenOnServer(_server);
                return;
            }
            if (_backend is IBaseJournalSnapshot snapshotBackend)
            {
                var snapshot = snapshotBackend.LoadSnapshot();
                if (snapshot is not null)
                    RestoreSnapshot(snapshot, requireAnchor: true);
            }
            SyncWithBackend();
        }
    }

    /// <summary>
    ///     How many study or trial ids apart this storage saves a replay snapshot, resolved once by the constructor: its
    ///     <c>snapshotInterval</c> argument, else the backend's <see cref="IJournalSnapshotInterval.DefaultSnapshotInterval" />,
    ///     else Optuna's 100. Unused when the backend stores no snapshots (it does not implement
    ///     <see cref="IBaseJournalSnapshot" />).
    /// </summary>
    public int SnapshotInterval => _snapshotInterval;

    /// <summary>
    ///     The clock for the times at which trials start and end. A simulation puts in its own, in which two workers do the same thing in the same
    ///     microsecond more often than in life: trials are recognized by these times after a server has lost records.
    /// </summary>
    internal Func<DateTime> UtcNow { get; init; } = static () => DateTime.UtcNow;

    /// <summary>
    ///     Picks the snapshot interval in the constructor's order: the caller's value, the backend's, then Optuna's.
    /// </summary>
    /// <param name="logStorage">The backend, asked through <see cref="IJournalSnapshotInterval" /> when the caller gives no value.</param>
    /// <param name="snapshotInterval">The constructor's argument; <c>null</c> lets the backend choose.</param>
    /// <returns>The interval the storage uses, at least 1.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="snapshotInterval" /> is below 1.</exception>
    /// <exception cref="ArgumentException">
    ///     <paramref name="snapshotInterval" /> is <c>null</c> and the backend's interval is below 1.
    /// </exception>
    private static int ResolveSnapshotInterval(BaseJournalBackend logStorage, int? snapshotInterval)
    {
        if (snapshotInterval is { } chosen)
        {
            // An interval of 0 would divide by zero at the first save, trials later; a negative one would act as its
            // absolute value (C#'s remainder ignores the divisor's sign), which no caller means. Refuse both up front.
            if (chosen < 1)
                throw new ArgumentOutOfRangeException(nameof(snapshotInterval), chosen, "snapshotInterval must be at least 1.");
            return chosen;
        }

        if (logStorage is IJournalSnapshotInterval preferred)
        {
            // Read once: a backend whose answer could change (a derived class computing it) cannot move the interval
            // between the saves of one storage.
            int interval = preferred.DefaultSnapshotInterval;
            if (interval < 1)
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                    $"The backend's DefaultSnapshotInterval must be at least 1, but it is {interval}."), nameof(logStorage));
            return interval;
        }

        return OptunaSnapshotInterval;
    }

    /// <summary>
    ///     Restore the in-memory replay state from a snapshot produced by
    ///     <see cref="JournalStorageReplayResult.Serialize" />.
    ///     [Misaligned] Python snapshots are pickle bytes; OptunaSharp uses its own binary format (v2 since plan 10,
    ///     item 2.7; the older v1 JSON still restores) under its own key (the Redis backends'
    ///     <c>{prefix}:snapshot:optunasharp</c>) — snapshots are a same-language acceleration, never a cross-language
    ///     artifact (the file backend has no snapshot support on either side).
    /// </summary>
    /// <param name="snapshot">OptunaSharp snapshot bytes, v2 or v1; anything else is ignored with a warning.</param>
    public void RestoreReplayResult(byte[] snapshot)
    {
        using (MonitorGate.Scope(_threadLock))
            RestoreSnapshot(snapshot, requireAnchor: false);
    }

    /// <summary>Checks automatic snapshots against the journal before trusting their replay cursor.</summary>
    /// <param name="snapshot">Encoded replay state.</param>
    /// <param name="requireAnchor">Require a journal binding for automatic cache loads.</param>
    private void RestoreSnapshot(byte[] snapshot, bool requireAnchor)
    {
        var state = JournalStorageReplayResult.TryDeserialize(snapshot);
        if (state is not null)
        {
            JournalTail? tail;
            if (state.SnapshotAnchor is not { } anchor)
                tail = requireAnchor ? null : new JournalTail(state.LogNumberRead);
            else if (_server is not null)
                tail = _server.Remember(state.LogNumberRead, null, anchor);
            else
                tail = anchor.AsSpan().SequenceEqual(SnapshotAnchor(state.LogNumberRead)) ? new JournalTail(state.LogNumberRead) : null;
            if (tail is not null)
            {
                RestoreState(state, tail);
                return;
            }
        }
        _logger.Warning("Failed to restore `JournalStorageReplayResult`.");
    }

    /// <summary>Installs the replay state and the matching journal position together.</summary>
    /// <param name="state">The decoded snapshot.</param>
    /// <param name="tail">The records remembered at its cursor.</param>
    private void RestoreState(JournalStorageReplayResult state, JournalTail tail)
    {
        state.ResetWorkerState(_workerIdPrefix);
        _tail = tail;
        Use(state);
    }

    /// <summary>Identifies the origin and final included record of an append-only journal.</summary>
    /// <param name="cursor">Index of the first record after the snapshot.</param>
    /// <returns>The fingerprint, or null if the history no longer reaches the cursor.</returns>
    private byte[]? SnapshotAnchor(int cursor)
    {
        if (cursor <= 0)
            return null;
        var last = _backend.ReadLogs(cursor - 1).FirstOrDefault();
        if (last is null)
            return null;
        var first = cursor == 1 ? last : _backend.ReadLogs(0).FirstOrDefault();
        if (first is null)
            return null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(PyJson.DumpCompactLine(first));
        hash.AppendData(PyJson.DumpCompactLine(last));
        return hash.GetHashAndReset();
    }

    // Reserve the header before constructing the payload so every field retains
    // its Python JSON position. The worker belongs to the locked replay state.
    /// <summary>Reserves a journal record with the operation and worker keys first in serialization order.</summary>
    /// <param name="opCode">Operation code consumed by the replay handler.</param>
    /// <param name="fields">Number of operation-specific fields beyond the two reserved keys.</param>
    /// <param name="workerId">The writer's identifier for a record of a repair, which is nobody's own operation; null for all others.</param>
    /// <returns>A new ordered record; without <paramref name="workerId" /> its worker identifier will be assigned under the replay lock.</returns>
    internal static OrderedDict<string, object?> NewLog(JournalOperation opCode, int fields, string? workerId = null) => new(fields + 2)
    {
        ["op_code"] = (int)opCode,
        ["worker_id"] = workerId,
    };

    /// <summary>Builds the record that creates a trial, blank or as a copy of another one.</summary>
    /// <param name="studyId">The study's id.</param>
    /// <param name="templateTrial">The trial to copy with everything it has; null for a new running trial.</param>
    /// <param name="startedUtc">When a new trial starts; a copy keeps the time of its template.</param>
    /// <param name="workerId">The writer's identifier for a record of a repair; null for all others.</param>
    /// <param name="runner">For a record of a repair, the worker that runs or has run the trial; null when it is not known.</param>
    /// <returns>The record, its fields in the order in which Python writes them.</returns>
    /// <exception cref="NumSharp.ValueError">A parameter value of the template does not fit its distribution.</exception>
    internal static OrderedDict<string, object?> NewTrialLog(
        int studyId, FrozenTrial? templateTrial, DateTime startedUtc, string? workerId = null, string? runner = null)
    {
        var log = NewLog(JournalOperation.CreateTrial, templateTrial is null ? 2 : 11, workerId);
        log["study_id"] = studyId;
        log["datetime_start"] = JournalDatetime.ToIsoUtc(startedUtc);
        // Right behind the time, because the worker itself may look for the two together (SignOf).
        if (workerId is not null && templateTrial?.DatetimeStart is not null)
            log[JournalStorageReplayResult.RunnerField] = runner;

        if (templateTrial is not null)
        {
            log["state"] = (int)templateTrial.State;
            if (templateTrial.Values is not null && templateTrial.Values.Count > 1)
            {
                log["value"] = null;
                log["values"] = templateTrial.Values.Cast<object?>().ToList();
            }
            else
            {
                log["value"] = templateTrial.Values is null ? null : templateTrial.Value;
                log["values"] = null;
            }
            if (templateTrial.DatetimeStart is not null)
                log["datetime_start"] = JournalDatetime.ToIsoUtc(templateTrial.DatetimeStart.Value.ToUniversalTime());
            else
                log["datetime_start"] = null;
            if (templateTrial.DatetimeComplete is not null)
                log["datetime_complete"] = JournalDatetime.ToIsoUtc(templateTrial.DatetimeComplete.Value.ToUniversalTime());

            var distributions = new OrderedDict<string, object?>();
            foreach (var (k, dist) in templateTrial.DistributionsDict)
                distributions[k] = Distribution.ToJson(dist);
            log["distributions"] = distributions;

            var @params = new OrderedDict<string, object?>();
            foreach (var (k, param) in templateTrial.ParamsDict)
                @params[k] = InternalReprForJournal(templateTrial.DistributionsDict[k], param);
            log["params"] = @params;

            log["user_attrs"] = templateTrial.UserAttrsDict;
            log["system_attrs"] = templateTrial.SystemAttrsDict;
            log["intermediate_values"] = templateTrial.IntermediateValues;
        }
        return log;
    }

    /// <summary>Completes a record that changes a trial's state, as <see cref="SetTrialStateValues" /> writes it, but with a given time.</summary>
    /// <param name="log">The record; it has the trial's id already.</param>
    /// <param name="state">The new state.</param>
    /// <param name="values">The objective values, or null.</param>
    /// <param name="utc">When the trial started or ended.</param>
    internal static void FillStateLog(OrderedDict<string, object?> log, TrialState state, IReadOnlyList<double>? values, DateTime utc)
    {
        log["state"] = (int)state;
        log["values"] = values?.Cast<object?>().ToList();
        log[state == TrialState.Running ? "datetime_start" : "datetime_complete"] = JournalDatetime.ToIsoUtc(utc);
    }

    /// <summary>
    ///     Stamps the current worker, appends one operation and applies all unread records in journal order.
    /// </summary>
    /// <param name="log">Operation with its payload already populated.</param>
    /// <param name="reuseRecord">
    ///     Whether the backend may reuse this private record when it can verify the unread append.
    /// </param>
    /// <exception cref="System.Exception">
    ///     Backend, serialization and replay failures propagate. An append may have completed before replay
    ///     failed.
    /// </exception>
    private void AppendAndSync(OrderedDict<string, object?> log, bool reuseRecord = false)
    {
        string worker = _replayResult.WorkerId;
        log["worker_id"] = worker;
        if (_server is not null)
        {
            AppendToServer(_server, new[] { log }, () => SyncWithBackend());
        }
        else if (_backend is JournalFileBackend { CanReuseHandle: true } file)
        {
            _replayResult.ApplyLogs(file.AppendAndRead(log, _replayResult.LogNumberRead, reuseRecord), worker);
        }
        else if (reuseRecord && _backend is JournalFileBackend { CanVerifyRecord: true } journal)
        {
            _replayResult.ApplyLogs(journal.AppendAndVerifyRecord(log, _replayResult.LogNumberRead), worker);
        }
        else
        {
            _backend.AppendLogs(new[] { log });
            SyncWithBackend(_backend is JournalFileBackend ? worker : null);
        }
    }

    /// <summary>Replays records after the current cursor; callers serialize access with the storage lock.</summary>
    /// <param name="writer">
    ///     Writer whose append to a file must be visible, if any. A server is asked for its present history with each operation instead.
    /// </param>
    /// <param name="count">Number of records expected from the writer.</param>
    /// <exception cref="System.Exception">Reading or applying a journal record fails.</exception>
    private void SyncWithBackend(string? writer = null, int count = 1)
    {
        if (_server is not null)
        {
            SyncWithServer(_server);
            return;
        }
        var logs = _backend.ReadLogs(_replayResult.LogNumberRead);
        _replayResult.ApplyLogs(logs, writer, count);
    }

    /// <param name="directions">Objective directions in the same order as the objective values.</param>
    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
    {
        studyName ??= DefaultStudyNamePrefix + Guid.NewGuid();

        using (MonitorGate.Scope(_threadLock))
        {
            for (int attempts = 1; ; attempts++)
            {
                var log = NewLog(JournalOperation.CreateStudy, 2);
                log["study_name"] = studyName;
                log["directions"] = directions.Select(d => (object?)(int)d).ToList();
                try
                {
                    AppendAndSync(log);
                    break;
                }
                catch (DuplicatedStudyError) when (attempts <= 3 && Leftover(studyName) is { } leftover)
                {
                    DeleteStudy(StudyIdOf(leftover)); // and once more; a second loss, or another late worker, can bring it back again
                }
            }

            foreach (var frozenStudy in _replayResult.GetAllStudies())
            {
                if (frozenStudy.StudyName != studyName)
                    continue;

                _logger.Info($"A new study created in Journal with name: {studyName}");
                int studyId = frozenStudy.StudyId;
                if (_server is not null)
                {
                    _own.Studies.Add(studyId);
                    _own.DeletedNames.Remove(studyName);
                }

                // Dump snapshot here.
                SaveSnapshotAt(studyId);

                return StudyIdOf(studyId);
            }
            throw new InvalidOperationException("Should not reach.");
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override void DeleteStudy(int studyId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            string? name = _server is null ? null : _replayResult.NameOf(StudyPlace(studyId)); // gone after this
            var log = NewLog(JournalOperation.DeleteStudy, 1);
            log["study_id"] = studyId;
            AppendAndSync(log);
            if (name is not null)
                _own.DeletedNames.Add(name);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudyUserAttr(int studyId, string key, object? value)
    {
        var log = NewLog(JournalOperation.SetStudyUserAttr, 2);
        log["study_id"] = studyId;
        log["user_attr"] = new OrderedDict<string, object?> { [key] = value };
        using (MonitorGate.Scope(_threadLock))
        {
            AppendAndSync(log);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudySystemAttr(int studyId, string key, object? value)
    {
        var log = NewLog(JournalOperation.SetStudySystemAttr, 2);
        log["study_id"] = studyId;
        log["system_attr"] = new OrderedDict<string, object?> { [key] = value };
        using (MonitorGate.Scope(_threadLock))
        {
            AppendAndSync(log);
        }
    }

    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int GetStudyIdFromName(string studyName)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            foreach (var study in _replayResult.GetAllStudies())
            {
                if (study.StudyName == studyName)
                    return StudyIdOf(study.StudyId);
            }
            throw new KeyError(NotFoundMsg);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override string GetStudyNameFromId(int studyId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            return _replayResult.GetStudy(StudyPlace(studyId)).StudyName;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override List<StudyDirection> GetStudyDirections(int studyId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            return _replayResult.GetStudy(StudyPlace(studyId)).Directions;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            return _replayResult.GetStudy(StudyPlace(studyId)).UserAttrs;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            return _replayResult.GetStudy(StudyPlace(studyId)).SystemAttrs;
        }
    }

    /// <inheritdoc />
    public override List<FrozenStudy> GetAllStudies()
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            var studies = _replayResult.GetAllStudies().Select(s => s.DeepCopy()).ToList();
            if (_places is not null)
                foreach (FrozenStudy study in studies)
                    study.StudyId = StudyIdOf(study.StudyId);
            return studies;
        }
    }

    // ------------------------------------------------------------------ trial manipulation

    /// <summary>
    ///     Python's <c>to_internal_repr</c> returns an int for categoricals (the choice index)
    ///     and a float otherwise; the journal preserves that distinction byte-for-byte.
    /// </summary>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="externalValue">Parameter value in its external representation.</param>
    /// <returns>The internal numeric representation used by journal records.</returns>
    /// <exception cref="NumSharp.ValueError">The external value cannot be represented by the distribution.</exception>
    internal static object InternalReprForJournal(BaseDistribution distribution, object? externalValue)
    {
        double internalRepr = distribution.ToInternalRepr(externalValue);
        // The (object) casts stop the conditional from unifying long back to double.
        return distribution is CategoricalDistribution ? (object)(long)internalRepr : internalRepr;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    /// <param name="templateTrial">Optional record to copy; null creates a new running trial with empty observations.</param>
    public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
    {
        var log = NewTrialLog(studyId, templateTrial, UtcNow());

        using (MonitorGate.Scope(_threadLock))
        {
            // A plain creation record contains only IDs and the formatted
            // timestamp. Templates may carry arbitrary user-owned values.
            AppendAndSync(log, reuseRecord: !OperatingSystem.IsWindows() && templateTrial is null);
            int trialId = _replayResult.LastCreatedTrialIdByThisProcess;

            // Dump snapshot here.
            SaveSnapshotAt(trialId);
            if (_server is not null)
                _own.Trials.Add(trialId);
            return _places is null ? trialId : _places.TrialId(trialId);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <inheritdoc />
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    public override void SetTrialParam(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution)
    {
        // Keep custom serialization outside the lock. Only the exact built-in
        // types below have a fixed representation for the lifetime of a draw.
        bool reusable = (distribution is FloatDistribution { Step: null } && distribution.GetType() == typeof(FloatDistribution))
            || (distribution is IntDistribution && distribution.GetType() == typeof(IntDistribution));
        string? json = reusable ? null : Distribution.ToJson(distribution);

        using (MonitorGate.Scope(_threadLock))
        {
            if (reusable)
            {
                if (_lastNumericDistribution is not { } cached || !ReferenceEquals(cached.Distribution, distribution))
                    _lastNumericDistribution = (distribution, Distribution.ToJson(distribution));
                json = _lastNumericDistribution.Value.Json;
            }
            // Build the final record directly. A categorical index must be
            // boxed as an integer so the JSON contains 0 rather than 0.0.
            var log = NewLog(JournalOperation.SetTrialParam, 4);
            log["trial_id"] = trialId;
            log["param_name"] = paramName;
            log["param_value_internal"] = distribution is CategoricalDistribution
                ? (object)(long)paramValueInternal : paramValueInternal;
            log["distribution"] = json;
            // This private record has only immutable scalars. The distribution is
            // already JSON text, ids are read through ToInt, and a finite double
            // round-trips exactly (including negative zero). Keep the decoder for
            // nonfinite inputs, in particular NaNs with noncanonical payloads.
            AppendAndSync(log, reuseRecord: double.IsFinite(paramValueInternal));
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="trialNumber">Zero-based trial number within the study, not a storage identifier.</param>
    /// <inheritdoc />
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            // A caller who tells a trial by the number it had before the server lost records means that trial, as long as it runs.
            if (_places is not null && _places.TryGetByNumber(studyId, trialNumber, out int moved)
                && _replayResult.TryGetTrial(_places.Trial(moved)) is { } trial && !trial.State.IsFinished())
                return moved;
            var trialIds = _replayResult.GetStudyTrialIds(StudyPlace(studyId));
            if (trialIds.Count <= trialNumber)
                throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                    $"No trial with trial_number={trialNumber} exists in study with study_id={studyId}."));
            return _places is null ? trialIds[trialNumber] : _places.TrialId(trialIds[trialNumber]);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="state">Trial state to record or inspect.</param>
    /// <param name="values">Objective values in study direction order, or null when no objective values are recorded.</param>
    /// <inheritdoc />
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
    {
        var log = NewLog(JournalOperation.SetTrialStateValues, 4);
        log["trial_id"] = trialId;
        log["state"] = (int)state;
        var boxedValues = values?.Cast<object?>().ToList();
        log["values"] = boxedValues;

        if (state == TrialState.Running)
            log["datetime_start"] = JournalDatetime.ToIsoUtc(UtcNow());
        else if (state.IsFinished())
            log["datetime_complete"] = JournalDatetime.ToIsoUtc(UtcNow());

        using (MonitorGate.Scope(_threadLock))
        {
            if (state == TrialState.Running)
            {
                // NOTE(nabenabe): This sync is kept to avoid confusion (see the Python source for
                // the full rationale). This section is only triggered by enqueue_trial pops.
                SyncWithBackend();
                if (!CanClaim(trialId))
                    return false;
                var existingTrial = _replayResult.TryGetTrial(trialId);
                System.Diagnostics.Debug.Assert(
                    existingTrial is not null,
                    "Please report your bug on GitHub if this line fails your script.");
                if (existingTrial!.State.IsFinished())
                    throw new UpdateFinishedTrialError(
                        string.Format(CultureInfo.InvariantCulture, UnupdatableMsgFormat, existingTrial.Number));
                if (existingTrial.State != TrialState.Waiting)
                {
                    // This line is equivalent to `existingTrial.State == TrialState.Running`.
                    return false;
                }
            }
            int repairs = _repairs;
            AppendAndSync(log, reuseRecord: !OperatingSystem.IsWindows() && CanReuseValues(values, boxedValues));
            return state != TrialState.Running
                || (repairs == _repairs && !_repeated ? trialId == _replayResult.OwnedTrialId : HasClaimed(log));
        }
    }

    /// <summary>Checks whether a copied objective vector can be replayed without a JSON round trip.</summary>
    /// <param name="source">Original objective values, or null for a state change without values.</param>
    /// <param name="copy">Private boxed copy corresponding to the source.</param>
    /// <returns>
    ///     True for absent values or a built-in array or list whose copied entries are all finite doubles.
    /// </returns>
    private static bool CanReuseValues(IReadOnlyList<double>? source, List<object?>? copy)
    {
        if (source is null)
            return true;
        // Custom collections can implement a second enumeration or retain
        // the target of CopyTo. Only trust private copies of built-in inputs.
        if (source is not double[] && source.GetType() != typeof(List<double>))
            return false;
        foreach (var value in copy!)
            if (value is not double number || !double.IsFinite(number))
                return false;
        return true;
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="step">Reporting step whose intermediate objective observation is stored; written as a JSON integer, 64-bit like Python's.</param>
    /// <inheritdoc />
    /// <param name="intermediateValue">Intermediate objective observation to store at the reporting step.</param>
    public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue)
    {
        var log = NewLog(JournalOperation.SetTrialIntermediateValue, 3);
        log["trial_id"] = trialId;
        log["step"] = step;
        log["intermediate_value"] = intermediateValue;

        using (MonitorGate.Scope(_threadLock))
        {
            AppendAndSync(log);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialUserAttr(int trialId, string key, object? value)
    {
        var log = NewLog(JournalOperation.SetTrialUserAttr, 2);
        log["trial_id"] = trialId;
        log["user_attr"] = new OrderedDict<string, object?> { [key] = value };

        using (MonitorGate.Scope(_threadLock))
        {
            AppendAndSync(log);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialSystemAttr(int trialId, string key, object? value)
    {
        var log = NewLog(JournalOperation.SetTrialSystemAttr, 2);
        log["trial_id"] = trialId;
        log["system_attr"] = new OrderedDict<string, object?> { [key] = value };

        using (MonitorGate.Scope(_threadLock))
        {
            AppendAndSync(log);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>See <see cref="WriteAttributeBatch" />: one checked, appended batch of ordinary records.</remarks>
    public override void SetStudyUserAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => WriteAttributeBatch(JournalOperation.SetStudyUserAttr, "study_id", studyId, "user_attr", attrs, isTrial: false);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>See <see cref="WriteAttributeBatch" />: one checked, appended batch of ordinary records.</remarks>
    public override void SetStudySystemAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => WriteAttributeBatch(JournalOperation.SetStudySystemAttr, "study_id", studyId, "system_attr", attrs, isTrial: false);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>See <see cref="WriteAttributeBatch" />: one checked, appended batch of ordinary records.</remarks>
    public override void SetTrialUserAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => WriteAttributeBatch(JournalOperation.SetTrialUserAttr, "trial_id", trialId, "user_attr", attrs, isTrial: true);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>See <see cref="WriteAttributeBatch" />: one checked, appended batch of ordinary records.</remarks>
    public override void SetTrialSystemAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => WriteAttributeBatch(JournalOperation.SetTrialSystemAttr, "trial_id", trialId, "system_attr", attrs, isTrial: true);

    /// <summary>
    ///     The bulk attribute writes (plan 13, item S8): one record per entry, exactly the record the single-attribute
    ///     write appends, all appended in one backend call.
    /// </summary>
    /// <param name="opCode">The single-attribute operation each record carries.</param>
    /// <param name="idField">The record's id field: <c>study_id</c> or <c>trial_id</c>.</param>
    /// <param name="id">The study or trial id.</param>
    /// <param name="attrField">The record's attribute field: <c>user_attr</c> or <c>system_attr</c>.</param>
    /// <param name="attrs">The attributes, one record each, in enumeration order.</param>
    /// <param name="isTrial">Whether <paramref name="id" /> is a trial (checked as updatable) or a study (checked as existing).</param>
    /// <exception cref="ArgumentNullException"><paramref name="attrs" /> is null.</exception>
    /// <exception cref="NumSharp.KeyError">The study or trial does not exist.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The trial has finished.</exception>
    /// <exception cref="Exception">A value cannot be serialized, or the backend cannot append; nothing is appended then.</exception>
    /// <remarks>
    ///     <para>
    ///         <b>One record per entry, on purpose.</b> Python's journal replay asserts that an attribute record carries
    ///         exactly one key (<c>assert len(log["user_attr"]) == 1</c>), so a journal Python workers share can only hold
    ///         single-key records. The batch is those records, appended together: the file backend writes them under one
    ///         lock with one flush, where single writes pay one each.
    ///     </para>
    ///     <para>
    ///         <b>Checked first.</b> The replay raises for this worker's own record on an unknown or finished trial, one
    ///         record per synchronization. Appending a whole batch the replay then rejects would leave records that make
    ///         later, unrelated calls of this storage raise, so the batch is checked against the replayed state first and
    ///         nothing is written when the check fails. If another process finishes the trial between the check and the
    ///         append, <see cref="SyncAfterBatch" /> consumes the batch's rejected records before the error surfaces.
    ///     </para>
    /// </remarks>
    private void WriteAttributeBatch(
        JournalOperation opCode, string idField, int id, string attrField,
        IReadOnlyDictionary<string, object?> attrs, bool isTrial)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;

        var logs = new List<OrderedDict<string, object?>>(attrs.Count);
        foreach (var (key, value) in attrs)
        {
            var log = NewLog(opCode, 2);
            log[idField] = id;
            log[attrField] = new OrderedDict<string, object?> { [key] = value };
            logs.Add(log);
        }

        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            if (isTrial)
                _replayResult.ThrowIfTrialNotUpdatable(TrialPlace(id));
            else
                _replayResult.ThrowIfStudyMissing(StudyPlace(id));

            string workerId = _replayResult.WorkerId;
            foreach (var log in logs)
                log["worker_id"] = workerId;
            AppendBatchAndSync(logs);
        }
    }

    /// <summary>Appends a batch of this worker's records and applies all unread ones, raising the first refusal once the batch is through.</summary>
    /// <param name="logs">Complete records, worker id included.</param>
    /// <exception cref="Exception">The backend cannot append, or another process has finished or deleted the target.</exception>
    private void AppendBatchAndSync(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        if (_server is not null)
        {
            AppendToServer(_server, logs, () => SyncAfterBatch(logs.Count));
            return;
        }
        _backend.AppendLogs(logs);
        SyncAfterBatch(logs.Count);
    }

    /// <summary>
    ///     Synchronizes after appending a batch of this worker's records, consuming every record of the batch the replay
    ///     rejects before raising the first rejection.
    /// </summary>
    /// <param name="batchSize">How many records the batch appended; each rejection consumes at least one of them.</param>
    /// <exception cref="Exception">The first exception the synchronization raised, rethrown with its original stack.</exception>
    /// <remarks>
    ///     A rejection here means another process finished or deleted the target between the check and the append. The
    ///     replay raises once per rejected record, and only for the worker that wrote it, so without draining, each of
    ///     the batch's remaining records would raise in a later call of this storage that has nothing to do with it.
    ///     Each failed synchronization advances past at least the record that failed, so at most one attempt per record
    ///     is needed.
    /// </remarks>
    private void SyncAfterBatch(int batchSize)
    {
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? first = null;
        for (int attempt = 0; attempt < batchSize; attempt++)
        {
            try
            {
                SyncWithBackend(_backend is JournalFileBackend && attempt == 0 ? _replayResult.WorkerId : null, batchSize);
                break;
            }
            catch (Exception exception)
            {
                first ??= System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(exception);
            }
        }
        first?.Throw();
    }

    /// <summary>Test hook for <see cref="SyncAfterBatch" />: appends records as one batch, then drains as it does.</summary>
    /// <param name="logs">Complete records, worker id included.</param>
    /// <exception cref="Exception">The first rejection of the batch, after the batch is consumed.</exception>
    internal void AppendBatchAndSyncForTests(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            AppendBatchAndSync(logs);
        }
    }

    /// <summary>The worker id this storage writes into records, for tests that build records of their own.</summary>
    internal string WorkerIdForTests
    {
        get
        {
            using (MonitorGate.Scope(_threadLock))
                return _replayResult.WorkerId;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <inheritdoc />
    public override FrozenTrial GetTrial(int trialId)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            FrozenTrial trial = _replayResult.GetTrial(TrialPlace(trialId));
            if (trial.TrialId != trialId)
            {
                // Whoever asked will write under the id in the record, as Tell does, and the journal's own one may lead to another trial here.
                trial = trial.ShallowCopy();
                trial.TrialId = trialId;
            }
            return trial;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="deepcopy">Whether to copy trial records; treat records returned with false as read-only.</param>
    /// <param name="states">States to include; null includes every state.</param>
    /// <inheritdoc />
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
    {
        using (MonitorGate.Scope(_threadLock))
        {
            SyncWithBackend();
            if (states is TrialState[] { Length: 1 } filter && filter[0] == TrialState.Waiting)
                NoteWaitingRead();
            var frozenTrials = _replayResult.GetAllTrials(StudyPlace(studyId), states);
            if (deepcopy)
                return frozenTrials.Select(t => t.DeepCopy()).ToList();
            return frozenTrials;
        }
    }
}

/// <summary>ISO-8601 datetime helpers matching Python's journal serialization exactly.</summary>
internal static class JournalDatetime
{
    /// <summary>Python <c>datetime.now(tz=timezone.utc).isoformat(timespec="microseconds")</c>.</summary>
    /// <param name="utc">UTC timestamp; the caller must convert to UTC before calling.</param>
    /// <returns>ISO-8601 timestamp with six fractional digits and an explicit +00:00 suffix.</returns>
    internal static string ToIsoUtc(DateTime utc)
        => utc.ToString("yyyy-MM-dd'T'HH:mm:ss.ffffff'+00:00'", CultureInfo.InvariantCulture);

    /// <summary>Python <c>datetime.fromisoformat(s).astimezone().replace(tzinfo=None)</c>: to naive local time.</summary>
    /// <param name="iso">ISO-8601 timestamp, normally including an offset.</param>
    /// <returns>Local wall-clock timestamp with DateTimeKind.Unspecified.</returns>
    /// <exception cref="System.FormatException">The text is not a supported timestamp.</exception>
    internal static DateTime FromIsoToLocalNaive(string iso)
    {
        var dto = DateTimeOffset.Parse(iso, CultureInfo.InvariantCulture, System.Globalization.DateTimeStyles.AssumeLocal);
        return dto.ToLocalTime().DateTime;
    }
}

/// <summary>Port of <c>JournalStorageReplayResult</c>.</summary>
/// <remarks>
///     Partial: its snapshot codecs live in <c>JournalStorageReplayResult.Snapshot.cs</c> (the binary v2 format of plan
///     10, item 2.7, which it writes) and at the end of this file (the v1 JSON format, which it still reads).
/// </remarks>
internal sealed partial class JournalStorageReplayResult
{
    /// <summary>Number of log records already consumed by replay.</summary>
    internal int LogNumberRead;
    private string _workerIdPrefix;
    private (int ThreadId, string Id)? _lastWorker;

    // Python's `self._studies: dict[int, FrozenStudy]`: creation order across deletions, as a dict appends new keys, where
    // a Dictionary<int, ...> lists the next study in a deleted one's freed slot (QA-67; `optuna studies` on a journal file
    // printed `a, c, d` and `optunasharp studies` `a, d, c`). The snapshot codecs write and read studies in this order.
    private readonly OrderedDict<int, FrozenStudy> _studies = new();
    private readonly Dictionary<int, FrozenTrial> _trials = new();

    private readonly Dictionary<int, List<int>> _studyIdToTrialIds = new();
    private readonly Dictionary<int, int> _trialIdToStudyId = new();
    // Trial ids are appended in study order. Ask can skip the prefix already
    // observed to contain no waiting trials. A restored snapshot starts at zero.
    private readonly Dictionary<int, int> _nextWaitingByStudy = new();
    private int _nextStudyId;
    private Dictionary<string, int> _workerIdToOwnedTrialId = new();

    // One distribution object per distinct JSON text across records and restores (plan 10, item 2.7; the owner's
    // "Share one object"): parsing every record's text again was most of the replay's distribution cost.
    private readonly JournalDistributionCache _distributionCache = new();

    /// <summary>Last trial created by this process family, or -1 before a local creation.</summary>
    internal int LastCreatedTrialIdByThisProcess = -1;

    /// <summary>
    ///     Tells whether the record that is being applied belongs to the operation under way. Only then can it be this worker's: one that was lost and
    ///     comes back later must not raise its error in another operation. Null where nothing gets lost: every record with the worker's id counts.
    /// </summary>
    internal Func<bool>? IsExpected { get; set; }

    /// <summary>Initializes empty replay state for a process identity.</summary>
    /// <param name="workerIdPrefix">Unique process prefix used to distinguish local and remote journal operations.</param>
    internal JournalStorageReplayResult(string workerIdPrefix)
    {
        _workerIdPrefix = workerIdPrefix;
    }

    /// <summary>Clears process-local trial ownership after loading a reusable snapshot.</summary>
    /// <param name="workerIdPrefix">New process identity prefix; replayed study/trial records remain available.</param>
    internal void ResetWorkerState(string workerIdPrefix)
    {
        _workerIdPrefix = workerIdPrefix;
        _lastWorker = null;
        _workerIdToOwnedTrialId = new Dictionary<string, int>();
        LastCreatedTrialIdByThisProcess = -1;
    }

    /// <summary>Applies ordered journal operations and advances the consumed-record cursor.</summary>
    /// <param name="logs">Decoded records beginning at the current replay cursor.</param>
    /// <param name="writer">Expected originating worker for a file append, if any.</param>
    /// <param name="count">Minimum number of records from that worker.</param>
    /// <exception cref="System.InvalidOperationException">A record uses an unknown operation code.</exception>
    /// <exception cref="System.Exception">A record is malformed or a local operation violates study/trial state constraints.</exception>
    internal void ApplyLogs(IEnumerable<OrderedDict<string, object?>> logs, string? writer = null, int count = 1)
    {
        foreach (var log in logs)
        {
            if (writer is not null && log.TryGetValue("worker_id", out var id) && writer.Equals(id))
                count--;
            // Consume rejected operations too: a local validation failure must not be rethrown
            // forever on every subsequent synchronization of this append-only journal.
            LogNumberRead += 1;
            var op = (JournalOperation)Convert.ToInt32(log["op_code"], CultureInfo.InvariantCulture);
            switch (op)
            {
                case JournalOperation.CreateStudy:
                    ApplyCreateStudy(log);
                    break;
                case JournalOperation.DeleteStudy:
                    ApplyDeleteStudy(log);
                    break;
                case JournalOperation.SetStudyUserAttr:
                    ApplySetStudyUserAttr(log);
                    break;
                case JournalOperation.SetStudySystemAttr:
                    ApplySetStudySystemAttr(log);
                    break;
                case JournalOperation.CreateTrial:
                    ApplyCreateTrial(log);
                    break;
                case JournalOperation.SetTrialParam:
                    ApplySetTrialParam(log);
                    break;
                case JournalOperation.SetTrialStateValues:
                    ApplySetTrialStateValues(log);
                    break;
                case JournalOperation.SetTrialIntermediateValue:
                    ApplySetTrialIntermediateValue(log);
                    break;
                case JournalOperation.SetTrialUserAttr:
                    ApplySetTrialUserAttr(log);
                    break;
                case JournalOperation.SetTrialSystemAttr:
                    ApplySetTrialSystemAttr(log);
                    break;
                case JournalOperation.DiscardTrials:
                    // This operation is only supported by Rustuna.
                    continue;
                default:
                    throw new InvalidOperationException("Should not reach.");
            }
        }
        if (writer is not null && count > 0)
            throw new IOException("The journal did not replay the appended record. Inspect the file before retrying.");
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>The stored study record.</returns>
    /// <exception cref="NumSharp.KeyError">The requested study or trial does not exist.</exception>
    internal FrozenStudy GetStudy(int studyId)
    {
        if (!_studies.TryGetValue(studyId, out var study))
            throw new KeyError(JournalStorage.NotFoundMsg);
        return study;
    }

    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>A new list containing the current shared study records.</returns>
    internal List<FrozenStudy> GetAllStudies() => _studies.Values.ToList();

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>The shared trial record.</returns>
    /// <exception cref="NumSharp.KeyError">The requested study or trial does not exist.</exception>
    internal FrozenTrial GetTrial(int trialId)
    {
        if (!_trials.TryGetValue(trialId, out var trial))
            throw new KeyError(JournalStorage.NotFoundMsg);
        return trial;
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>The trial record, or null when absent.</returns>
    internal FrozenTrial? TryGetTrial(int trialId) => _trials.GetValueOrDefault(trialId);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>Shared list of trial identifiers belonging to the study.</returns>
    /// <exception cref="NumSharp.KeyError">The requested study or trial does not exist.</exception>
    internal List<int> GetStudyTrialIds(int studyId)
    {
        if (!_studyIdToTrialIds.TryGetValue(studyId, out var trialIds))
            throw new KeyError(studyId.ToString(CultureInfo.InvariantCulture));
        return trialIds;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="states">States to include; null includes every state.</param>
    /// <summary>Reads records from the current replay state.</summary>
    /// <returns>Shared trial records matching the state filter, in journal creation order.</returns>
    /// <exception cref="NumSharp.KeyError">The requested study or trial does not exist.</exception>
    internal List<FrozenTrial> GetAllTrials(int studyId, IReadOnlyCollection<TrialState>? states)
    {
        if (!_studies.ContainsKey(studyId))
            throw new KeyError(JournalStorage.NotFoundMsg);

        var ids = _studyIdToTrialIds[studyId];
        if (states is TrialState[] { Length: 1 } filter && filter[0] == TrialState.Waiting)
        {
            int first = _nextWaitingByStudy.GetValueOrDefault(studyId);
            while (first < ids.Count && _trials[ids[first]].State != TrialState.Waiting)
                first++;
            _nextWaitingByStudy[studyId] = first;
            var waiting = new List<FrozenTrial>();
            for (int i = first; i < ids.Count; i++)
            {
                var trial = _trials[ids[i]];
                if (trial.State == TrialState.Waiting)
                    waiting.Add(trial);
            }
            return waiting;
        }

        var frozenTrials = states is null ? new List<FrozenTrial>(ids.Count) : new List<FrozenTrial>();
        foreach (int trialId in ids)
        {
            var trial = _trials[trialId];
            if (states is null || states.Contains(trial.State))
                frozenTrials.Add(trial);
        }
        return frozenTrials;
    }

    /// <summary>Current process prefix combined with the managed thread identifier.</summary>
    internal string WorkerId
    {
        get
        {
            // Access is serialized by JournalStorage. Keep only the last worker
            // so switching threads never grows a table of former callers.
            int threadId = Environment.CurrentManagedThreadId;
            if (_lastWorker is { } cached && cached.ThreadId == threadId)
                return cached.Id;
            string id = _workerIdPrefix + threadId.ToString(CultureInfo.InvariantCulture);
            _lastWorker = (threadId, id);
            return id;
        }
    }

    /// <summary>Trial claimed by this worker, or null before a successful claim.</summary>
    internal int? OwnedTrialId
        => _workerIdToOwnedTrialId.TryGetValue(WorkerId, out int trialId) ? trialId : null;

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Checks whether this thread originated a journal record.</summary>
    /// <returns>True when the record worker identifier equals this process/thread identity.</returns>
    private bool IsIssuedByThisWorker(OrderedDict<string, object?> log)
        => (string?)log["worker_id"] == WorkerId && (IsExpected is null || IsExpected());

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Checks study existence while suppressing rejected operations from other workers.</summary>
    /// <returns>True when the study exists; false for a missing study referenced by another worker.</returns>
    /// <exception cref="NumSharp.KeyError">This worker issued an operation for a missing study.</exception>
    private bool StudyExists(int studyId, OrderedDict<string, object?> log)
    {
        if (_studies.ContainsKey(studyId))
            return true;
        // Only the originating worker receives its operation failure. Other workers must keep
        // replaying past rejected entries to converge on the same accepted storage state.
        if (IsIssuedByThisWorker(log))
            throw new KeyError(JournalStorage.NotFoundMsg);
        return false;
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Creates study metadata and assigns its replay identifier. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    /// <exception cref="OptunaSharp.DuplicatedStudyError">This worker attempts to create a study name that already exists.</exception>
    private void ApplyCreateStudy(OrderedDict<string, object?> log)
    {
        string studyName = (string)log["study_name"]!;
        var directions = ((List<object?>)log["directions"]!)
            .Select(d => (StudyDirection)Convert.ToInt32(d, CultureInfo.InvariantCulture))
            .ToList();

        if (_studies.Values.Any(s => s.StudyName == studyName))
        {
            // Python's bare `raise DuplicatedStudyError`: an empty message, not .NET's default text (QA-66).
            if (IsIssuedByThisWorker(log))
                throw new DuplicatedStudyError(string.Empty);
            return;
        }

        int studyId = _nextStudyId;
        _nextStudyId += 1;

        _studies[studyId] = new FrozenStudy(
            studyName: studyName,
            direction: null,
            userAttrs: new OrderedDict<string, object?>(),
            systemAttrs: new OrderedDict<string, object?>(),
            studyId: studyId,
            directions: directions);
        _studyIdToTrialIds[studyId] = new List<int>();
        NoteCreator(studyId, log);
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Removes a study from the replayed study registry. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplyDeleteStudy(OrderedDict<string, object?> log)
    {
        int studyId = ToInt(log["study_id"]);

        if (StudyExists(studyId, log))
        {
            var fs = _studies[studyId];
            _studies.Remove(studyId);
            _deletedStudies[studyId] = fs.StudyName;
            _nextWaitingByStudy.Remove(studyId);
            System.Diagnostics.Debug.Assert(fs.StudyId == studyId);
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Updates a study user attribute. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplySetStudyUserAttr(OrderedDict<string, object?> log)
    {
        int studyId = ToInt(log["study_id"]);
        // No study has a negative id. Python and older versions skip such a record for that reason.
        if (studyId < 0 && TryReadDeletion(log))
            return;

        if (StudyExists(studyId, log))
        {
            var attr = (OrderedDict<string, object?>)log["user_attr"]!;
            System.Diagnostics.Debug.Assert(attr.Count == 1);
            var userAttrs = _studies[studyId].UserAttrs.ShallowClone();
            foreach (var (key, value) in attr)
                userAttrs[key] = value;
            _studies[studyId].UserAttrs = userAttrs;
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Updates an internal study attribute. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplySetStudySystemAttr(OrderedDict<string, object?> log)
    {
        int studyId = ToInt(log["study_id"]);

        if (StudyExists(studyId, log))
        {
            var attr = (OrderedDict<string, object?>)log["system_attr"]!;
            System.Diagnostics.Debug.Assert(attr.Count == 1);
            var systemAttrs = _studies[studyId].SystemAttrs.ShallowClone();
            foreach (var (key, value) in attr)
                systemAttrs[key] = value;
            _studies[studyId].SystemAttrs = systemAttrs;
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Creates a trial and assigns its replay identifier. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplyCreateTrial(OrderedDict<string, object?> log)
    {
        int studyId = ToInt(log["study_id"]);

        if (!StudyExists(studyId, log))
            return;

        int trialId = _trials.Count;
        var distributions = new OrderedDict<string, BaseDistribution>();
        if (log.ContainsKey("distributions"))
        {
            foreach (var (k, v) in (OrderedDict<string, object?>)log["distributions"]!)
                distributions[k] = _distributionCache.FromJson((string)v!);
        }
        var @params = new OrderedDict<string, object?>();
        if (log.ContainsKey("params"))
        {
            foreach (var (k, p) in (OrderedDict<string, object?>)log["params"]!)
                @params[k] = distributions[k].ToExternalRepr(ToDouble(p));
        }
        DateTime? datetimeStart = log["datetime_start"] is string startIso
            ? JournalDatetime.FromIsoToLocalNaive(startIso)
            : null;
        DateTime? datetimeComplete = log.ContainsKey("datetime_complete") && log["datetime_complete"] is string completeIso
            ? JournalDatetime.FromIsoToLocalNaive(completeIso)
            : null;

        // JSON object keys are strings; Python writes the steps with str(int), which can exceed Int32.
        var intermediateValues = new OrderedDict<long, double>();
        if (log.GetValueOrDefault("intermediate_values") is OrderedDict<string, object?> intermediates)
        {
            foreach (var (k, v) in intermediates)
                intermediateValues[long.Parse(k, CultureInfo.InvariantCulture)] = ToDouble(v);
        }

        var userAttrs = log.GetValueOrDefault("user_attrs") as OrderedDict<string, object?>
            ?? new OrderedDict<string, object?>();
        var systemAttrs = log.GetValueOrDefault("system_attrs") as OrderedDict<string, object?>
            ?? new OrderedDict<string, object?>();

        double? value = log.GetValueOrDefault("value") is { } rawValue ? ToDouble(rawValue) : null;
        List<double>? values = log.GetValueOrDefault("values") is List<object?> rawValues
            ? rawValues.Select(v => ToDouble(v)).ToList()
            : null;

        _trials[trialId] = new FrozenTrial(
            trialId: trialId,
            number: _studyIdToTrialIds[studyId].Count,
            state: (TrialState)(log.GetValueOrDefault("state") is { } rawState
                ? Convert.ToInt32(rawState, CultureInfo.InvariantCulture)
                : (int)TrialState.Running),
            @params: @params,
            distributions: distributions,
            userAttrs: userAttrs,
            systemAttrs: systemAttrs,
            value: value,
            intermediateValues: intermediateValues,
            datetimeStart: datetimeStart,
            datetimeComplete: datetimeComplete,
            values: values);

        _studyIdToTrialIds[studyId].Add(trialId);
        _trialIdToStudyId[trialId] = studyId;
        if (datetimeStart is not null)
            NoteRunner(trialId, log);

        if (IsIssuedByThisWorker(log))
        {
            LastCreatedTrialIdByThisProcess = trialId;
            if (_trials[trialId].State == TrialState.Running)
                _workerIdToOwnedTrialId[WorkerId] = trialId;
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Records a parameter and its distribution. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    /// <exception cref="NumSharp.ValueError">The recorded parameter distribution conflicts with its previous distribution.</exception>
    private void ApplySetTrialParam(OrderedDict<string, object?> log)
    {
        int trialId = ToInt(log["trial_id"]);

        if (!TrialExistsAndUpdatable(trialId, log))
            return;

        string paramName = (string)log["param_name"]!;
        double paramValueInternal = ToDouble(log["param_value_internal"]);
        var distribution = _distributionCache.FromJson((string)log["distribution"]!);

        int studyId = _trialIdToStudyId[trialId];

        foreach (int prevTrialId in _studyIdToTrialIds[studyId])
        {
            var prevTrial = _trials[prevTrialId];
            if (prevTrial.ParamsDict.ContainsKey(paramName))
            {
                try
                {
                    Distribution.CheckDistributionCompatibility(
                        prevTrial.DistributionsDict[paramName], distribution);
                }
                catch (Exception)
                {
                    if (IsIssuedByThisWorker(log))
                        throw;
                    return;
                }
                break;
            }
        }

        var trial = _trials[trialId].ShallowCopy();
        var @params = trial.ParamsDict.ShallowClone(trial.ParamsDict.Count + 1);
        @params[paramName] = distribution.ToExternalRepr(paramValueInternal);
        trial.ParamsDict = @params;
        var distributions = trial.DistributionsDict.ShallowClone(trial.DistributionsDict.Count + 1);
        distributions[paramName] = distribution;
        trial.DistributionsDict = distributions;
        // The new version no longer shares the parameter group with a Trial created before it (QA-105).
        trial.WriteCounts.Count(TrialRecordGroups.Params);
        _trials[trialId] = trial;
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Changes trial state and objective values. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplySetTrialStateValues(OrderedDict<string, object?> log)
    {
        int trialId = ToInt(log["trial_id"]);

        if (!TrialExistsAndUpdatable(trialId, log))
            return;

        var state = (TrialState)Convert.ToInt32(log["state"], CultureInfo.InvariantCulture);
        if (state == _trials[trialId].State && state == TrialState.Running)
        {
            // Reject the operation as the popped trial is already run by another process.
            return;
        }

        var trial = _trials[trialId].ShallowCopy();
        if (state == TrialState.Running)
        {
            trial.SetDatetimeStart(JournalDatetime.FromIsoToLocalNaive((string)log["datetime_start"]!));
            NoteRunner(trialId, log);
            if (IsIssuedByThisWorker(log))
                _workerIdToOwnedTrialId[WorkerId] = trialId;
        }
        if (state.IsFinished())
            trial.DatetimeComplete = JournalDatetime.FromIsoToLocalNaive((string)log["datetime_complete"]!);
        trial.State = state;
        if (log["values"] is List<object?> values)
            trial.SetValues(values.Select(v => ToDouble(v)));

        _trials[trialId] = trial;
        // An existing running trial may re-enter the queue before our cursor,
        // including through a different worker's record.
        if (state == TrialState.Waiting)
            _nextWaitingByStudy.Remove(_trialIdToStudyId[trialId]);
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Records an objective observation at a step. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    /// <exception cref="System.OverflowException">The trial id exceeds Int32 or the step exceeds Int64.</exception>
    /// <exception cref="System.FormatException">A numeric field holds non-numeric text.</exception>
    private void ApplySetTrialIntermediateValue(OrderedDict<string, object?> log)
    {
        int trialId = ToInt(log["trial_id"]);

        if (TrialExistsAndUpdatable(trialId, log))
        {
            var trial = _trials[trialId].ShallowCopy();
            trial.IntermediateValues = trial.IntermediateValues.ShallowClone();
            // 64-bit: Python accepts any int step, and one past Int32 used to make every C# load of the study throw.
            trial.IntermediateValues[ToLong(log["step"])] = ToDouble(log["intermediate_value"]);
            trial.WriteCounts.Count(TrialRecordGroups.IntermediateValues);
            _trials[trialId] = trial;
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Updates a trial user attribute. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplySetTrialUserAttr(OrderedDict<string, object?> log)
    {
        int trialId = ToInt(log["trial_id"]);

        if (TrialExistsAndUpdatable(trialId, log))
        {
            var attr = (OrderedDict<string, object?>)log["user_attr"]!;
            System.Diagnostics.Debug.Assert(attr.Count == 1);
            var trial = _trials[trialId].ShallowCopy();
            trial.UserAttrsDict = trial.UserAttrsDict.ShallowClone();
            foreach (var (key, value) in attr)
                trial.UserAttrsDict[key] = value;
            trial.WriteCounts.Count(TrialRecordGroups.UserAttrs);
            _trials[trialId] = trial;
        }
    }

    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Updates an internal trial attribute. Applies the entry in journal order.</summary>
    /// <exception cref="NumSharp.KeyError">A referenced record is absent and this worker issued the operation.</exception>
    /// <exception cref="System.InvalidCastException">A journal field has an incompatible decoded type.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">A required journal field is absent.</exception>
    private void ApplySetTrialSystemAttr(OrderedDict<string, object?> log)
    {
        int trialId = ToInt(log["trial_id"]);

        if (TrialExistsAndUpdatable(trialId, log))
        {
            var attr = (OrderedDict<string, object?>)log["system_attr"]!;
            System.Diagnostics.Debug.Assert(attr.Count == 1);
            var trial = _trials[trialId].ShallowCopy();
            trial.SystemAttrsDict = trial.SystemAttrsDict.ShallowClone();
            foreach (var (key, value) in attr)
                trial.SystemAttrsDict[key] = value;
            trial.WriteCounts.Count(TrialRecordGroups.SystemAttrs);
            _trials[trialId] = trial;
        }
    }

    /// <summary>
    ///     Raises what replaying this worker's own attribute record for <paramref name="trialId" /> would raise, before
    ///     any record is written: the bulk attribute writes (plan 13, item S8) check once, then append their batch.
    /// </summary>
    /// <param name="trialId">Storage identifier of the trial about to be written.</param>
    /// <exception cref="NumSharp.KeyError">The trial does not exist (<see cref="JournalStorage.NotFoundMsg" />).</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The trial has finished; the message is the replay's.</exception>
    internal void ThrowIfTrialNotUpdatable(int trialId)
    {
        if (!_trials.TryGetValue(trialId, out FrozenTrial? trial))
            throw new KeyError(JournalStorage.NotFoundMsg);
        if (trial.State.IsFinished())
            throw new UpdateFinishedTrialError(
                string.Format(CultureInfo.InvariantCulture, JournalStorage.UnupdatableMsgFormat, trial.Number));
    }

    /// <summary>
    ///     Raises what replaying this worker's own study-attribute record would raise for a missing study, before any
    ///     record is written (plan 13, item S8).
    /// </summary>
    /// <param name="studyId">Storage identifier of the study about to be written.</param>
    /// <exception cref="NumSharp.KeyError">The study does not exist (<see cref="JournalStorage.NotFoundMsg" />).</exception>
    internal void ThrowIfStudyMissing(int studyId)
    {
        if (!_studies.ContainsKey(studyId))
            throw new KeyError(JournalStorage.NotFoundMsg);
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="log">Decoded journal operation, including its payload and originating worker identifier.</param>
    /// <summary>Checks trial existence and completion state before applying a replay mutation.</summary>
    /// <returns>True when the trial exists and is unfinished; false for rejected remote operations.</returns>
    /// <exception cref="NumSharp.KeyError">This worker referenced a missing trial.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">This worker attempted to change a finished trial.</exception>
    private bool TrialExistsAndUpdatable(int trialId, OrderedDict<string, object?> log)
    {
        if (!_trials.ContainsKey(trialId))
        {
            if (IsIssuedByThisWorker(log))
                throw new KeyError(JournalStorage.NotFoundMsg);
            return false;
        }
        if (_trials[trialId].State.IsFinished())
        {
            if (IsIssuedByThisWorker(log))
                throw new UpdateFinishedTrialError(
                    string.Format(CultureInfo.InvariantCulture, JournalStorage.UnupdatableMsgFormat, _trials[trialId].Number));
            return false;
        }
        return true;
    }

    /// <param name="value">Decoded numeric field from a journal record.</param>
    /// <summary>Converts a decoded journal scalar using invariant numeric conventions.</summary>
    /// <returns>The converted scalar.</returns>
    /// <exception cref="System.FormatException">The scalar text is not numeric.</exception>
    /// <exception cref="System.OverflowException">The scalar exceeds the conversion range.</exception>
    /// <exception cref="System.InvalidCastException">The scalar does not support numeric conversion.</exception>
    private static int ToInt(object? value) => Convert.ToInt32(value, CultureInfo.InvariantCulture);

    /// <param name="value">Decoded integer field from a journal record, such as a reporting step.</param>
    /// <summary>Converts a decoded journal integer to 64 bits using invariant numeric conventions.</summary>
    /// <returns>The converted integer.</returns>
    /// <exception cref="System.FormatException">The scalar text is not numeric.</exception>
    /// <exception cref="System.OverflowException">The scalar exceeds Int64 (Python ints are unbounded).</exception>
    /// <exception cref="System.InvalidCastException">The scalar does not support numeric conversion.</exception>
    private static long ToLong(object? value) => Convert.ToInt64(value, CultureInfo.InvariantCulture);

    /// <param name="value">Decoded numeric field from a journal record.</param>
    /// <summary>Converts a decoded journal scalar using invariant numeric conventions.</summary>
    /// <returns>The converted scalar.</returns>
    /// <exception cref="System.FormatException">The scalar text is not numeric.</exception>
    /// <exception cref="System.OverflowException">The scalar exceeds the conversion range.</exception>
    /// <exception cref="System.InvalidCastException">The scalar does not support numeric conversion.</exception>
    private static double ToDouble(object? value) => value switch
    {
        double d => d,
        long l => l,
        bool b => b ? 1.0 : 0.0,
        _ => Convert.ToDouble(value, CultureInfo.InvariantCulture),
    };

    // ------------------------------------------------------------------ snapshots

    /// <summary>
    ///     Serializes the replay state in the v1 JSON snapshot format, OptunaSharp's format until plan 10, item 2.7.
    ///     [Misaligned] Not pickle bytes (see <see cref="JournalStorage.RestoreReplayResult" />);
    ///     the format is an OptunaSharp-internal JSON dump.
    /// </summary>
    /// <returns>UTF-8 bytes containing the OptunaSharp versioned replay snapshot.</returns>
    /// <exception cref="NumSharp.TypeError">An attribute value has no JSON representation.</exception>
    /// <exception cref="NumSharp.RuntimeError">An attribute value nests deeper than <see cref="PyJson.MaxDepth" /> within the snapshot.</exception>
    /// <remarks>
    ///     <see cref="Serialize" /> writes the binary v2 format and falls back to this one only when its writer fails,
    ///     so the outcome stays this method's (its bytes or its exception). Every OptunaSharp version reads v1, which
    ///     also makes it the parity tests' reference for what a restore must give.
    /// </remarks>
    internal byte[] SerializeV1()
    {
        var studies = new OrderedDict<string, object?>();
        foreach (var (studyId, study) in _studies)
        {
            studies[studyId.ToString(CultureInfo.InvariantCulture)] = new OrderedDict<string, object?>
            {
                ["study_name"] = study.StudyName,
                ["directions"] = study.Directions.Select(d => (object?)(int)d).ToList(),
                ["user_attrs"] = study.UserAttrs,
                ["system_attrs"] = study.SystemAttrs,
                ["trial_ids"] = _studyIdToTrialIds[studyId].Select(t => (object?)t).ToList(),
            };
        }

        var trials = new OrderedDict<string, object?>();
        foreach (var (trialId, trial) in _trials)
        {
            var distributions = new OrderedDict<string, object?>();
            foreach (var (k, dist) in trial.DistributionsDict)
                distributions[k] = Distribution.ToJson(dist);
            var @params = new OrderedDict<string, object?>();
            foreach (var (k, param) in trial.ParamsDict)
                @params[k] = trial.DistributionsDict[k].ToInternalRepr(param);

            trials[trialId.ToString(CultureInfo.InvariantCulture)] = new OrderedDict<string, object?>
            {
                ["number"] = trial.Number,
                ["state"] = (int)trial.State,
                ["value"] = trial.Values is { Count: 1 } ? trial.Values[0] : null,
                ["values"] = trial.Values is { Count: > 1 } ? trial.Values.Cast<object?>().ToList() : null,
                ["datetime_start"] = trial.DatetimeStart is null
                    ? null
                    : JournalDatetime.ToIsoUtc(trial.DatetimeStart.Value.ToUniversalTime()),
                ["datetime_complete"] = trial.DatetimeComplete is null
                    ? null
                    : JournalDatetime.ToIsoUtc(trial.DatetimeComplete.Value.ToUniversalTime()),
                ["distributions"] = distributions,
                ["params"] = @params,
                ["user_attrs"] = trial.UserAttrsDict,
                ["system_attrs"] = trial.SystemAttrsDict,
                ["intermediate_values"] = trial.IntermediateValues,
                ["study_id"] = _trialIdToStudyId[trialId],
            };
        }

        var payload = new OrderedDict<string, object?>
        {
            ["format"] = "optunasharp-journal-snapshot-v1",
            ["log_number_read"] = LogNumberRead,
            ["next_study_id"] = _nextStudyId,
            ["studies"] = studies,
            ["trials"] = trials,
        };
        return System.Text.Encoding.UTF8.GetBytes(PyJson.DumpsCompact(payload));
    }

    /// <summary>Deserializes a v1 JSON snapshot (<see cref="SerializeV1" />); <c>null</c> on failure.</summary>
    /// <param name="snapshot">UTF-8 bytes produced by the v1 snapshot serializer.</param>
    /// <returns>Restored replay state, or null for any format or content failure.</returns>
    /// <remarks>
    ///     Older OptunaSharp versions write v1, so mixed fleets and snapshots saved before plan 10, item 2.7 still
    ///     restore. The text is read by <see cref="PyJsonUtf8" />, which gives <see cref="PyJson.Loads" />'s values from
    ///     the bytes, and distributions come from the result's <see cref="JournalDistributionCache" />.
    /// </remarks>
    internal static JournalStorageReplayResult? TryDeserializeV1(byte[] snapshot)
    {
        try
        {
            if (PyJsonUtf8.Loads(snapshot) is not OrderedDict<string, object?> payload
                || payload.GetValueOrDefault("format") is not "optunasharp-journal-snapshot-v1")
            {
                return null;
            }

            var result = new JournalStorageReplayResult(string.Empty)
            {
                LogNumberRead = Convert.ToInt32(payload["log_number_read"], CultureInfo.InvariantCulture),
                _nextStudyId = Convert.ToInt32(payload["next_study_id"], CultureInfo.InvariantCulture),
            };

            foreach (var (studyIdStr, rawStudy) in (OrderedDict<string, object?>)payload["studies"]!)
            {
                int studyId = int.Parse(studyIdStr, CultureInfo.InvariantCulture);
                var studyDict = (OrderedDict<string, object?>)rawStudy!;
                result._studies[studyId] = new FrozenStudy(
                    studyName: (string)studyDict["study_name"]!,
                    direction: null,
                    userAttrs: (OrderedDict<string, object?>)studyDict["user_attrs"]!,
                    systemAttrs: (OrderedDict<string, object?>)studyDict["system_attrs"]!,
                    studyId: studyId,
                    directions: ((List<object?>)studyDict["directions"]!)
                        .Select(d => (StudyDirection)Convert.ToInt32(d, CultureInfo.InvariantCulture)));
                result._studyIdToTrialIds[studyId] = ((List<object?>)studyDict["trial_ids"]!)
                    .Select(t => Convert.ToInt32(t, CultureInfo.InvariantCulture)).ToList();
            }

            foreach (var (trialIdStr, rawTrial) in (OrderedDict<string, object?>)payload["trials"]!)
            {
                int trialId = int.Parse(trialIdStr, CultureInfo.InvariantCulture);
                var trialDict = (OrderedDict<string, object?>)rawTrial!;

                var distributions = new OrderedDict<string, BaseDistribution>();
                foreach (var (k, v) in (OrderedDict<string, object?>)trialDict["distributions"]!)
                    distributions[k] = result._distributionCache.FromJson((string)v!);
                var @params = new OrderedDict<string, object?>();
                foreach (var (k, p) in (OrderedDict<string, object?>)trialDict["params"]!)
                    @params[k] = distributions[k].ToExternalRepr(ToDouble(p));
                var intermediateValues = new OrderedDict<long, double>();
                foreach (var (k, v) in (OrderedDict<string, object?>)trialDict["intermediate_values"]!)
                    intermediateValues[long.Parse(k, CultureInfo.InvariantCulture)] = ToDouble(v);

                result._trials[trialId] = new FrozenTrial(
                    trialId: trialId,
                    number: Convert.ToInt32(trialDict["number"], CultureInfo.InvariantCulture),
                    state: (TrialState)Convert.ToInt32(trialDict["state"], CultureInfo.InvariantCulture),
                    @params: @params,
                    distributions: distributions,
                    userAttrs: (OrderedDict<string, object?>)trialDict["user_attrs"]!,
                    systemAttrs: (OrderedDict<string, object?>)trialDict["system_attrs"]!,
                    value: trialDict["value"] is { } v2 ? ToDouble(v2) : null,
                    values: trialDict["values"] is List<object?> vs ? vs.Select(v => ToDouble(v)) : null,
                    intermediateValues: intermediateValues,
                    datetimeStart: trialDict["datetime_start"] is string ds ? JournalDatetime.FromIsoToLocalNaive(ds) : null,
                    datetimeComplete: trialDict["datetime_complete"] is string dc ? JournalDatetime.FromIsoToLocalNaive(dc) : null);
                result._trialIdToStudyId[trialId] = Convert.ToInt32(trialDict["study_id"], CultureInfo.InvariantCulture);
            }

            return result;
        }
        catch (Exception)
        {
            return null;
        }
    }
}
