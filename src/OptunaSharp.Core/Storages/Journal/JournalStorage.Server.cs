using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The part of <see cref="JournalStorage" /> that works on a server instead of a file: it keeps a worker going when the server comes
///     back from an outage without the journal's last records.
/// </summary>
/// <remarks>
///     <para>
///         The replay state is only right for the history it was replayed from. After a failover to a replica that was behind, or a
///         restart from an older copy on disk, the numbers of the journal go on from an earlier point, and a storage that read on where it
///         had stopped would skip other workers' records and store its values in other workers' trials. The backend notices this at the
///         first operation (<see cref="JournalRewoundException" />). This part then reads the journal again, puts back what the
///         worker still knows and the server has lost, and finds the worker's trials again.
///     </para>
///     <para>
///         With a waiting time of zero (<see cref="StorageOutage" />) nothing is put back. A worker that had read the lost records ends then,
///         because it cannot go on without mixing up trials, and a new one reads the journal as the server has it.
///     </para>
///     <para>Everything here runs under the storage's lock.</para>
/// </remarks>
public partial class JournalStorage : IOutageAware
{
    // How often one operation follows the server into another history before it gives up. A second failover during the repair of the first is
    // possible; a server that changes its history all the time is two servers behind one address.
    private const int MaxRepairs = 5;

    // How often a repair is worked out anew because somebody has written in the meantime. After a loss nearly nobody does for some seconds.
    private const int MaxInterruptions = 30;

    private readonly IServerJournal? _server;
    private JournalTail _tail = new();

    private readonly JournalOwnWork _own = new();

    private JournalPlaces? _places; // null until something has been lost, which spares every other storage the look-ups
    private IReadOnlyList<OrderedDict<string, object?>> _inFlight = Array.Empty<OrderedDict<string, object?>>(); // the present operation's records
    private object? _history;
    private bool _repeated; // whether the present operation's record was lost once, so that others may have put it back
    private readonly Dictionary<int, int> _waitingRead = new(); // by thread, the value of _repairs when it last read which trials are waiting
    private int _repairs;
    private int _failedRepairs; // in a row, without a single successful read in between
    private int _repairIds;

    /// <summary>The watch over the server behind the journal, for Core's worker loop; null for a journal on the disk.</summary>
    OutageWatch? IOutageAware.Outages => _server?.Outages;

    /// <summary>How often this storage has gone over to another history after a loss. Tests look at it, to know that they have tested that.</summary>
    internal int Repairs => _repairs;

    /// <inheritdoc />
    internal override object History => _history ?? this;

    /// <summary>Makes a state this storage's own.</summary>
    /// <param name="state">The state; its place in the journal is in <see cref="_tail" /> already.</param>
    private void Use(JournalStorageReplayResult state)
    {
        _replayResult = state;
        if (_server is not null)
            state.IsExpected = () => _tail.LastWasExpected;
    }

    /// <summary>Restores the server's snapshot and reads the rest of the journal, for the constructor.</summary>
    /// <param name="server">The backend.</param>
    /// <exception cref="Exception">The server does not answer or refuses the connection; the reason comes first in the message.</exception>
    private void OpenOnServer(IServerJournal server)
    {
        // Nothing waits here: a wrong address or password has to show when the worker starts, not five minutes later.
        using (OutageWatch.FailAtOnce())
        {
            try
            {
                if (server.LoadSnapshot() is var (snapshot, mark)
                    && JournalStorageReplayResult.TryDeserialize(snapshot) is { SnapshotAnchor: { } anchor } saved)
                {
                    for (bool waited = false; ; waited = true)
                    {
                        try
                        {
                            if (server.Remember(saved.LogNumberRead, mark, anchor) is { } tail)
                                RestoreState(saved, tail);
                            break;
                        }
                        catch (JournalRewoundException) when (!waited)
                        {
                            // The snapshot knows more than the journal, so the server has just lost something. The workers that are at it
                            // can put it back exactly as it was, unless this one writes before them.
                            server.WaitForOthers();
                        }
                        catch (JournalRewoundException e)
                        {
                            if (PutsBack(server))
                            {
                                RestoreState(saved, new JournalTail(saved.LogNumberRead));
                                Repair(server, e);
                                break;
                            }
                            // Nobody holds an id of this storage yet, so it can do without the snapshot of a history that is gone.
                            (JournalStorageReplayResult state, _tail) = ReadAgain(server, whole: true);
                            state.ResetWorkerState(_workerIdPrefix);
                            Use(state);
                            break;
                        }
                    }
                }
                SyncWithServer(server);
            }
            catch (Exception e) when (server.CannotOpen(e) is var explained && !ReferenceEquals(explained, e))
            {
                throw explained;
            }
            server.CheckServer();
        }
    }

    /// <summary>Whether this worker puts lost records back: always, unless waiting for outages is switched off.</summary>
    /// <param name="server">The backend, whose setting decides.</param>
    /// <returns><c>false</c> with a waiting time of zero.</returns>
    private static bool PutsBack(IServerJournal server) => server.Outages!.Tolerance > TimeSpan.Zero;

    /// <summary>The journal's id of a trial.</summary>
    /// <param name="trialId">The id as the caller holds it.</param>
    /// <returns>The same id, unless the trial had to be put back in another place.</returns>
    private int TrialPlace(int trialId) => _places is null ? trialId : _places.Trial(trialId);

    /// <summary>The journal's id of a study.</summary>
    /// <param name="studyId">The id as the caller holds it.</param>
    /// <returns>The same id, unless the study had to be put back in another place.</returns>
    private int StudyPlace(int studyId) => _places is null ? studyId : _places.Study(studyId);

    /// <summary>The id to hand out for a study.</summary>
    /// <param name="place">The journal's id.</param>
    /// <returns>The same id, unless the study had to be put back in another place.</returns>
    private int StudyIdOf(int place) => _places is null ? place : _places.StudyId(place);

    /// <summary>
    ///     A study that stands in the way of a new one although this storage has deleted it. The server has lost the deletion, or a worker that had not read of it
    ///     has put the study back. That happens to a study without trials only: nothing tells the other workers which one was deleted, while the others are
    ///     recognized by their trials and deleted again in the repair.
    /// </summary>
    /// <param name="studyName">The new study's name.</param>
    /// <returns>The journal's id of the old study; null when the study of that name is somebody else's or in use.</returns>
    private int? Leftover(string studyName)
        => _server is not null && _own.DeletedNames.Contains(studyName) ? _replayResult.FindUnused(studyName, _workerIdPrefix) : null;

    /// <summary>Whether a record claims an enqueued trial, whose id the caller has just read from the journal and holds for nothing else.</summary>
    /// <param name="log">The record.</param>
    /// <returns><c>true</c> when it does.</returns>
    private static bool IsClaim(OrderedDict<string, object?> log)
        => OperationOf(log) == JournalOperation.SetTrialStateValues && (int)log["state"]! == (int)TrialState.Running;

    /// <summary>The operation of a record that this storage has built.</summary>
    /// <param name="log">The record.</param>
    /// <returns>The operation.</returns>
    private static JournalOperation OperationOf(OrderedDict<string, object?> log) => (JournalOperation)(int)log["op_code"]!;

    /// <summary>
    ///     Replaces the ids in records that are about to be written by the journal's, and notes what this storage writes to.
    /// </summary>
    /// <param name="logs">The records, with the ids that the callers hold.</param>
    private void Address(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        foreach (var log in logs)
        {
            if (log.TryGetValue("trial_id", out object? trial))
            {
                int place = IsClaim(log) ? (int)trial! : TrialPlace((int)trial!);
                log["trial_id"] = place;
                _own.Trials.Add(place);
            }
            else if (log.TryGetValue("study_id", out object? study))
            {
                int place = StudyPlace((int)study!);
                log["study_id"] = place;
                Note(place, log.GetValueOrDefault("user_attr"), system: false);
                Note(place, log.GetValueOrDefault("system_attr"), system: true);
            }
        }

        void Note(int study, object? attrs, bool system)
        {
            if (attrs is OrderedDict<string, object?> written)
                foreach (string key in written.Keys)
                    _own.StudyAttrs.Add((study, system, key));
        }
    }

    /// <summary>
    ///     Appends the records of one operation and applies all unread records. The records are in the journal afterwards, also when the
    ///     server went away or lost its last records in between.
    /// </summary>
    /// <param name="server">The backend.</param>
    /// <param name="logs">The records, with the ids that the callers hold.</param>
    /// <param name="sync">Applies the unread records; raises this worker's own refused ones.</param>
    /// <exception cref="Exception">The server has not come back in time, or an operation is refused.</exception>
    private void AppendToServer(IServerJournal server, IReadOnlyList<OrderedDict<string, object?>> logs, Action sync)
    {
        Address(logs);
        _inFlight = logs; // a repair moves their ids along
        _repeated = false;
        IReadOnlyList<OrderedDict<string, object?>> pending = logs;
        try
        {
            for (int attempts = 1; ; attempts++)
            {
                int repairs = _repairs;
                try
                {
                    // The third attempt goes without the sign: whoever has put the record back did it without effect, so this one has to
                    // meet the same refusal, for the caller to hear of it.
                    server.Append(pending, _tail, attempts <= 2 ? SignOf(logs) : "", _repeated);
                    sync();
                    // Acknowledged is not kept: the server may have died before its replica had the record.
                    if (!_tail.TakeLoss() && _repairs == repairs)
                        return;
                    if (!PutsBack(server))
                        throw Lost(server, null);
                }
                catch (JournalRewoundException e)
                {
                    Repair(server, e);
                }
                catch (Exception)
                {
                    // Another worker had read the record before it was lost, and has put it back while it was written here for the second time.
                    // The second one is refused then ("Trial has already finished"), which is no failure of the operation. After a single
                    // attempt this can only be told by the time in the record: a study of the same name may be somebody else's.
                    if (!logs.All(log => IsSettled(log) && (_repeated || TimeOf(log) is not null)))
                        throw;
                    return;
                }
                if (attempts > MaxRepairs)
                    throw new StorageInternalError($"{server.Server} acknowledges records and does not keep them.");
                _repeated = true;
                // Write again what is not there, but only after the other workers had their time to put back what they had read, or the journal gets
                // some of it twice. Repeating an attribute, a parameter or an intermediate value changes nothing, so a batch of them is
                // simply written again.
                server.WaitForOthers();
                SyncWithServer(server);
                pending = logs.Where(log => !IsSettled(log)).ToList();
                if (pending.Count == 0)
                    return;
                // The same bytes under the same number would hide from a third worker that the records before it are others now. Readers skip a
                // field they do not know, Python's and Rustuna's too.
                foreach (var log in pending)
                    log["attempt"] = attempts + 1;
            }
        }
        catch
        {
            _tail.Forget();
            throw;
        }
        finally
        {
            _inFlight = Array.Empty<OrderedDict<string, object?>>();
        }
    }

    /// <summary>
    ///     A piece of a record's text that is still in it when another worker puts it back in its own words, and by which the record is found then
    ///     (<see cref="IServerJournal.Append" />).
    /// </summary>
    /// <param name="logs">The records of one operation, as they are about to be written.</param>
    /// <returns>The text; empty for operations that can be written twice without harm.</returns>
    private static string SignOf(IReadOnlyList<OrderedDict<string, object?>> logs)
    {
        if (logs.Count != 1)
            return "";
        OrderedDict<string, object?> log = logs[0];
        return OperationOf(log) switch
        {
            JournalOperation.CreateStudy => $"\"study_name\": {PyJson.Dumps(log["study_name"])}",
            // Only in a deletion does a record end with the study's id.
            JournalOperation.DeleteStudy => string.Create(CultureInfo.InvariantCulture, $"\"study_id\": {log["study_id"]}}}"),
            // Another trial may have started in the same microsecond. It is another worker's then.
            _ when TimeOf(log) is { } time && log.ContainsKey("datetime_start")
                => $"{PyJson.Dumps(time)}, \"{JournalStorageReplayResult.RunnerField}\": {PyJson.Dumps(log["worker_id"])}",
            _ => TimeOf(log) is { } time ? PyJson.Dumps(time) : "",
        };
    }

    /// <summary>The time, to the microsecond, at which this process created, claimed or finished a trial.</summary>
    /// <param name="log">The operation's record.</param>
    /// <returns>The time as it stands in the record; null for any other operation.</returns>
    private static string? TimeOf(OrderedDict<string, object?> log) => OperationOf(log) switch
    {
        // A copy of another trial has that one's time, so it could be taken for the original.
        JournalOperation.CreateTrial when !log.ContainsKey("state") => log["datetime_start"] as string,
        JournalOperation.SetTrialStateValues => (log.GetValueOrDefault("datetime_start") ?? log.GetValueOrDefault("datetime_complete")) as string,
        _ => null,
    };

    /// <summary>
    ///     Whether an operation needs no second attempt after the server has lost records, because the journal has its effect: the record survived,
    ///     or another worker that had read it put it back as part of a trial.
    /// </summary>
    /// <param name="log">The operation's record, with the journal's present ids.</param>
    /// <returns><c>true</c> when writing it again would add something twice, or be refused.</returns>
    private bool IsSettled(OrderedDict<string, object?> log)
    {
        switch (OperationOf(log))
        {
            case JournalOperation.CreateStudy:
                // One that somebody else has created under the name in the meantime is not this one: the creation is refused then, as it would have been.
                return _replayResult.GetAllStudies().Any(study => study.StudyName == (string)log["study_name"]!
                    && _replayResult.CanBeCreatedBy(study.StudyId, (string)log["worker_id"]!));
            case JournalOperation.DeleteStudy:
                return _replayResult.GetAllStudies().All(study => study.StudyId != (int)log["study_id"]!);
            case JournalOperation.CreateTrial:
                if (log["datetime_start"] is not string start
                    || _replayResult.FindUntouched(
                        (int)log["study_id"]!, JournalDatetime.FromIsoToLocalNaive(start), (string)log["worker_id"]!) is not { } trialId)
                    return false;
                _replayResult.LastCreatedTrialIdByThisProcess = trialId;
                return true;
            case JournalOperation.SetTrialStateValues:
                if (_replayResult.TryGetTrial((int)log["trial_id"]!) is not { } trial)
                    return false;
                if (IsClaim(log))
                    return trial.State != TrialState.Waiting; // ours, or somebody else was quicker; HasClaimed tells which
                // By the time, not by the values: a trial that somebody else has finished with the same result was still not finished here.
                return trial.State.IsFinished() && log.GetValueOrDefault("datetime_complete") is string end
                    && trial.DatetimeComplete == JournalDatetime.FromIsoToLocalNaive(end);
            default:
                return false;
        }
    }

    /// <summary>Notes that the calling thread is reading which trials wait, because their ids are only good for the history they were read from.</summary>
    private void NoteWaitingRead()
    {
        if (_server is not null)
            _waitingRead[Environment.CurrentManagedThreadId] = _repairs;
    }

    /// <summary>
    ///     Whether an enqueued trial may be claimed under its id. When the server has lost records since the caller read the id, it may belong to any
    ///     trial by now, of another study even. And while a trial of this process that has moved is still running under the same number, everything
    ///     the claimed trial stores would go to that one. In both cases the claim is left to another worker, or for later.
    /// </summary>
    /// <param name="trialId">The enqueued trial's id in the journal.</param>
    /// <returns><c>false</c> when the id is not to be used.</returns>
    private bool CanClaim(int trialId)
    {
        if (_repairs == 0)
            return true;
        // A caller on another thread than the reader's, such as a client of a gRPC server, is not known here. So the trial is looked at as well.
        if (_waitingRead.GetValueOrDefault(Environment.CurrentManagedThreadId, _repairs) != _repairs
            || _replayResult.TryGetTrial(trialId) is not { State: TrialState.Waiting })
            return false;
        if (_places is null || !_places.HasMoved(trialId))
            return true;
        if (_replayResult.TryGetTrial(_places.Trial(trialId)) is { } moved && !moved.State.IsFinished())
            return false;
        _places.Release(trialId);
        return true;
    }

    /// <summary>Whether a claim has succeeded that was written more than once, or while the server lost records.</summary>
    /// <param name="log">The claim's record, with the trial's present id.</param>
    /// <returns><c>true</c> when the trial runs since the moment of this claim, whoever has put that into the journal.</returns>
    /// <remarks>An undisturbed claim is not decided by this: two workers can claim a trial in the same microsecond.</remarks>
    private bool HasClaimed(OrderedDict<string, object?> log)
        => _replayResult.TryGetTrial((int)log["trial_id"]!) is { State: TrialState.Running } trial
            && trial.DatetimeStart == JournalDatetime.FromIsoToLocalNaive((string)log["datetime_start"]!)
            && _replayResult.CanBeRunBy(trial.TrialId, (string)log["worker_id"]!);

    /// <summary>Applies all unread records, after repairing the journal when the server has lost some that were read.</summary>
    /// <param name="server">The backend.</param>
    /// <exception cref="Exception">The server has not come back in time, or an operation of this worker is refused.</exception>
    private void SyncWithServer(IServerJournal server)
    {
        while (true)
        {
            try
            {
                _replayResult.ApplyLogs(server.ReadOn(_tail));
                _failedRepairs = 0;
                return;
            }
            catch (JournalRewoundException e)
            {
                Repair(server, e);
            }
        }
    }

    /// <summary>
    ///     Goes over to the history that the server has now: reads it, puts back what it lacks and this storage still knows, and finds the
    ///     places of the studies and trials that somebody holds ids of.
    /// </summary>
    /// <param name="server">The backend.</param>
    /// <param name="cause">How it was noticed.</param>
    /// <exception cref="StorageInternalError">
    ///     The server comes back with yet another history each time, or putting records back is switched off (<see cref="PutsBack" />).
    /// </exception>
    /// <exception cref="Exception">
    ///     The server has not come back in time. The storage is unchanged then, and the next operation begins the repair anew.
    /// </exception>
    private void Repair(IServerJournal server, JournalRewoundException cause)
    {
        if (!PutsBack(server))
            throw Lost(server, cause);
        JournalStorageReplayResult known = _replayResult;
        bool whole = false;
        while (true)
        {
            if (++_failedRepairs > MaxRepairs)
                throw new StorageInternalError(
                    $"{server.Server} comes back with another history of the journal each time. Do several servers answer at this address?", cause);
            try
            {
                (JournalStorageReplayResult found, JournalTail tail) = ReadAgain(server, whole);
                if (PutBack(server, known, found, tail) is var (repair, putBack))
                {
                    GoOver(server, known, found, tail, repair, putBack);
                    return;
                }
                whole = true; // which takes longer, and answers the question that the snapshot has left open
                _failedRepairs--;
            }
            catch (JournalRewoundException e)
            {
                cause = e; // once more, while this was going on
            }
        }
    }

    /// <summary>The error that ends a worker after a loss when nothing is put back.</summary>
    /// <param name="server">The backend.</param>
    /// <param name="cause">How it was noticed; null when a record of this worker's own is gone.</param>
    /// <returns>The exception. Every later operation of this storage raises it again, because the storage still holds the old history.</returns>
    private static StorageInternalError Lost(IServerJournal server, JournalRewoundException? cause)
        => new($"{server.Server} has come back without the last records of the journal, as after a failover to a replica that was behind, or a "
            + "restart from an older copy. This worker had read them, and its trials may belong to others by now, so it cannot go on. "
            + "Start it again; or let the workers put lost records back, by not setting the waiting time for outages to zero.", cause);

    /// <summary>Replays the server's journal from its snapshot, or from its beginning.</summary>
    /// <param name="server">The backend.</param>
    /// <param name="whole">Whether to read it from its beginning in any case.</param>
    /// <returns>The state, and the memory of the journal's end that belongs to it.</returns>
    /// <exception cref="JournalRewoundException">The server has lost records again.</exception>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private (JournalStorageReplayResult State, JournalTail Tail) ReadAgain(IServerJournal server, bool whole)
    {
        // Replayed as nobody: a record of this worker's that was refused at its time would raise its error once more.
        const string nobody = "";
        if (!whole && server.LoadSnapshot() is var (snapshot, mark)
            && JournalStorageReplayResult.TryDeserialize(snapshot) is { SnapshotAnchor: { } anchor } saved)
        {
            saved.ResetWorkerState(nobody);
            try
            {
                if (server.Remember(saved.LogNumberRead, mark, anchor) is { } rest)
                {
                    saved.ApplyLogs(server.ReadOn(rest));
                    return (saved, rest);
                }
            }
            catch (JournalRewoundException)
            {
                // The snapshot was taken from the history that is lost, so it knows more than the journal and is of no use for reading it.
            }
        }
        var state = new JournalStorageReplayResult(nobody);
        var tail = new JournalTail();
        state.ApplyLogs(server.ReadOn(tail));
        return (state, tail);
    }

    /// <summary>Adds to the server's journal what it lacks and this storage still knows.</summary>
    /// <param name="server">The backend.</param>
    /// <param name="known">The state before the loss.</param>
    /// <param name="found">The state replayed from the server's journal; brought up to date here.</param>
    /// <param name="tail">The memory that belongs to it.</param>
    /// <returns>
    ///     Where everything is now, and what was put back; null when the state came from a snapshot that leaves a question open
    ///     (<see cref="JournalRepair.Unsure" />).
    /// </returns>
    /// <exception cref="JournalRewoundException">The server has lost records again.</exception>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private (JournalRepair Repair, JournalRepair.Amount PutBack)? PutBack(
        IServerJournal server, JournalStorageReplayResult known, JournalStorageReplayResult found, JournalTail tail)
    {
        // New for every batch. A second loss makes a second repair write the same things once more, perhaps under the same numbers, and a worker that
        // had read the first batch would take the second one for it, whatever stands before it.
        string NewWorkerId() => string.Create(CultureInfo.InvariantCulture, $"{_workerIdPrefix}repair{++_repairIds}");
        JournalRepair.Amount putBack = default;
        _own.PutBack.Clear();
        JournalRepair repair = found.CompareWith(known, NewWorkerId(), _own);
        // The studies come in one round and their trials in the next. What is still missing after some more was refused, because it contradicts
        // what others have written since, and would be refused for ever.
        for (int round = 0, interruptions = 0; repair.Records.Count > 0 && round < 4; round++)
        {
            using (server.TakeTurnToRepair())
            {
                while (true)
                {
                    // Another worker may have put the same things back while this one waited for its turn.
                    found.ApplyLogs(server.ReadOn(tail));
                    repair = found.CompareWith(known, NewWorkerId(), _own);
                    if (repair.Records.Count == 0) // or there is a question
                        break;
                    // The turn keeps other repairs away, but not a worker that knows of no loss. When it claims a waiting trial at this very moment,
                    // the values that belong to the trial's first owner must not get into it. So the records are only written while the
                    // journal is what they were worked out from. A fleet that never pauses cannot hold them up for ever.
                    bool onlyNext = interruptions < MaxInterruptions;
                    if (!server.Append(repair.Records, tail, onlyNext: onlyNext))
                    {
                        interruptions++;
                        continue;
                    }
                    putBack += repair.Missing;
                    if (onlyNext) // so the next ids are those of the studies in it
                        _own.PutBack.UnionWith(Enumerable.Range(found.NextStudyId, repair.Records.Count(log => OperationOf(log) == JournalOperation.CreateStudy)));
                    found.ApplyLogs(server.ReadOn(tail));
                    break;
                }
                if (tail.TakeLoss())
                    throw new JournalRewoundException();
            }
            repair = found.CompareWith(known, NewWorkerId(), _own);
        }
        return repair.Unsure ? null : (repair, putBack);
    }

    /// <summary>Makes the new history this storage's own, and tells the log.</summary>
    /// <param name="server">The backend.</param>
    /// <param name="known">The state before the loss.</param>
    /// <param name="found">The state now.</param>
    /// <param name="tail">The memory that belongs to it.</param>
    /// <param name="repair">Where everything is now.</param>
    /// <param name="putBack">What was put back.</param>
    private void GoOver(
        IServerJournal server, JournalStorageReplayResult known, JournalStorageReplayResult found, JournalTail tail,
        JournalRepair repair, JournalRepair.Amount putBack)
    {
        (_places ??= new JournalPlaces()).Follow(known, repair);
        foreach (var log in _inFlight)
        {
            if (log.TryGetValue("trial_id", out object? trial))
                log["trial_id"] = repair.TrialNow((int)trial!);
            else if (log.TryGetValue("study_id", out object? study))
                log["study_id"] = repair.StudyNow((int)study!);
        }

        var moved = new List<string>();
        foreach (int place in _own.Trials.Where(place => repair.TrialNow(place) >= 0))
        {
            FrozenTrial before = known.GetTrial(place), after = found.GetTrial(repair.TrialNow(place));
            if (before.Number != after.Number && !before.State.IsFinished())
                moved.Add(string.Create(CultureInfo.InvariantCulture, $"trial {before.Number} goes on as trial {after.Number}"));
        }
        _own.Follow(repair);

        found.ResetWorkerState(_workerIdPrefix);
        found.RememberDeletionsOf(known);
        found.RememberWorkersOf(known, repair);
        (_tail, _history) = (tail, new object());
        Use(found);
        _repairs++;

        string done = putBack == default
            ? "What this worker still knew is all there."
            : $"This worker has put back what it still knew and nobody else had: {putBack}.";
        if (moved.Count > 0)
            done += " Other workers have written meanwhile, so " + string.Join(", ", moved.Take(5)) + (moved.Count > 5 ? ", and so on." : ".");
        _logger.Warning(
            $"{server.Server} has come back without the last records of the journal, as after a failover to a replica that was behind, or a " +
            $"restart from an older copy. {done}");
    }

    /// <summary>
    ///     Saves a replay snapshot when a new study's or trial's id has reached the interval. A failure is logged and not thrown: the snapshot
    ///     only makes the next opening faster, and the study or trial that has just been created is stored in any case.
    /// </summary>
    /// <param name="id">The id of the new study or trial.</param>
    /// <remarks>
    ///     [Misaligned] Python lets the error through, so that every hundredth <c>ask</c> fails once a study's snapshot has
    ///     outgrown what Redis accepts as one value (512 MB).
    /// </remarks>
    private void SaveSnapshotAt(int id)
    {
        if (_backend is not IBaseJournalSnapshot snapshots || id == 0 || id % _snapshotInterval != 0)
            return;
        try
        {
            _replayResult.SnapshotAnchor = _server is null ? SnapshotAnchor(_replayResult.LogNumberRead) : _tail.SnapshotAnchor();
            if (_replayResult.SnapshotAnchor is null)
                return;
            byte[] snapshot = _replayResult.Serialize();
            if (_server is null)
                snapshots.SaveSnapshot(snapshot);
            else
                _server.SaveSnapshot(snapshot, _tail);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            _logger.Warning(
                $"The snapshot of the journal has not been saved ({OutageWatch.Reason(e)}). Nothing is lost; until one is saved, a worker that " +
                "opens the study has more records to read.");
        }
    }
}
