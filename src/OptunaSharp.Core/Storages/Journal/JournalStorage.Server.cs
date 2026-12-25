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
///     <para>Everything here runs under the storage's lock.</para>
/// </remarks>
public partial class JournalStorage : IOutageAware
{
    // How often one operation follows the server into another history before it gives up. A second failover during the repair of the first is
    // possible; a server that changes its history all the time is two servers behind one address.
    private const int MaxRepairs = 5;

    private readonly IServerJournal? _server;
    private JournalTail _tail = new();

    // What this storage has written to, in the journal's own ids: there its values are newer than the server's after a loss.
    private readonly HashSet<int> _writtenTrials = new();
    private readonly HashSet<(int Study, bool System, string Key)> _writtenStudyAttrs = new();

    private JournalPlaces? _places; // null until something has been lost, which spares every other storage the look-ups
    private IReadOnlyList<OrderedDict<string, object?>> _inFlight = Array.Empty<OrderedDict<string, object?>>(); // the present operation's records
    private object? _history;
    private int _repairs;
    private int _failedRepairs; // in a row, without a single successful read in between
    private int _repairIds;

    /// <summary>The watch over the server behind the journal, for Core's worker loop; null for a journal on the disk.</summary>
    OutageWatch? IOutageAware.Outages => _server?.Outages;

    /// <inheritdoc />
    internal override object History => _history ?? this;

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
                if (_backend is IBaseJournalSnapshot snapshots && snapshots.LoadSnapshot() is { } snapshot)
                {
                    RestoreReplayResult(snapshot);
                    try
                    {
                        _tail = server.Remember(_tail.Next);
                    }
                    catch (JournalRewoundException e)
                    {
                        Repair(server, e); // the snapshot knows more than the journal, or something else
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
                _writtenTrials.Add(place);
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
                    _writtenStudyAttrs.Add((study, system, key));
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
        IReadOnlyList<OrderedDict<string, object?>> pending = logs;
        try
        {
            for (int attempts = 1; ; attempts++)
            {
                int repairs = _repairs;
                try
                {
                    server.Append(pending, _tail);
                    sync();
                    // Acknowledged is not kept: the server may have died before its replica had the record.
                    if (!_tail.TakeLoss() && _repairs == repairs)
                        return;
                }
                catch (JournalRewoundException e)
                {
                    Repair(server, e);
                }
                catch (Exception)
                {
                    // Another worker had read the record before it was lost, and has put it back while it was written here for the second time.
                    // The second one is refused then ("Trial has already finished"), which is no failure of the operation.
                    if (attempts == 1 || !logs.All(IsSettled))
                        throw;
                    return;
                }
                if (attempts > MaxRepairs)
                    throw new StorageInternalError($"{server.Server} acknowledges records and does not keep them.");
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
                return _replayResult.GetAllStudies().Any(study => study.StudyName == (string)log["study_name"]!);
            case JournalOperation.DeleteStudy:
                return _replayResult.GetAllStudies().All(study => study.StudyId != (int)log["study_id"]!);
            case JournalOperation.CreateTrial:
                if (log["datetime_start"] is not string start
                    || _replayResult.FindStarted((int)log["study_id"]!, JournalDatetime.FromIsoToLocalNaive(start)) is not { } trialId)
                    return false;
                _replayResult.LastCreatedTrialIdByThisProcess = trialId;
                return true;
            case JournalOperation.SetTrialStateValues:
                if (_replayResult.TryGetTrial((int)log["trial_id"]!) is not { } trial)
                    return false;
                if (IsClaim(log))
                    return trial.State != TrialState.Waiting; // ours, or somebody else was quicker; HasClaimed tells which
                var values = log["values"] as List<object?>;
                return trial.State.IsFinished() && (int)trial.State == (int)log["state"]!
                    && (trial.Values?.Count ?? 0) == (values?.Count ?? 0)
                    && (values is null || trial.Values!.Zip(values, (a, b) => a.Equals((double)b!)).All(same => same));
            default:
                return false;
        }
    }

    /// <summary>
    ///     Whether an enqueued trial may be claimed under its id. While a trial of this process that has moved is still running under the same
    ///     number, everything the claimed trial stores would go to that one, so the claim is left to another worker, or for later.
    /// </summary>
    /// <param name="trialId">The enqueued trial's id in the journal.</param>
    /// <returns><c>false</c> when the id is still in use.</returns>
    private bool CanClaim(int trialId)
    {
        if (_places is null || !_places.HasMoved(trialId))
            return true;
        if (_replayResult.TryGetTrial(_places.Trial(trialId)) is { } moved && !moved.State.IsFinished())
            return false;
        _places.Release(trialId);
        return true;
    }

    /// <summary>Whether a claim has succeeded, when the server has lost records while it was made.</summary>
    /// <param name="log">The claim's record, with the trial's present id.</param>
    /// <returns><c>true</c> when the trial runs since the moment of this claim.</returns>
    private bool HasClaimed(OrderedDict<string, object?> log)
        => _replayResult.TryGetTrial((int)log["trial_id"]!) is { State: TrialState.Running } trial
            && trial.DatetimeStart == JournalDatetime.FromIsoToLocalNaive((string)log["datetime_start"]!);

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
    /// <exception cref="StorageInternalError">The server comes back with yet another history each time.</exception>
    /// <exception cref="Exception">
    ///     The server has not come back in time. The storage is unchanged then, and the next operation begins the repair anew.
    /// </exception>
    private void Repair(IServerJournal server, JournalRewoundException cause)
    {
        JournalStorageReplayResult known = _replayResult;
        while (true)
        {
            if (++_failedRepairs > MaxRepairs)
                throw new StorageInternalError(
                    $"{server.Server} comes back with another history of the journal each time. Do several servers answer at this address?", cause);
            try
            {
                (JournalStorageReplayResult found, JournalTail tail) = ReadAgain(server);
                (JournalRepair repair, JournalRepair.Amount putBack) = PutBack(server, known, found, tail);
                GoOver(server, known, found, tail, repair, putBack);
                return;
            }
            catch (JournalRewoundException e)
            {
                cause = e; // once more, while this was going on
            }
        }
    }

    /// <summary>Replays the server's journal from its snapshot, or from its beginning.</summary>
    /// <param name="server">The backend.</param>
    /// <returns>The state, and the memory of the journal's end that belongs to it.</returns>
    /// <exception cref="JournalRewoundException">The server has lost records again.</exception>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private (JournalStorageReplayResult State, JournalTail Tail) ReadAgain(IServerJournal server)
    {
        // Replayed as nobody: a record of this worker's that was refused at its time would raise its error once more.
        const string nobody = "";
        if (_backend is IBaseJournalSnapshot snapshots && snapshots.LoadSnapshot() is { } snapshot
            && JournalStorageReplayResult.TryDeserialize(snapshot) is { } saved)
        {
            saved.ResetWorkerState(nobody);
            try
            {
                JournalTail rest = server.Remember(saved.LogNumberRead);
                saved.ApplyLogs(server.ReadOn(rest));
                return (saved, rest);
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
    /// <returns>Where everything is now, and what was put back.</returns>
    /// <exception cref="JournalRewoundException">The server has lost records again.</exception>
    /// <exception cref="Exception">The server has not come back in time.</exception>
    private (JournalRepair Repair, JournalRepair.Amount PutBack) PutBack(
        IServerJournal server, JournalStorageReplayResult known, JournalStorageReplayResult found, JournalTail tail)
    {
        // New for every batch. A second loss makes a second repair write the same things once more, perhaps under the same numbers, and a worker that
        // had read the first batch would take the second one for it, whatever stands before it.
        string NewWorkerId() => string.Create(CultureInfo.InvariantCulture, $"{_workerIdPrefix}repair{++_repairIds}");
        JournalRepair.Amount putBack = default;
        JournalRepair repair = found.CompareWith(known, NewWorkerId(), _writtenTrials, _writtenStudyAttrs);
        // The studies come in one round and their trials in the next. What is still missing after some more was refused, because it contradicts
        // what others have written since, and would be refused for ever.
        for (int round = 0; repair.Records.Count > 0 && round < 4; round++)
        {
            using (server.TakeTurnToRepair())
            {
                // Another worker may have put the same things back while this one waited for its turn.
                found.ApplyLogs(server.ReadOn(tail));
                repair = found.CompareWith(known, NewWorkerId(), _writtenTrials, _writtenStudyAttrs);
                if (repair.Records.Count == 0)
                    break;
                putBack += repair.Missing;
                server.Append(repair.Records, tail);
                found.ApplyLogs(server.ReadOn(tail));
                if (tail.TakeLoss())
                    throw new JournalRewoundException();
            }
            repair = found.CompareWith(known, NewWorkerId(), _writtenTrials, _writtenStudyAttrs);
        }
        return (repair, putBack);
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
        int TrialNow(int place) => place >= 0 && place < repair.Trials.Length ? repair.Trials[place] : -1;
        int StudyNow(int place) => repair.Studies.GetValueOrDefault(place, -1);

        (_places ??= new JournalPlaces()).Follow(known, repair);
        foreach (var log in _inFlight)
        {
            if (log.TryGetValue("trial_id", out object? trial))
                log["trial_id"] = TrialNow((int)trial!);
            else if (log.TryGetValue("study_id", out object? study))
                log["study_id"] = StudyNow((int)study!);
        }

        var moved = new List<string>();
        var trials = _writtenTrials.ToList();
        _writtenTrials.Clear();
        foreach (int place in trials)
        {
            int now = TrialNow(place);
            if (now < 0)
                continue;
            _writtenTrials.Add(now);
            FrozenTrial before = known.GetTrial(place), after = found.GetTrial(now);
            if (before.Number != after.Number && !before.State.IsFinished())
                moved.Add(string.Create(CultureInfo.InvariantCulture, $"trial {before.Number} goes on as trial {after.Number}"));
        }
        var attrs = _writtenStudyAttrs.ToList();
        _writtenStudyAttrs.Clear();
        foreach (var (study, system, key) in attrs)
            if (StudyNow(study) >= 0)
                _writtenStudyAttrs.Add((StudyNow(study), system, key));

        found.ResetWorkerState(_workerIdPrefix);
        (_replayResult, _tail, _history) = (found, tail, new object());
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
