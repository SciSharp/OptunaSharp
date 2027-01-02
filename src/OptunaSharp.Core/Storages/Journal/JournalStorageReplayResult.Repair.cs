using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     What a journal that came back without its last records lacks, compared with what one worker remembers, and where the studies and
///     trials that the worker knows are found in it.
/// </summary>
internal sealed class JournalRepair
{
    /// <summary>
    ///     The records to append, in order; empty when the journal has everything the worker knows. When the deletion of a study is missing they only
    ///     repeat that, because a new study may have taken the name, and when a whole study is missing they only create the studies: a
    ///     trial's record needs the id that its study gets. The rest comes at the next comparison.
    /// </summary>
    public List<OrderedDict<string, object?>> Records { get; } = new();

    /// <summary>
    ///     Whether the comparison depends on the name of a deleted study that is not known, because the state came from a snapshot of an older version.
    ///     Nothing else is set then; the journal has to be read from its beginning.
    /// </summary>
    public bool Unsure { get; set; }

    /// <summary>What <see cref="Records" /> bring back, for the log.</summary>
    public Amount Missing { get; set; }

    /// <summary>The ids that the known studies have in the journal; a study that somebody has deleted there is missing.</summary>
    public Dictionary<int, int> Studies { get; } = new();

    /// <summary>The ids that the known trials have in the journal, by the id the worker knows; -1 for a trial that is not there.</summary>
    public int[] Trials { get; set; } = Array.Empty<int>();

    /// <summary>Where a trial is in the journal.</summary>
    /// <param name="id">The id by which the worker knows it.</param>
    /// <returns>Its id there; -1 when it is not there, or when the id was none.</returns>
    public int TrialNow(int id) => id >= 0 && id < Trials.Length ? Trials[id] : -1;

    /// <summary>Where a study is in the journal.</summary>
    /// <param name="id">The id by which the worker knows it.</param>
    /// <returns>Its id there; -1 when it is not there.</returns>
    public int StudyNow(int id) => Studies.GetValueOrDefault(id, -1);

    /// <summary>What a repair puts back.</summary>
    /// <param name="Studies">Whole studies, without their trials.</param>
    /// <param name="Trials">Whole trials.</param>
    /// <param name="Values">Parameters, attributes, intermediate values and results of studies and trials that are there.</param>
    /// <param name="Deletions">Deletions of studies that are back.</param>
    internal readonly record struct Amount(int Studies, int Trials, int Values, int Deletions = 0)
    {
        /// <summary>The sum of two repairs.</summary>
        /// <param name="a">One.</param>
        /// <param name="b">The other.</param>
        /// <returns>The sum.</returns>
        public static Amount operator +(Amount a, Amount b)
            => new(a.Studies + b.Studies, a.Trials + b.Trials, a.Values + b.Values, a.Deletions + b.Deletions);

        /// <summary>The amount in words.</summary>
        /// <returns>For example <c>2 trials, 1 value of another</c>; empty when there is nothing.</returns>
        public override string ToString()
        {
            var parts = new List<string>();
            if (Deletions > 0)
                parts.Add(Deletions == 1 ? "the deletion of a study" : string.Create(CultureInfo.InvariantCulture, $"the deletion of {Deletions} studies"));
            if (Studies > 0)
                parts.Add(Studies == 1 ? "1 study" : string.Create(CultureInfo.InvariantCulture, $"{Studies} studies"));
            if (Trials > 0)
                parts.Add(Trials == 1 ? "1 trial" : string.Create(CultureInfo.InvariantCulture, $"{Trials} trials"));
            if (Values > 0)
                parts.Add(Values == 1 ? "1 single value" : string.Create(CultureInfo.InvariantCulture, $"{Values} single values"));
            return string.Join(", ", parts);
        }
    }
}

/// <summary>The comparison of two histories of one journal, for <see cref="JournalStorage" />'s repair after a server has lost records.</summary>
internal sealed partial class JournalStorageReplayResult
{
    /// <summary>Compares this state, replayed from the journal as the server has it now, with the state a worker had before.</summary>
    /// <param name="known">The worker's state.</param>
    /// <param name="workerId">The id to write into the records; nobody's own, or a worker would take them for its operations.</param>
    /// <param name="own">What the worker has done itself: where the two histories differ, its values are the newer ones there.</param>
    /// <returns>What is missing, and where everything is.</returns>
    /// <remarks>
    ///     <para>
    ///         It compares states and not records, so it works however much was lost, also when the server came back empty, and doing
    ///         it twice adds nothing: that is what makes it safe when all workers of a fleet repair the journal at the same time.
    ///     </para>
    ///     <para>
    ///         A trial is recognized by its start time, to the microsecond, and by who runs it, and an enqueued one that has not started by its
    ///         attributes. Another worker's trial only gets what it lacks: its worker is alive as a rule and knows better.
    ///     </para>
    /// </remarks>
    /// <exception cref="StorageInternalError">A study of the same name but with other directions has taken a study's place.</exception>
    internal JournalRepair CompareWith(JournalStorageReplayResult known, string workerId, JournalOwnWork own)
    {
        var repair = new JournalRepair();
        DeletedStudies deletedHere = AllDeletions(), deletedThere = known.AllDeletions();
        // First of all the studies that are back although the worker knows them to be deleted. The trials of a new study with the same name would get
        // in among the old ones otherwise.
        foreach (FrozenStudy study in _studies.Values)
        {
            if (!IsBack(study, known, deletedThere))
                continue;
            var log = JournalStorage.NewLog(JournalOperation.DeleteStudy, 1, workerId);
            log["study_id"] = study.StudyId;
            repair.Records.Add(log);
        }
        if (repair.Records.Count > 0)
        {
            repair.Missing = new JournalRepair.Amount(0, 0, 0, Deletions: repair.Records.Count);
            return repair;
        }

        // Lost deletions come in one step with the studies that have taken the names since, or a worker that does not know of them could come in between.
        repair.Records.AddRange(MissingDeletions(deletedHere, deletedThere, workerId));
        int deletions = repair.Records.Count, studies = 0;
        foreach (var (id, study) in known._studies)
        {
            FrozenStudy? here = Named(study.StudyName);
            if (WasDeleted(study, known, here, deletedHere, deletedThere, own.Studies.Contains(id), out bool unsure))
            {
                // A study that has the name now is another one, unless this very repair has just put it back: the news of its deletion has come
                // in between. It is cleared away as long as nobody has used it.
                if (here is not null && own.PutBack.Contains(here.StudyId) && _studyIdToTrialIds[here.StudyId].Count == 0)
                {
                    var log = JournalStorage.NewLog(JournalOperation.DeleteStudy, 1, workerId);
                    log["study_id"] = here.StudyId;
                    repair.Records.Add(log);
                    deletions++;
                }
                continue;
            }
            if (unsure)
            {
                repair.Records.Clear();
                repair.Unsure = true;
                return repair;
            }
            if (here is null)
            {
                studies++;
                var log = JournalStorage.NewLog(JournalOperation.CreateStudy, 3, workerId);
                log["study_name"] = study.StudyName;
                log["directions"] = study.Directions.Select(d => (object?)(int)d).ToList();
                log[CreatorField] = known._creators.GetValueOrDefault(id);
                repair.Records.Add(log);
                continue;
            }
            if (!here.Directions.SequenceEqual(study.Directions))
                throw new StorageInternalError(
                    $"The server has lost the study \"{study.StudyName}\", and another worker has created one of the same name with other " +
                    "directions since. Its trials cannot be put back.");
            repair.Studies[id] = here.StudyId;
        }
        if (studies > 0)
        {
            repair.Missing = new JournalRepair.Amount(studies, 0, 0, deletions);
            return repair;
        }

        foreach (var (id, here) in repair.Studies)
        {
            CompleteStudy(repair.Records, workerId, here, known._studies[id].UserAttrs, _studies[here].UserAttrs, system: false,
                key => own.StudyAttrs.Contains((id, false, key)));
            CompleteStudy(repair.Records, workerId, here, known._studies[id].SystemAttrs, _studies[here].SystemAttrs, system: true,
                key => own.StudyAttrs.Contains((id, true, key)));
        }

        repair.Trials = FindTrials(repair, known, out List<int> missing);
        for (int id = 0; id < repair.Trials.Length; id++)
        {
            if (repair.Trials[id] >= 0 && repair.Studies.ContainsKey(known._trialIdToStudyId[id]))
                CompleteTrial(repair.Records, workerId, known._trials[id], _trials[repair.Trials[id]], known.RunnerOf(id), mine: own.Trials.Contains(id));
        }
        repair.Missing = new JournalRepair.Amount(0, missing.Count, repair.Records.Count - deletions, deletions);
        foreach (int id in InOrder(missing))
            repair.Records.Add(JournalStorage.NewTrialLog(
                repair.Studies[known._trialIdToStudyId[id]], known._trials[id], startedUtc: default, workerId, known.RunnerOf(id)));
        return repair;
    }

    /// <summary>Finds the known trials in this history.</summary>
    /// <param name="repair">The places of the studies.</param>
    /// <param name="known">The worker's state.</param>
    /// <param name="missing">The trials that are not there although their study is, in their order.</param>
    /// <returns>For every trial of the worker's state its id here, or -1.</returns>
    private int[] FindTrials(JournalRepair repair, JournalStorageReplayResult known, out List<int> missing)
    {
        var places = new int[known._trials.Count];
        var taken = new bool[_trials.Count];
        var elsewhere = new List<int>();

        // First those that are where they were, which is nearly all of them. They are taken before anything is searched, or one of two
        // equal enqueued trials could claim the other one's place.
        for (int id = 0; id < places.Length; id++)
        {
            int study = known._trialIdToStudyId[id];
            bool listed = repair.Studies.TryGetValue(study, out int here);
            // The trials of a deleted study are not listed any more, but their ids stay in use. They count when they are in place, and when the study
            // is deleted here as well: its number may belong to another study, one with copies of the same trials even.
            if (id < taken.Length && _trialIdToStudyId[id] == (listed ? here : study) && (listed || !_studies.ContainsKey(study))
                && IsSameTrial(known, id, id))
            {
                places[id] = id;
                taken[id] = true;
                continue;
            }
            places[id] = -1;
            if (listed)
                elsewhere.Add(id);
        }

        missing = new List<int>();
        if (elsewhere.Count == 0)
            return places;

        // Then the others: started ones by their start time, the rest by comparing one by one, since they are few.
        var started = new Dictionary<(int Study, DateTime Start), Queue<int>>();
        var free = new List<int>();
        bool someWait = false;
        for (int id = 0; id < taken.Length; id++)
        {
            if (taken[id])
                continue;
            free.Add(id);
            if (_trials[id].DatetimeStart is not { } start)
            {
                someWait = true;
                continue;
            }
            var key = (_trialIdToStudyId[id], start);
            if (!started.TryGetValue(key, out Queue<int>? same))
                started[key] = same = new Queue<int>();
            same.Enqueue(id);
        }
        foreach (int id in elsewhere)
        {
            int study = repair.Studies[known._trialIdToStudyId[id]];
            FrozenTrial ours = known._trials[id];
            int place = -1;
            if (ours.DatetimeStart is { } start && started.TryGetValue((study, start), out Queue<int>? same))
            {
                for (int left = same.Count; place < 0 && left > 0; left--)
                {
                    int candidate = same.Dequeue();
                    if (taken[candidate])
                        continue;
                    if (IsSameTrial(known, id, candidate))
                        place = candidate;
                    else
                        same.Enqueue(candidate);
                }
            }
            if (place < 0 && (ours.DatetimeStart is null || someWait))
            {
                int index = free.FindIndex(other => !taken[other] && _trialIdToStudyId[other] == study
                    && (ours.DatetimeStart is null || _trials[other].DatetimeStart is null) && IsSameTrial(known, id, other));
                if (index >= 0)
                    place = free[index];
            }
            places[id] = place;
            if (place >= 0)
                taken[place] = true;
            else
                missing.Add(id);
        }
        return places;
    }

    /// <summary>
    ///     The order in which to write the missing trials. A trial's id is its place in the journal: those whose place is still free get it
    ///     back when they are written in their old order, and those whose place somebody else has taken fill a gap or come at the end, so
    ///     that no id moves without need.
    /// </summary>
    /// <param name="missing">The missing trials' old ids, ascending.</param>
    /// <returns>The same ids in the order to write them.</returns>
    private IEnumerable<int> InOrder(List<int> missing)
    {
        int next = _trials.Count;
        var displaced = new Queue<int>(missing.Where(id => id < next));
        for (int i = displaced.Count; i < missing.Count; next++)
            yield return next < missing[i] && displaced.TryDequeue(out int filler) ? filler : missing[i++];
        while (displaced.TryDequeue(out int rest))
            yield return rest;
    }

    /// <summary>The id that the next study gets.</summary>
    internal int NextStudyId => _nextStudyId;

    /// <summary>The study of a trial, also of one whose study has been deleted.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <returns>The study's id.</returns>
    /// <exception cref="KeyNotFoundException">There is no such trial.</exception>
    internal int StudyIdOfTrial(int trialId) => _trialIdToStudyId[trialId];

    /// <summary>
    ///     Finds a trial that nobody has used yet by its start time, to see whether a creation whose answer was lost has reached the journal by
    ///     way of another worker.
    /// </summary>
    /// <param name="studyId">The study's id.</param>
    /// <param name="start">The start time, as this process reads it from a record.</param>
    /// <param name="worker">The worker that has started it.</param>
    /// <returns>
    ///     The trial's id, or null when there is none. A trial that has a parameter or an attribute belongs to another worker, which has started it in the
    ///     same microsecond.
    /// </returns>
    internal int? FindUntouched(int studyId, DateTime start, string worker)
    {
        if (!_studyIdToTrialIds.TryGetValue(studyId, out List<int>? ids))
            return null;
        for (int i = ids.Count - 1; i >= 0; i--) // a repair puts it near the end
        {
            FrozenTrial trial = _trials[ids[i]];
            if (trial.DatetimeStart == start && trial.State == TrialState.Running && trial.ParamsDict.Count == 0 && trial.UserAttrsDict.Count == 0
                && trial.SystemAttrsDict.Count == 0 && trial.IntermediateValuesForRead.Count == 0 && CanBeRunBy(ids[i], worker))
                return ids[i];
        }
        return null;
    }

    /// <summary>Whether a trial that the worker knows and one in this history are the same trial.</summary>
    /// <param name="known">The worker's state.</param>
    /// <param name="id">The trial's id there.</param>
    /// <param name="here">The id in this history.</param>
    /// <returns><c>true</c> when nothing tells them apart.</returns>
    private bool IsSameTrial(JournalStorageReplayResult known, int id, int here)
    {
        FrozenTrial a = known._trials[id], b = _trials[here];
        // Two workers can start a trial in the same microsecond. One worker cannot, but for Python's on Windows, whose clock goes in steps of 15.6 ms before
        // Python 3.13; the parameters tell its trials apart, and also those that came with the snapshot of an older version, which does not name the workers.
        if (a.DatetimeStart is { } start && b.DatetimeStart is { } otherStart)
            return start == otherStart && CanBeRunBy(here, known.RunnerOf(id)) && HaveSameParams(a, b);
        // At least one of them was enqueued and has not started in its history. What a trial is enqueued with stays with it.
        (FrozenTrial waiting, FrozenTrial other) = a.DatetimeStart is null ? (a, b) : (b, a);
        if (waiting.SystemAttrsDict.Count == 0 && waiting.UserAttrsDict.Count == 0 && waiting.ParamsDict.Count == 0)
            return other.DatetimeStart is null; // nothing to recognize it by, so at least no running trial is taken for it
        return IsPartOf(waiting.SystemAttrsDict, other.SystemAttrsDict)
            && IsPartOf(waiting.UserAttrsDict, other.UserAttrsDict)
            && waiting.ParamsDict.All(param => other.ParamsDict.TryGetValue(param.Key, out object? value)
                && waiting.DistributionsDict[param.Key].ToInternalRepr(param.Value).Equals(other.DistributionsDict[param.Key].ToInternalRepr(value)));
    }

    /// <summary>Whether two trials agree in the parameters that both have; one of them may be known in an earlier state.</summary>
    /// <param name="a">One trial.</param>
    /// <param name="b">The other.</param>
    /// <returns><c>false</c> when a parameter has different values.</returns>
    private static bool HaveSameParams(FrozenTrial a, FrozenTrial b)
        => a.ParamsDict.All(param => !b.ParamsDict.TryGetValue(param.Key, out object? value)
            || a.DistributionsDict[param.Key].ToInternalRepr(param.Value).Equals(b.DistributionsDict[param.Key].ToInternalRepr(value)));

    /// <summary>Whether all attributes of one trial are also another one's, with the same values.</summary>
    /// <param name="part">The attributes to look for.</param>
    /// <param name="whole">Where to look for them.</param>
    /// <returns><c>true</c> when none is missing or differs.</returns>
    private static bool IsPartOf(OrderedDict<string, object?> part, OrderedDict<string, object?> whole)
        => part.All(attr => whole.TryGetValue(attr.Key, out object? value) && IsSameValue(attr.Value, value));

    /// <summary>Whether two attribute values would be stored as the same text.</summary>
    /// <param name="a">One value.</param>
    /// <param name="b">The other.</param>
    /// <returns><c>true</c> when they would.</returns>
    private static bool IsSameValue(object? a, object? b) => ReferenceEquals(a, b) || PyJson.Dumps(a) == PyJson.Dumps(b);

    /// <summary>Notes the study attributes that the journal lacks, and those that the worker itself has changed since.</summary>
    /// <param name="records">Where to note them.</param>
    /// <param name="workerId">The id to write into the records.</param>
    /// <param name="study">The study's id in this history.</param>
    /// <param name="ours">The attributes as the worker knows them.</param>
    /// <param name="theirs">The attributes in the journal.</param>
    /// <param name="system">Whether they are system attributes.</param>
    /// <param name="mine">Whether the worker has written an attribute itself.</param>
    private static void CompleteStudy(
        List<OrderedDict<string, object?>> records, string workerId, int study,
        OrderedDict<string, object?> ours, OrderedDict<string, object?> theirs, bool system, Func<string, bool> mine)
    {
        foreach (var (key, value) in ours)
        {
            if (theirs.TryGetValue(key, out object? there) && (!mine(key) || IsSameValue(value, there)))
                continue;
            var log = JournalStorage.NewLog(system ? JournalOperation.SetStudySystemAttr : JournalOperation.SetStudyUserAttr, 2, workerId);
            log["study_id"] = study;
            log[system ? "system_attr" : "user_attr"] = new OrderedDict<string, object?> { [key] = value };
            records.Add(log);
        }
    }

    /// <summary>Notes what a trial lacks that is in the journal, but in an earlier state than the worker knows.</summary>
    /// <param name="records">Where to note it.</param>
    /// <param name="workerId">The id to write into the records.</param>
    /// <param name="ours">The trial as the worker knows it.</param>
    /// <param name="theirs">The trial in the journal.</param>
    /// <param name="runner">Who runs it; null when it is not known.</param>
    /// <param name="mine">Whether the worker has written to the trial, so that its attribute values are the newer ones.</param>
    private static void CompleteTrial(
        List<OrderedDict<string, object?>> records, string workerId, FrozenTrial ours, FrozenTrial theirs, string? runner, bool mine)
    {
        // Nothing can be added to a finished trial, and nothing is missing from it: its worker finished it with everything it knew.
        if (theirs.State.IsFinished())
            return;

        foreach (var (name, value) in ours.ParamsDict)
        {
            if (theirs.ParamsDict.ContainsKey(name))
                continue;
            BaseDistribution distribution = ours.DistributionsDict[name];
            var log = Add(JournalOperation.SetTrialParam, 4);
            log["param_name"] = name;
            log["param_value_internal"] = JournalStorage.InternalReprForJournal(distribution, value);
            log["distribution"] = Distribution.ToJson(distribution);
        }
        foreach (var (step, value) in ours.IntermediateValues)
        {
            if (theirs.IntermediateValues.ContainsKey(step))
                continue;
            var log = Add(JournalOperation.SetTrialIntermediateValue, 3);
            log["step"] = step;
            log["intermediate_value"] = value;
        }
        AddAttrs(ours.UserAttrsDict, theirs.UserAttrsDict, JournalOperation.SetTrialUserAttr, "user_attr");
        AddAttrs(ours.SystemAttrsDict, theirs.SystemAttrsDict, JournalOperation.SetTrialSystemAttr, "system_attr");

        // The state comes last, because nothing can be added after the end.
        if (ours.DatetimeStart is { } start && theirs.State == TrialState.Waiting)
        {
            OrderedDict<string, object?> claim = Add(JournalOperation.SetTrialStateValues, 5);
            JournalStorage.FillStateLog(claim, TrialState.Running, null, start.ToUniversalTime());
            claim[RunnerField] = runner; // right behind the time, as in the record of a whole trial
        }
        if (ours.State.IsFinished())
            JournalStorage.FillStateLog(Add(JournalOperation.SetTrialStateValues, 4), ours.State, ours.Values,
                (ours.DatetimeComplete ?? DateTime.Now).ToUniversalTime());

        OrderedDict<string, object?> Add(JournalOperation operation, int fields)
        {
            var log = JournalStorage.NewLog(operation, fields, workerId);
            log["trial_id"] = theirs.TrialId;
            records.Add(log);
            return log;
        }

        void AddAttrs(OrderedDict<string, object?> known, OrderedDict<string, object?> there, JournalOperation operation, string field)
        {
            foreach (var (key, value) in known)
                if (!there.TryGetValue(key, out object? other) || (mine && !IsSameValue(value, other)))
                    Add(operation, 2)[field] = new OrderedDict<string, object?> { [key] = value };
        }
    }
}
