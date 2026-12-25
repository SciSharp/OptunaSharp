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
    ///     The records to append, in order; empty when the journal has everything the worker knows. When a whole study is missing
    ///     they only create the studies: a trial's record needs the id that its study gets, so the trials come at the next comparison.
    /// </summary>
    public List<OrderedDict<string, object?>> Records { get; } = new();

    /// <summary>What <see cref="Records" /> bring back, for the log.</summary>
    public Amount Missing { get; set; }

    /// <summary>The ids that the known studies have in the journal; a study that somebody has deleted there is missing.</summary>
    public Dictionary<int, int> Studies { get; } = new();

    /// <summary>The ids that the known trials have in the journal, by the id the worker knows; -1 for a trial that is not there.</summary>
    public int[] Trials { get; set; } = Array.Empty<int>();

    /// <summary>What a repair puts back.</summary>
    /// <param name="Studies">Whole studies, without their trials.</param>
    /// <param name="Trials">Whole trials.</param>
    /// <param name="Values">Parameters, attributes, intermediate values and results of studies and trials that are there.</param>
    internal readonly record struct Amount(int Studies, int Trials, int Values)
    {
        /// <summary>The sum of two repairs.</summary>
        /// <param name="a">One.</param>
        /// <param name="b">The other.</param>
        /// <returns>The sum.</returns>
        public static Amount operator +(Amount a, Amount b) => new(a.Studies + b.Studies, a.Trials + b.Trials, a.Values + b.Values);

        /// <summary>The amount in words.</summary>
        /// <returns>For example <c>2 trials, 1 value of another</c>; empty when there is nothing.</returns>
        public override string ToString()
        {
            var parts = new List<string>();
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
    /// <param name="written">The trials that the worker has written to: where the two histories differ, its values are the newer ones.</param>
    /// <param name="writtenAttrs">The same for study attributes: the study's known id, whether it is a system attribute, and the name.</param>
    /// <returns>What is missing, and where everything is.</returns>
    /// <remarks>
    ///     <para>
    ///         It compares states and not records, so it works however much was lost, also when the server came back empty, and doing
    ///         it twice adds nothing: that is what makes it safe when all workers of a fleet repair the journal at the same time.
    ///     </para>
    ///     <para>
    ///         A trial is recognized by its start time, to the microsecond, and an enqueued one that has not started by its
    ///         attributes. Another worker's trial only gets what it lacks: its worker is alive as a rule and knows better.
    ///     </para>
    /// </remarks>
    /// <exception cref="StorageInternalError">A study of the same name but with other directions has taken a study's place.</exception>
    internal JournalRepair CompareWith(
        JournalStorageReplayResult known, string workerId, IReadOnlySet<int> written,
        IReadOnlySet<(int Study, bool System, string Key)> writtenAttrs)
    {
        var repair = new JournalRepair();
        foreach (var (id, study) in known._studies)
        {
            FrozenStudy? here = _studies.Values.FirstOrDefault(s => s.StudyName == study.StudyName);
            if (here is null)
            {
                if (HasBeenDeleted(id, known))
                    continue;
                var log = JournalStorage.NewLog(JournalOperation.CreateStudy, 2, workerId);
                log["study_name"] = study.StudyName;
                log["directions"] = study.Directions.Select(d => (object?)(int)d).ToList();
                repair.Records.Add(log);
                continue;
            }
            if (!here.Directions.SequenceEqual(study.Directions))
                throw new StorageInternalError(
                    $"The server has lost the study \"{study.StudyName}\", and another worker has created one of the same name with other " +
                    "directions since. Its trials cannot be put back.");
            repair.Studies[id] = here.StudyId;
        }
        if (repair.Records.Count > 0)
        {
            repair.Missing = new JournalRepair.Amount(repair.Records.Count, 0, 0);
            return repair;
        }

        foreach (var (id, here) in repair.Studies)
        {
            CompleteStudy(repair.Records, workerId, here, known._studies[id].UserAttrs, _studies[here].UserAttrs, system: false,
                key => writtenAttrs.Contains((id, false, key)));
            CompleteStudy(repair.Records, workerId, here, known._studies[id].SystemAttrs, _studies[here].SystemAttrs, system: true,
                key => writtenAttrs.Contains((id, true, key)));
        }

        repair.Trials = FindTrials(repair, known, out List<int> missing);
        for (int id = 0; id < repair.Trials.Length; id++)
        {
            if (repair.Trials[id] >= 0 && repair.Studies.ContainsKey(known._trialIdToStudyId[id]))
                CompleteTrial(repair.Records, workerId, known._trials[id], _trials[repair.Trials[id]], mine: written.Contains(id));
        }
        repair.Missing = new JournalRepair.Amount(0, missing.Count, repair.Records.Count);
        foreach (int id in InOrder(missing))
            repair.Records.Add(JournalStorage.NewTrialLog(
                repair.Studies[known._trialIdToStudyId[id]], known._trials[id], startedUtc: default, workerId));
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
            // The trials of a deleted study are not listed any more, but their ids stay in use. They count when they are in place.
            if (id < taken.Length && _trialIdToStudyId[id] == (listed ? here : study) && IsSameTrial(known._trials[id], _trials[id]))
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
                // Two workers can start a trial in the same microsecond. Their parameters tell the two apart, as soon as there are some.
                for (int left = same.Count; place < 0 && left > 0; left--)
                {
                    int candidate = same.Dequeue();
                    if (taken[candidate])
                        continue;
                    if (HaveSameParams(ours, _trials[candidate]))
                        place = candidate;
                    else
                        same.Enqueue(candidate);
                }
            }
            if (place < 0 && (ours.DatetimeStart is null || someWait))
            {
                int index = free.FindIndex(other => !taken[other] && _trialIdToStudyId[other] == study
                    && (ours.DatetimeStart is null || _trials[other].DatetimeStart is null) && IsSameTrial(ours, _trials[other]));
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

    /// <summary>The study of a trial, also of one whose study has been deleted.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <returns>The study's id.</returns>
    /// <exception cref="KeyNotFoundException">There is no such trial.</exception>
    internal int StudyIdOfTrial(int trialId) => _trialIdToStudyId[trialId];

    /// <summary>Whether a study that is not listed here was deleted after the server came back, and not lost.</summary>
    /// <param name="id">The study's id in the worker's state.</param>
    /// <param name="known">The worker's state.</param>
    /// <returns><c>true</c> when this history has given the id to that study and no longer lists it.</returns>
    private bool HasBeenDeleted(int id, JournalStorageReplayResult known)
    {
        if (id >= _nextStudyId || _studies.ContainsKey(id))
            return false;
        // A deleted study's name is gone, but not its trials. By them it can be told from another study that had the id for a while.
        FrozenTrial? here = FirstTrialOf(id), there = known.FirstTrialOf(id);
        return there is null || (here is not null && IsSameTrial(there, here));
    }

    /// <summary>The first trial of a study, whether the study is still listed or not.</summary>
    /// <param name="studyId">The study's id.</param>
    /// <returns>The trial, or null when the study has none.</returns>
    private FrozenTrial? FirstTrialOf(int studyId)
    {
        if (_studyIdToTrialIds.TryGetValue(studyId, out List<int>? ids))
            return ids.Count == 0 ? null : _trials[ids[0]];
        // A state restored from a snapshot has the trials of a deleted study, because they count for the ids, but no list of them.
        for (int id = 0; id < _trials.Count; id++)
            if (_trialIdToStudyId[id] == studyId)
                return _trials[id];
        return null;
    }

    /// <summary>
    ///     Finds a trial of a study by its start time, to see whether a creation whose answer was lost has reached the journal by way of
    ///     another worker.
    /// </summary>
    /// <param name="studyId">The study's id.</param>
    /// <param name="start">The start time, as this process reads it from a record.</param>
    /// <returns>The trial's id, or null when there is none.</returns>
    internal int? FindStarted(int studyId, DateTime start)
    {
        if (!_studyIdToTrialIds.TryGetValue(studyId, out List<int>? ids))
            return null;
        for (int i = ids.Count - 1; i >= 0; i--) // a repair puts it near the end
            if (_trials[ids[i]].DatetimeStart == start)
                return ids[i];
        return null;
    }

    /// <summary>Whether two records of a trial, one from each history, are the same trial.</summary>
    /// <param name="a">One record.</param>
    /// <param name="b">The other.</param>
    /// <returns><c>true</c> when nothing tells them apart.</returns>
    private static bool IsSameTrial(FrozenTrial a, FrozenTrial b)
    {
        if (a.DatetimeStart is { } start && b.DatetimeStart is { } otherStart)
            return start == otherStart;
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
    /// <param name="mine">Whether the worker has written to the trial, so that its attribute values are the newer ones.</param>
    private static void CompleteTrial(
        List<OrderedDict<string, object?>> records, string workerId, FrozenTrial ours, FrozenTrial theirs, bool mine)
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
            JournalStorage.FillStateLog(Add(JournalOperation.SetTrialStateValues, 4), TrialState.Running, null, start.ToUniversalTime());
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
