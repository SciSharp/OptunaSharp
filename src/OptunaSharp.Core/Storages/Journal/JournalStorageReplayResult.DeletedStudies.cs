using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>What is known of studies that were deleted, for the comparison of two histories after a server has lost records.</summary>
/// <remarks>
///     <para>
///         A study has no identity of its own in a journal. Its name does not tell, because scripts that always begin anew delete a study and create
///         another one with that name. Its id does not either, because a study that is put back can get another. So two studies are the same when they
///         have the name and the start time of a trial in common. The name is needed as well, because a study is renamed by copying it, and the copies
///         have the times of the originals.
///     </para>
///     <para>
///         That something was deleted can get lost like everything else, and then the trials of the old study would turn up in the new one: put there by
///         a worker that has been busy with its objective since before the deletion. So a repair puts lost deletions back, too, as a record
///         that says which study is gone. Python's workers and older ones skip it, because it is an attribute of a study that does not exist.
///     </para>
/// </remarks>
internal sealed partial class JournalStorageReplayResult
{
    // The attribute of study -1 that tells of a deleted study, and the beginning of the text in a snapshot.
    private const string DeletedStudyKey = "optunasharp:deleted_study";

    // How many trials of a deleted study are named where it is only told of. Whoever has not heard of the deletion has read the study from its beginning,
    // so one of the first trials is among those he knows.
    private const int TrialsToName = 100;

    // The studies whose deletion was replayed here, by id. Their trials are still among the others, because they count for the ids.
    private readonly Dictionary<int, string> _deletedStudies = new();

    // Those of other histories: a repair has told of them, or the storage has gone over from a history in which they were deleted.
    private readonly DeletedStudies _toldDeletions = new();

    /// <summary>
    ///     Whether the names of some deleted studies are not known, as after a snapshot of a version that did not store them. Where a name matters the
    ///     journal is read from its beginning then (<see cref="JournalRepair.Unsure" />).
    /// </summary>
    private bool MissesNames => _studies.Count + _deletedStudies.Count < _nextStudyId;

    /// <summary>Everything that is known here of deleted studies.</summary>
    /// <returns>The studies, each recognizable by its trials.</returns>
    private DeletedStudies AllDeletions()
    {
        var all = new DeletedStudies();
        all.Add(_toldDeletions);
        if (_deletedStudies.Count == 0)
            return all;
        var starts = new Dictionary<int, HashSet<DateTime>>();
        foreach (var (id, trial) in _trials)
        {
            int study = _trialIdToStudyId[id];
            if (trial.DatetimeStart is not { } start || !_deletedStudies.ContainsKey(study))
                continue;
            if (!starts.TryGetValue(study, out HashSet<DateTime>? its))
                starts[study] = its = new HashSet<DateTime>();
            its.Add(start);
        }
        foreach (var (study, its) in starts)
            all.Add(_deletedStudies[study], its);
        return all;
    }

    /// <summary>Takes over what another state knows of deleted studies, when a storage goes over from it to this one.</summary>
    /// <param name="known">The other state.</param>
    internal void RememberDeletionsOf(JournalStorageReplayResult known)
    {
        DeletedStudies here = AllDeletions();
        foreach (var (name, starts) in known.AllDeletions())
            if (!here.Contains(name, starts))
                _toldDeletions.Add(name, starts.Order().Take(TrialsToName));
    }

    // ------------------------------------------------------------------ in the journal and in snapshots

    /// <summary>What a record or a snapshot tells of a deleted study.</summary>
    /// <param name="name">The study's name.</param>
    /// <param name="starts">When its trials started.</param>
    /// <returns>The name and the first trials.</returns>
    private static OrderedDict<string, object?> Tell(string name, HashSet<DateTime> starts) => new()
    {
        ["name"] = name,
        ["trials"] = starts.Order().Take(TrialsToName).Select(start => (object?)JournalDatetime.ToIsoUtc(start.ToUniversalTime())).ToList(),
    };

    /// <summary>Notes what a record or a snapshot tells of a deleted study.</summary>
    /// <param name="study">The name and the trials.</param>
    private void Hear(OrderedDict<string, object?> study)
        => _toldDeletions.Add((string)study["name"]!, ((IEnumerable<object?>)study["trials"]!).Select(start => JournalDatetime.FromIsoToLocalNaive((string)start!)));

    /// <summary>Reads a record that tells of a deleted study.</summary>
    /// <param name="log">The record of a study attribute.</param>
    /// <returns><c>true</c> when it was one.</returns>
    private bool TryReadDeletion(OrderedDict<string, object?> log)
    {
        if (log["user_attr"] is not OrderedDict<string, object?> attr || !attr.TryGetValue(DeletedStudyKey, out object? told)
            || told is not OrderedDict<string, object?> study)
            return false;
        Hear(study);
        return true;
    }

    /// <summary>The deletions that the worker knows of and this history has lost, so that a worker that does not could undo them.</summary>
    /// <param name="deletedHere">What is known here.</param>
    /// <param name="deletedThere">What the worker knows.</param>
    /// <param name="workerId">The id to write into the records.</param>
    /// <returns>A record for each.</returns>
    private static List<OrderedDict<string, object?>> MissingDeletions(DeletedStudies deletedHere, DeletedStudies deletedThere, string workerId)
    {
        var records = new List<OrderedDict<string, object?>>();
        foreach (var (name, starts) in deletedThere)
        {
            if (deletedHere.Contains(name, starts))
                continue;
            var log = JournalStorage.NewLog(JournalOperation.SetStudyUserAttr, 2, workerId);
            log["study_id"] = -1;
            log["user_attr"] = new OrderedDict<string, object?> { [DeletedStudyKey] = Tell(name, starts) };
            records.Add(log);
        }
        return records;
    }

    /// <summary>
    ///     What a snapshot tells for the repair of a journal that has lost records: the names of the deleted studies, and who has run the last trials. It
    ///     goes into the table of distributions as an entry that no trial refers to: a version that does not know it never looks at it, so it can still
    ///     read the snapshot.
    /// </summary>
    /// <returns>The text; null when there is nothing to tell.</returns>
    private string? NotesForSnapshot()
    {
        OrderedDict<string, object?>? runners = RunnersForSnapshot(), creators = CreatorsForSnapshot();
        if (_deletedStudies.Count == 0 && _toldDeletions.IsEmpty && runners is null && creators is null)
            return null;
        var names = new OrderedDict<string, object?>();
        foreach (var (id, name) in _deletedStudies)
            names[id.ToString(CultureInfo.InvariantCulture)] = name;
        return PyJson.Dumps(new OrderedDict<string, object?>
        {
            [DeletedStudyKey] = names,
            ["told"] = _toldDeletions.Select(study => (object?)Tell(study.Name, study.Starts)).ToList(),
            ["runners"] = runners,
            ["creators"] = creators,
        });
    }

    /// <summary>Reads what a snapshot tells for a repair from its table of distributions, when it is there.</summary>
    /// <param name="table">The table's texts.</param>
    /// <exception cref="Exception">The text is not what <see cref="NotesForSnapshot" /> writes; the snapshot counts as corrupt then.</exception>
    private void ReadNotes(string[] table)
    {
        if (table.Length == 0 || !table[^1].StartsWith("{\"" + DeletedStudyKey, StringComparison.Ordinal))
            return;
        var told = (OrderedDict<string, object?>)PyJson.Loads(table[^1])!;
        foreach (var (id, name) in (OrderedDict<string, object?>)told[DeletedStudyKey]!)
            _deletedStudies[int.Parse(id, NumberStyles.None, CultureInfo.InvariantCulture)] = (string)name!;
        foreach (object? study in (IEnumerable<object?>)told["told"]!)
            Hear((OrderedDict<string, object?>)study!);
        if (told["runners"] is OrderedDict<string, object?> runners)
            ReadRunners(runners);
        if (told["creators"] is OrderedDict<string, object?> creators)
            ReadCreators(creators);
    }

    // ------------------------------------------------------------------ comparing

    /// <summary>
    ///     Whether a study in the server's journal is one that the worker knows to be deleted: the server has lost the deletion, or a worker that had
    ///     not read of it has put the study back.
    /// </summary>
    /// <param name="study">The study in this history.</param>
    /// <param name="known">The worker's state.</param>
    /// <param name="deletedThere">What the worker knows of deleted studies.</param>
    /// <returns>
    ///     <c>true</c> when it has to be deleted again. Without proof it stays; one without any started trial gives none. It is only in the way of the
    ///     storage that has deleted it and wants to use the name again, which then clears it away itself (<see cref="FindUnused" />).
    /// </returns>
    private bool IsBack(FrozenStudy study, JournalStorageReplayResult known, DeletedStudies deletedThere)
    {
        if (deletedThere.IsEmpty && !known.MissesNames)
            return false; // the worker knows of no deletion at all, which spares nearly everybody the rest
        HashSet<DateTime> started = StartsOf(study.StudyId);
        FrozenStudy? newer = known.Named(study.StudyName);
        if (started.Count == 0 || (newer is not null && started.Overlaps(known.StartsOf(newer.StudyId))))
            return false;
        // Without its name a deleted study could be the original of a copy. When a newer study has the name, its trials are proof enough.
        return deletedThere.Contains(study.StudyName, started) || (newer is not null && known.StartsOfUnnamed().Overlaps(started));
    }

    /// <summary>
    ///     Whether a study that the worker knows was deleted by somebody else in the server's journal, so that it must not be put back, nor its trials
    ///     into a newer study of the same name.
    /// </summary>
    /// <param name="study">The study in the worker's state.</param>
    /// <param name="known">The worker's state.</param>
    /// <param name="here">The study that has the name in this history, or null.</param>
    /// <param name="deletedHere">What is known here of deleted studies.</param>
    /// <param name="deletedThere">What the worker knows.</param>
    /// <param name="own">Whether the worker's storage has created it.</param>
    /// <param name="unsure">Whether it depends on a name that is missing here (<see cref="MissesNames" />).</param>
    /// <returns><c>true</c> when it was deleted. In doubt it is put back, because nothing that somebody has computed may get lost.</returns>
    private bool WasDeleted(
        FrozenStudy study, JournalStorageReplayResult known, FrozenStudy? here, DeletedStudies deletedHere, DeletedStudies deletedThere, bool own,
        out bool unsure)
    {
        unsure = false;
        HashSet<DateTime> started = known.StartsOf(study.StudyId);
        if (started.Count == 0)
        {
            // The worker has read no trial of it. When a newer study has the name, there is nothing that could get mixed up in it. And whoever has
            // created a study knows how it stands with that name.
            if (here is not null || own)
                return false;
            // Otherwise the deletions of that name tell: when there is one here that the worker has not heard of, or one more than it has heard of,
            // the worker has not read for a while.
            unsure = MissesNames;
            return deletedHere.Any(deleted => deleted.Name == study.StudyName && !deletedThere.Contains(deleted.Name, deleted.Starts))
                || CountDeletions(study.StudyName, deletedHere) > known.CountDeletions(study.StudyName, deletedThere);
        }
        if (here is not null && started.Overlaps(StartsOf(here.StudyId)))
            return false;
        if (deletedHere.Contains(study.StudyName, started))
            return true;
        unsure = MissesNames && StartsOfUnnamed().Overlaps(started);
        return false;
    }

    /// <summary>How many studies of a name were deleted, those included that never had a trial and cannot be recognized.</summary>
    /// <param name="name">The name.</param>
    /// <param name="deletions">What is known here of deleted studies (<see cref="AllDeletions" />).</param>
    /// <returns>The number.</returns>
    private int CountDeletions(string name, DeletedStudies deletions)
        => deletions.Count(deleted => deleted.Name == name) + _deletedStudies.Count(deleted => deleted.Value == name && StartsOf(deleted.Key).Count == 0);

    /// <summary>The study of a name.</summary>
    /// <param name="name">The name.</param>
    /// <returns>The study, or null when none of that name is listed.</returns>
    private FrozenStudy? Named(string name) => _studies.Values.FirstOrDefault(study => study.StudyName == name);

    /// <summary>The times at which a study's trials started, by which they are recognized.</summary>
    /// <param name="studyId">The study's id; it may be deleted.</param>
    /// <returns>The times; none of trials that are still waiting.</returns>
    private HashSet<DateTime> StartsOf(int studyId)
    {
        // A state restored from a snapshot has the trials of a deleted study, because they count for the ids, but no list of them.
        IEnumerable<FrozenTrial> trials = _studyIdToTrialIds.TryGetValue(studyId, out List<int>? ids)
            ? ids.Select(id => _trials[id])
            : _trials.Where(trial => _trialIdToStudyId[trial.Key] == studyId).Select(trial => trial.Value);
        return trials.Select(trial => trial.DatetimeStart).OfType<DateTime>().ToHashSet();
    }

    /// <summary>The times at which the trials of those deleted studies started whose names are missing.</summary>
    /// <returns>The times.</returns>
    private HashSet<DateTime> StartsOfUnnamed()
    {
        var starts = new HashSet<DateTime>();
        if (!MissesNames)
            return starts;
        foreach (var (id, trial) in _trials)
        {
            int study = _trialIdToStudyId[id];
            if (trial.DatetimeStart is { } start && !_studies.ContainsKey(study) && !_deletedStudies.ContainsKey(study))
                starts.Add(start);
        }
        return starts;
    }

    /// <summary>Deleted studies, each with its name and the times at which its trials started.</summary>
    private sealed class DeletedStudies : IEnumerable<(string Name, HashSet<DateTime> Starts)>
    {
        private readonly Dictionary<string, List<HashSet<DateTime>>> _byName = new();

        /// <summary>Whether there are none.</summary>
        public bool IsEmpty => _byName.Count == 0;

        /// <summary>Adds a study, or trials to one that is there already.</summary>
        /// <param name="name">Its name.</param>
        /// <param name="starts">When its trials started. Without any there is nothing to recognize it by, and it is not added.</param>
        public void Add(string name, IEnumerable<DateTime> starts)
        {
            var its = new HashSet<DateTime>(starts);
            if (its.Count == 0)
                return;
            if (!_byName.TryGetValue(name, out List<HashSet<DateTime>>? studies))
                _byName[name] = studies = new List<HashSet<DateTime>>();
            if (studies.Find(its.Overlaps) is { } same)
                same.UnionWith(its);
            else
                studies.Add(its);
        }

        /// <summary>Adds all studies of another collection.</summary>
        /// <param name="others">The other collection.</param>
        public void Add(DeletedStudies others)
        {
            foreach (var (name, starts) in others)
                Add(name, starts);
        }

        /// <summary>Whether a study is among them.</summary>
        /// <param name="name">Its name.</param>
        /// <param name="starts">When its trials started, or some of them.</param>
        /// <returns><c>true</c> when one of that name has a trial in common with it.</returns>
        public bool Contains(string name, HashSet<DateTime> starts)
            => _byName.TryGetValue(name, out List<HashSet<DateTime>>? studies) && studies.Exists(starts.Overlaps);

        /// <inheritdoc />
        public IEnumerator<(string Name, HashSet<DateTime> Starts)> GetEnumerator()
            => _byName.SelectMany(entry => entry.Value.Select(starts => (entry.Key, starts))).GetEnumerator();

        /// <inheritdoc />
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
