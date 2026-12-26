using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OptunaSharp.Collections;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     Who runs which trial, and who has created which study. It tells two trials apart that have started at the same moment, which matters after a server has
///     lost records: a worker that takes another one's trial for its own stores its values there. And a storage recognizes a study that it has deleted
///     and that is back.
/// </summary>
internal sealed partial class JournalStorageReplayResult
{
    /// <summary>
    ///     The field in which a repair's record names the worker that runs the trial or has run it, because the record itself has another writer. Python and
    ///     older versions skip it.
    /// </summary>
    internal const string RunnerField = "runner";

    /// <summary>The same for the worker that has created a study.</summary>
    internal const string CreatorField = "creator";

    // Of how many trials a snapshot tells who runs them, counted from the last. What a server loses are its last seconds, so only trials that have started
    // then can be mixed up.
    private const int RunnersToTell = 1000;

    // By the trial's id, the worker id in the record that has created or claimed the trial. Null or missing where that record was not read and the snapshot
    // has not told. Kept for finished trials too, or a worker's finished trial could be taken for one that another worker is still running.
    private readonly List<string?> _runners = new();

    // By the study's id, the worker id in the record that has created it. Missing where that record was not read and the snapshot has not told.
    private readonly Dictionary<int, string> _creators = new();

    // One text for each worker. Every record brings its own copy, and a study can have a hundred thousand trials.
    private readonly Dictionary<string, string> _workers = new();

    /// <summary>Notes who runs a trial from now on.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <param name="log">The record that has created or claimed it.</param>
    private void NoteRunner(int trialId, OrderedDict<string, object?> log)
        => SetRunner(trialId, (log.TryGetValue(RunnerField, out object? named) ? named : log["worker_id"]) as string);

    /// <summary>Notes who runs a trial.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <param name="worker">The worker's id; null when the one who has put the trial back did not know.</param>
    private void SetRunner(int trialId, string? worker)
    {
        while (_runners.Count <= trialId)
            _runners.Add(null);
        _runners[trialId] = worker is null ? null : Shared(worker);
    }

    /// <summary>The one copy of a worker's id that is kept.</summary>
    /// <param name="worker">The id as a record has it.</param>
    /// <returns>An equal text.</returns>
    private string Shared(string worker)
    {
        if (_workers.TryGetValue(worker, out string? kept))
            return kept;
        _workers.Add(worker, worker);
        return worker;
    }

    /// <summary>Notes who has created a study.</summary>
    /// <param name="studyId">The study's id.</param>
    /// <param name="log">The record that has created it. A repair's names the first creator, or null when the worker that put the study back did not know.</param>
    private void NoteCreator(int studyId, OrderedDict<string, object?> log)
    {
        if ((log.TryGetValue(CreatorField, out object? named) ? named : log["worker_id"]) is string worker)
            _creators[studyId] = Shared(worker);
    }

    /// <summary>Whether a worker can be the one that has created a study.</summary>
    /// <param name="studyId">The study's id.</param>
    /// <param name="worker">The worker's id.</param>
    /// <returns><c>false</c> only when it is known to be another one.</returns>
    internal bool CanBeCreatedBy(int studyId, string worker) => !_creators.TryGetValue(studyId, out string? creator) || creator == worker;

    /// <summary>The name of a study.</summary>
    /// <param name="studyId">The study's id.</param>
    /// <returns>The name; null when there is no such study, or not any more.</returns>
    internal string? NameOf(int studyId) => _studies.TryGetValue(studyId, out FrozenStudy? study) ? study.StudyName : null;

    /// <summary>Finds a study that a storage has created and that nobody has used: it has no trials, not even waiting ones.</summary>
    /// <param name="name">The study's name.</param>
    /// <param name="workerIdPrefix">With what the storage's worker ids begin.</param>
    /// <returns>The study's id; null when there is none of the name, when it has a trial, or when its creator is another one or not known.</returns>
    internal int? FindUnused(string name, string workerIdPrefix)
        => Named(name) is { } study && _studyIdToTrialIds[study.StudyId].Count == 0
            && _creators.TryGetValue(study.StudyId, out string? creator) && creator.StartsWith(workerIdPrefix, StringComparison.Ordinal)
                ? study.StudyId
                : null;

    /// <summary>Who runs a trial, or has run it.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <returns>The worker's id as its records have it; null when it is not known.</returns>
    internal string? RunnerOf(int trialId) => trialId < _runners.Count ? _runners[trialId] : null;

    /// <summary>Whether a worker can be the one that runs a trial.</summary>
    /// <param name="trialId">The trial's id.</param>
    /// <param name="worker">The worker's id; null when it is not known.</param>
    /// <returns><c>false</c> only when it is known to be another one.</returns>
    internal bool CanBeRunBy(int trialId, string? worker) => worker is null || RunnerOf(trialId) is not { } runner || runner == worker;

    /// <summary>Who runs the last trials, for a snapshot.</summary>
    /// <returns>The first trial's id, the workers, and for each trial from there its worker's place among them, -1 for none; null when none is known.</returns>
    private OrderedDict<string, object?>? RunnersForSnapshot()
    {
        int first = Math.Max(0, _runners.Count - RunnersToTell);
        var workers = new List<object?>();
        var trials = new List<object?>();
        var places = new Dictionary<string, int>();
        for (int id = first; id < _runners.Count; id++)
        {
            int place = -1;
            if (_runners[id] is { } worker && !places.TryGetValue(worker, out place))
            {
                places.Add(worker, place = workers.Count);
                workers.Add(worker);
            }
            trials.Add(place);
        }
        return workers.Count == 0 ? null : new OrderedDict<string, object?> { ["first"] = first, ["workers"] = workers, ["trials"] = trials };
    }

    /// <summary>Reads what <see cref="RunnersForSnapshot" /> has written.</summary>
    /// <param name="told">The first trial's id, the workers, and each trial's worker.</param>
    private void ReadRunners(OrderedDict<string, object?> told)
    {
        List<string> workers = ((IEnumerable<object?>)told["workers"]!).Select(worker => (string)worker!).ToList();
        int id = Convert.ToInt32(told["first"], CultureInfo.InvariantCulture);
        foreach (object? trial in (IEnumerable<object?>)told["trials"]!)
        {
            if (Convert.ToInt32(trial, CultureInfo.InvariantCulture) is >= 0 and int place)
                SetRunner(id, workers[place]);
            id++;
        }
    }

    /// <summary>Who has created the studies that nobody uses yet, for a snapshot. A study with trials is recognized by them.</summary>
    /// <returns>The workers by the studies' ids; null when there is none to tell of.</returns>
    private OrderedDict<string, object?>? CreatorsForSnapshot()
    {
        OrderedDict<string, object?>? told = null;
        foreach (int id in _studies.Keys)
            if (_studyIdToTrialIds[id].Count == 0 && _creators.TryGetValue(id, out string? worker))
                (told ??= new OrderedDict<string, object?>())[id.ToString(CultureInfo.InvariantCulture)] = worker;
        return told;
    }

    /// <summary>Reads what <see cref="CreatorsForSnapshot" /> has written.</summary>
    /// <param name="told">The workers by the studies' ids.</param>
    private void ReadCreators(OrderedDict<string, object?> told)
    {
        foreach (var (id, worker) in told)
            _creators[int.Parse(id, NumberStyles.None, CultureInfo.InvariantCulture)] = Shared((string)worker!);
    }

    /// <summary>Takes over what another state knows, when a storage goes over from it to this one: this one may come from an older snapshot.</summary>
    /// <param name="known">The other state.</param>
    /// <param name="repair">Where its studies and trials are here.</param>
    internal void RememberWorkersOf(JournalStorageReplayResult known, JournalRepair repair)
    {
        for (int id = 0; id < known._runners.Count; id++)
            if (known._runners[id] is { } worker && repair.TrialNow(id) is >= 0 and int here && RunnerOf(here) is null)
                SetRunner(here, worker);
        foreach (var (id, worker) in known._creators)
            if (repair.StudyNow(id) is >= 0 and int here)
                _creators.TryAdd(here, Shared(worker));
    }
}
