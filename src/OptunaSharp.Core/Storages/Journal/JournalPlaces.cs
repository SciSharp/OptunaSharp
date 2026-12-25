using System.Collections.Generic;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     Where the studies and trials are now whose ids somebody holds from before the server lost records. An id in a journal is a place in
///     it, and when other workers have written since, a trial that is put back gets another place. An objective that has been
///     running for an hour still has the old id in its hands, and everything it stores under it must reach its own trial.
/// </summary>
/// <remarks>
///     <para>
///         A list of trials carries the journal's own ids, which are right for every worker; a sampler that stores the ids of a population, for
///         example, must not store ones that are only valid here. A single trial that is asked for by its id comes back with the very id that was
///         asked for, because the caller goes on to write under it. The two differ only for trials that have moved, and for a new trial that has
///         got a number which somebody still holds for a moved one: it is handed out under a substitute.
///     </para>
///     <para>For studies both ways are kept, because a <see cref="Study" /> compares and uses its id for as long as it lives.</para>
///     <para>A storage has none of this before the first loss. Used under the storage's lock.</para>
/// </remarks>
internal sealed class JournalPlaces
{
    private readonly Dictionary<int, int> _trials = new(); // id in somebody's hands -> place; -1 when the trial is gone
    private readonly Dictionary<int, int> _substitutes = new(); // place -> the substitute for a number that is in use; also in _trials
    private readonly Dictionary<(int Study, int Number), int> _numbers = new(); // a moved trial's study and old number -> its old id
    private readonly Dictionary<int, int> _studies = new(); // id in somebody's hands -> place; -1 when the study is gone
    private readonly Dictionary<int, int> _studyIds = new(); // the way back
    private int _spare = int.MaxValue; // ids that no journal gives out, for the case that a place's own number is in use

    /// <summary>The place of a trial.</summary>
    /// <param name="id">The id as a caller holds it.</param>
    /// <returns>The trial's id in the journal; -1 for one that is gone, which no record can match.</returns>
    public int Trial(int id) => _trials.GetValueOrDefault(id, id);

    /// <summary>Whether an id belongs to a trial that has moved, so that the journal's trial of that id is another one.</summary>
    /// <param name="id">The id.</param>
    /// <returns><c>true</c> when it does.</returns>
    public bool HasMoved(int id) => _trials.ContainsKey(id);

    /// <summary>Gives an id back to the journal's own trial of that number, once the moved one no longer needs it.</summary>
    /// <param name="id">The id.</param>
    public void Release(int id) => _trials.Remove(id);

    /// <summary>The id to hand out for a trial to somebody who is going to write under it.</summary>
    /// <param name="place">The trial's id in the journal.</param>
    /// <returns>The same, or a substitute when somebody still holds that id for another trial.</returns>
    public int TrialId(int place)
    {
        if (!_trials.ContainsKey(place))
            return place;
        if (_substitutes.TryGetValue(place, out int id))
            return id;
        id = --_spare;
        _trials[id] = place;
        _substitutes[place] = id;
        return id;
    }

    /// <summary>The id of a moved trial by the number it had, for a caller that tells a trial by number.</summary>
    /// <param name="study">The study's id as callers know it.</param>
    /// <param name="number">The trial's old number.</param>
    /// <param name="id">The trial's old id.</param>
    /// <returns><c>false</c> when no trial of that number has moved.</returns>
    public bool TryGetByNumber(int study, int number, out int id) => _numbers.TryGetValue((study, number), out id);

    /// <summary>The place of a study.</summary>
    /// <param name="id">The id as a caller holds it.</param>
    /// <returns>The study's id in the journal; -1 for one that is gone.</returns>
    public int Study(int id) => _studies.GetValueOrDefault(id, id);

    /// <summary>The id to hand out for a study.</summary>
    /// <param name="place">The study's id in the journal.</param>
    /// <returns>The id under which callers know it; a new one for a study that is new and whose number another study's holder uses.</returns>
    public int StudyId(int place)
    {
        if (_studyIds.TryGetValue(place, out int id))
            return id;
        if (!_studies.ContainsKey(place))
            return place;
        id = --_spare;
        _studies[id] = place;
        _studyIds[place] = id;
        return id;
    }

    /// <summary>Follows a repair: from now on every id leads to where its study or trial is in the new history.</summary>
    /// <param name="known">The history before.</param>
    /// <param name="repair">Where everything is found in the new one.</param>
    public void Follow(JournalStorageReplayResult known, JournalRepair repair)
    {
        int Now(int place) => place >= 0 && place < repair.Trials.Length ? repair.Trials[place] : -1;
        foreach (var (id, place) in new List<KeyValuePair<int, int>>(_trials))
            _trials[id] = Now(place);
        var substitutes = new List<int>(_substitutes.Values);
        _substitutes.Clear();
        foreach (int id in substitutes)
            if (_trials[id] >= 0)
                _substitutes[_trials[id]] = id;
        for (int id = 0; id < repair.Trials.Length; id++)
        {
            if (repair.Trials[id] == id || !_trials.TryAdd(id, repair.Trials[id]))
                continue; // an id that is in somebody's hands for a trial that moved before stays with that trial
            _numbers[(StudyId(known.StudyIdOfTrial(id)), known.GetTrial(id).Number)] = id;
        }

        var studies = new List<(int Id, int Place)>();
        foreach (FrozenStudy study in known.GetAllStudies())
            studies.Add((StudyId(study.StudyId), repair.Studies.GetValueOrDefault(study.StudyId, -1)));
        _studies.Clear();
        _studyIds.Clear();
        foreach (var (id, place) in studies)
        {
            if (id == place)
                continue;
            _studies[id] = place;
            if (place >= 0)
                _studyIds[place] = id;
        }
    }
}
