using System.Collections.Generic;
using System.Linq;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     What one storage has done itself since it was opened, in the journal's present ids. After the server has lost records this decides where the
///     journal and the worker's memory contradict each other: a worker knows best about its own work, and what it remembers of others may be old.
/// </summary>
internal sealed class JournalOwnWork
{
    /// <summary>The trials it has written to. Its values are the newer ones there.</summary>
    public HashSet<int> Trials { get; } = new();

    /// <summary>The studies it has created. One of them that is missing was lost and not deleted, however many of its name were deleted before.</summary>
    public HashSet<int> Studies { get; } = new();

    /// <summary>
    ///     The names of the studies it has deleted and not created again. When one of them turns up without a trial, it is the old study that has come back
    ///     (<see cref="JournalStorageReplayResult.FindUnused" />).
    /// </summary>
    public HashSet<string> DeletedNames { get; } = new();

    /// <summary>The studies that the repair under way has put back, by their new ids.</summary>
    public HashSet<int> PutBack { get; } = new();

    /// <summary>The study attributes it has set: the study's id, whether it is a system attribute, and the name.</summary>
    public HashSet<(int Study, bool System, string Key)> StudyAttrs { get; } = new();

    /// <summary>Follows a repair to where everything is in the new history. What is not there any more is forgotten.</summary>
    /// <param name="repair">Where everything is found.</param>
    public void Follow(JournalRepair repair)
    {
        List<int> trials = Trials.Select(repair.TrialNow).Where(id => id >= 0).ToList(), studies = Studies.Select(repair.StudyNow).Where(id => id >= 0).ToList();
        var attrs = StudyAttrs.Select(attr => attr with { Study = repair.StudyNow(attr.Study) }).Where(attr => attr.Study >= 0).ToList();
        Trials.Clear();
        Trials.UnionWith(trials);
        Studies.Clear();
        Studies.UnionWith(studies);
        StudyAttrs.Clear();
        StudyAttrs.UnionWith(attrs);
    }
}
