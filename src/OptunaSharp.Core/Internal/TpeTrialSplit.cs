using System;
using System.Collections.Generic;
using System.Linq;

namespace OptunaSharp.Internal;

/// <summary>
///     Port of the trial-splitting helpers in <c>optuna/samplers/_tpe/sampler.py</c>, shared with
///     <c>PedAnovaImportanceEvaluator</c> and the multi-objective TPE split. The HSSP tie-break in
///     <see cref="SplitCompleteTrialsMultiObjective" /> routes through <see cref="Hypervolume" />
///     (Phase 2.10).
/// </summary>
internal static class TpeTrialSplit
{
    // -------------------------------------------------------------------------------------------
    // Module-level defaults from sampler.py (gamma / weights).
    // -------------------------------------------------------------------------------------------

    /// <summary>Python <c>default_gamma(x) = min(ceil(0.1 * x), 25)</c>.</summary>
    /// <param name="x">The number of observed trials for which to compute the TPE split or observation weights.</param>
    /// <returns>The preferred-group size, capped at 25 observations.</returns>
    internal static int DefaultGamma(int x) => Math.Min((int)Math.Ceiling(0.1 * x), 25);

    /// <summary>Python <c>default_gamma_multiobjective(x) = ceil(0.1 * x)</c>.</summary>
    /// <param name="x">The number of observed trials for which to compute the TPE split or observation weights.</param>
    /// <returns>The preferred-group size for multi-objective TPE.</returns>
    internal static int DefaultGammaMultiObjective(int x) => (int)Math.Ceiling(0.1 * x);

    /// <summary>Python <c>hyperopt_default_gamma(x) = min(ceil(0.25 * x**0.5), 25)</c>.</summary>
    /// <param name="x">The number of observed trials for which to compute the TPE split or observation weights.</param>
    /// <returns>The Hyperopt-compatible preferred-group size, capped at 25 observations.</returns>
    internal static int HyperoptDefaultGamma(int x) => Math.Min((int)Math.Ceiling(0.25 * Math.Pow(x, 0.5)), 25);

    /// <summary>Python <c>default_weights(x)</c> — uniform below 25, ramp+flat at and above 25.</summary>
    /// <param name="x">The number of observed trials for which to compute the TPE split or observation weights.</param>
    /// <returns>Observation weights in historical order, with the most recent 25 given unit weight.</returns>
    internal static double[] DefaultWeights(int x)
    {
        if (x == 0)
            return Array.Empty<double>();
        // np.linspace(1/x, 1, x-25) followed by the flat tail. Write
        // directly into the final array, including the one-point ramp.
        var result = new double[x];
        int ramp = Math.Max(0, x - 25);
        if (ramp != 0)
        {
            double start = 1.0 / x;
            result[0] = start;
            if (ramp > 1)
            {
                double step = (1.0 - start) / (ramp - 1);
                for (int i = 1; i < ramp - 1; i++)
                    result[i] = i * step + start;
                result[ramp - 1] = 1.0;
            }
        }
        result.AsSpan(ramp).Fill(1.0);
        return result;
    }
    // -------------------------------------------------------------------------------------------
    // Trial splitting (below / above).
    // -------------------------------------------------------------------------------------------

    /// <summary>Python <c>_split_trials(study, trials, n_below)</c>.</summary>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The preferred and remaining trials, each sorted by trial number.</returns>
    internal static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitTrials(
        Study study, IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        // A sampler snapshot is usually entirely feasible and complete. Its
        // completed prefix can be read directly until another state occurs.
        var snapshot = trials as List<FrozenTrial>;
        List<FrozenTrial>? complete = snapshot is null && trials is not Storages.InMemoryStorage.SamplerHistory
            ? new(trials.Count) : null;
        List<FrozenTrial>? pruned = null, running = null, infeasible = null;
        int index = 0;
        foreach (var trial in trials)
        {
            if (trial.State == TrialState.Running)
                (running ??= new()).Add(trial); // constraints are not yet set
            else if (GetInfeasibleTrialScore(trial) > 0)
                (infeasible ??= new()).Add(trial);
            else if (trial.State == TrialState.Complete)
            {
                complete?.Add(trial);
                index++;
                continue;
            }
            else if (trial.State == TrialState.Pruned)
                (pruned ??= new()).Add(trial);
            else
                System.Diagnostics.Debug.Assert(false, "Unexpected trial state in _split_trials.");
            if (complete is null)
            {
                if (snapshot is not null)
                    complete = snapshot.GetRange(0, index);
                else
                {
                    complete = new List<FrozenTrial>(trials.Count);
                    for (int i = 0; i < index; i++) complete.Add(trials[i]);
                }
            }
            index++;
        }

        var (belowComplete, aboveComplete) = SplitCompleteTrials(complete ?? trials, study, nBelow);
        if (pruned is null && infeasible is null && running is null)
        {
            SortByNumber(belowComplete);
            SortByNumber(aboveComplete);
            return (belowComplete, aboveComplete);
        }
        pruned ??= new();
        infeasible ??= new();
        running ??= new();
        nBelow = Math.Max(0, nBelow - belowComplete.Count);
        var (belowPruned, abovePruned) = SplitPrunedTrials(pruned, study, nBelow);
        nBelow = Math.Max(0, nBelow - belowPruned.Count);
        var (belowInfeasible, aboveInfeasible) = SplitInfeasibleTrials(infeasible, nBelow);

        var below = new List<FrozenTrial>(belowComplete.Count + belowPruned.Count + belowInfeasible.Count);
        below.AddRange(belowComplete);
        below.AddRange(belowPruned);
        below.AddRange(belowInfeasible);
        var above = new List<FrozenTrial>(aboveComplete.Count + abovePruned.Count + aboveInfeasible.Count + running.Count);
        above.AddRange(aboveComplete);
        above.AddRange(abovePruned);
        above.AddRange(aboveInfeasible);
        above.AddRange(running);

        SortByNumber(below);
        SortByNumber(above);
        return (below, above);
    }

    /// <summary>Python <c>_split_complete_trials(trials, study, n_below)</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The preferred and remaining completed trials according to the study objectives.</returns>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitCompleteTrials(
        IReadOnlyList<FrozenTrial> trials, Study study, int nBelow)
    {
        nBelow = Math.Min(nBelow, trials.Count);
        return study.Directions.Count <= 1
            ? SplitCompleteTrialsSingleObjective(trials, study, nBelow)
            : SplitCompleteTrialsMultiObjective(trials, study, nBelow);
    }

    /// <summary>Python <c>_split_complete_trials_single_objective(trials, study, n_below)</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The best requested completed trials and the remaining trials in objective order.</returns>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitCompleteTrialsSingleObjective(
        IReadOnlyList<FrozenTrial> trials, Study study, int nBelow)
    {
        // Python's `sorted` is stable: ties keep input order. The trials are sorted by (value, position), descending
        // values for a maximized objective, which is the order LINQ's stable OrderBy / OrderByDescending produced, with
        // the same double.CompareTo semantics (NaN first, -0.0 equal to 0.0). Plan 15: (value, position) structs that
        // compare themselves, so the generic sort calls CompareTo directly instead of a comparer through an interface,
        // and the two sides built at their final sizes instead of three intermediate lists per ask.
        int n = trials.Count;
        bool descending = study.Directions[0] != StudyDirection.Minimize;
        if (nBelow is >= 0 and <= SelectionMaxBelow)
            return SelectBestInPositionOrder(trials, nBelow, descending);

        var keyed = new ValueThenPosition[n];
        for (int i = 0; i < n; i++)
            keyed[i] = new ValueThenPosition(trials[i].Value!.Value, i, descending);
        Array.Sort(keyed);

        var below = new List<FrozenTrial>(nBelow);
        var above = new List<FrozenTrial>(n - nBelow);
        for (int r = 0; r < n; r++)
            (r < nBelow ? below : above).Add(trials[keyed[r].Position]);
        return (below, above);
    }

    /// <summary>
    ///     The largest preferred group <see cref="SelectBestInPositionOrder" /> handles: its working set lives on the stack
    ///     (16 bytes per entry plus 4 per position), and the default gammas cap the group at 25.
    /// </summary>
    private const int SelectionMaxBelow = 64;

    /// <summary>
    ///     The single-objective split without sorting the history (2026-12-07 perf pass): the <paramref name="nBelow" />
    ///     best trials by (value, position) are selected in one pass, and both sides are returned in input order.
    /// </summary>
    /// <param name="trials">The complete trials, each with a value.</param>
    /// <param name="nBelow">The size of the preferred group, from 0 to <see cref="SelectionMaxBelow" />, at most <c>trials.Count</c>.</param>
    /// <param name="descending">Whether larger values are better (a maximized objective).</param>
    /// <returns>The preferred and the remaining trials, each in the order of <paramref name="trials" />.</returns>
    /// <exception cref="InvalidOperationException">A trial has no value (read for every trial, in order, as the sorting path does).</exception>
    /// <remarks>
    ///     <para>
    ///         <b>The same split.</b> <see cref="ValueThenPosition" /> is a total order (positions are distinct), so the
    ///         preferred group is one set, whichever algorithm finds it: the first <paramref name="nBelow" /> entries of
    ///         the sorted keys, or the <paramref name="nBelow" /> smallest keys kept here. The sorting path returned the
    ///         sides in value order, this one in input order; <see cref="SplitTrials" />, the only caller, sorts both sides
    ///         by trial number before returning them, and trial numbers are unique, so the returned lists are identical.
    ///     </para>
    ///     <para>
    ///         <b>Cost.</b> A TPE ask split its whole history by a full sort (n log n comparisons) and then sorted the
    ///         larger side back by number (another n log n). Here each trial costs one comparison with the current
    ///         worst kept key, plus a shift of at most <paramref name="nBelow" /> entries for the few that enter; the
    ///         sampler's history is read in trial-number order, so both sides come out ascending and the sort by number
    ///         finds nothing to do.
    ///     </para>
    /// </remarks>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) SelectBestInPositionOrder(
        IReadOnlyList<FrozenTrial> trials, int nBelow, bool descending)
    {
        int n = trials.Count;
        // The best keys so far, ascending: best[count - 1] is the worst kept one, the one a newcomer must beat.
        Span<ValueThenPosition> best = stackalloc ValueThenPosition[nBelow];
        int count = 0;
        for (int i = 0; i < n; i++)
        {
            // Every value is read, in order, as the sorting path reads them: a trial without one throws at the same trial.
            var key = new ValueThenPosition(trials[i].Value!.Value, i, descending);
            int at;
            if (count < nBelow)
            {
                at = count++;
            }
            else if (nBelow > 0 && key.CompareTo(best[nBelow - 1]) < 0)
            {
                at = nBelow - 1;   // the worst kept key leaves; the newcomer moves up from its slot
            }
            else
            {
                continue;
            }
            // Insertion step: shift every kept key that sorts after the newcomer one slot down.
            while (at > 0 && key.CompareTo(best[at - 1]) < 0)
            {
                best[at] = best[at - 1];
                at--;
            }
            best[at] = key;
        }

        // The selected positions in input order, then one pass splitting the history: members below, the rest above.
        Span<int> positions = stackalloc int[nBelow];
        for (int r = 0; r < nBelow; r++)
            positions[r] = best[r].Position;
        positions.Sort();

        var below = new List<FrozenTrial>(nBelow);
        var above = new List<FrozenTrial>(n - nBelow);
        int next = 0;
        for (int i = 0; i < n; i++)
        {
            if (next < nBelow && positions[next] == i)
            {
                below.Add(trials[i]);
                next++;
            }
            else
            {
                above.Add(trials[i]);
            }
        }
        return (below, above);
    }

    /// <summary>
    ///     A trial's objective value and position, ordered by value (ascending, or descending for a maximized
    ///     objective), ties by position: the order of a stable sort by value.
    /// </summary>
    /// <remarks>
    ///     Values compare with <see cref="double.CompareTo(double)" />, the comparison LINQ's default comparer made, so NaN
    ///     sorts first and -0.0 ties with 0.0; reversing its sign for the descending order is what
    ///     <c>OrderByDescending</c> did. Positions are distinct, so the order is total and any correct sort yields it.
    ///     Every element of one sort carries the same direction.
    /// </remarks>
    private readonly struct ValueThenPosition : IComparable<ValueThenPosition>
    {
        /// <summary>The trial's objective value.</summary>
        internal readonly double Value;

        /// <summary>The trial's position in the input list.</summary>
        internal readonly int Position;

        private readonly bool _descending;

        /// <summary>Pairs a value with its position.</summary>
        /// <param name="value">The trial's objective value.</param>
        /// <param name="position">The trial's position in the input list.</param>
        /// <param name="descending">Whether larger values come first; the same for every element of a sort.</param>
        internal ValueThenPosition(double value, int position, bool descending)
        {
            Value = value;
            Position = position;
            _descending = descending;
        }

        /// <summary>Compares by value, then by position.</summary>
        /// <param name="other">The element to compare with.</param>
        /// <returns>Negative when this sorts first, positive when <paramref name="other" /> does, zero only for the same position.</returns>
        public int CompareTo(ValueThenPosition other)
        {
            int byValue = Value.CompareTo(other.Value);
            if (_descending)
                byValue = -byValue;
            return byValue != 0 ? byValue : Position.CompareTo(other.Position);
        }
    }

    /// <summary>Python <c>_get_pruned_trial_score(trial, study)</c>.</summary>
    /// <param name="trial">The trial whose recorded state and values are used.</param>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <returns>A lexicographic score prioritizing later pruning steps and then better intermediate values.</returns>
    /// <exception cref="NumSharp.RuntimeError">
    ///     The study is multi-objective and the trial's last intermediate value is not NaN: Optuna reads
    ///     <c>study.direction</c> here, which raises for a multi-objective study, so its TPE trial fails (QA-79).
    /// </exception>
    private static (double, double) GetPrunedTrialScore(FrozenTrial trial, Study study)
    {
        if (trial.IntermediateValuesForRead.Count > 0)
        {
            long step = trial.IntermediateValuesForRead.Keys.Max();  // max(dict.items()) compares by key (step).
            double intermediateValue = trial.IntermediateValuesForRead[step];
            if (double.IsNaN(intermediateValue))
                return (-step, double.PositiveInfinity);
            // `study.direction`, not `directions[0]`: the property raises on a multi-objective study, as Optuna's does.
            // Such a study reaches this only through added or foreign PRUNED trials with reports (report() refuses
            // multi-objective studies on both sides).
            if (study.Direction == StudyDirection.Minimize)
                return (-step, intermediateValue);
            return (-step, -intermediateValue);
        }
        return (1, 0.0);
    }

    /// <summary>Python <c>_split_pruned_trials(trials, study, n_below)</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The preferred and remaining pruned trials ranked by pruning step and intermediate value.</returns>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitPrunedTrials(
        IReadOnlyList<FrozenTrial> trials, Study study, int nBelow)
    {
        nBelow = Math.Min(nBelow, trials.Count);
        var sorted = trials
            .Select(t => (Trial: t, Score: GetPrunedTrialScore(t, study)))
            .OrderBy(x => x.Score.Item1)
            .ThenBy(x => x.Score.Item2)
            .Select(x => x.Trial)
            .ToList();
        return (sorted.Take(nBelow).ToList(), sorted.Skip(nBelow).ToList());
    }

    /// <summary>
    ///     Sorts trials by number in place, as <c>trials.sort(key=lambda trial: trial.number)</c> does in
    ///     <c>_split_trials</c>.
    /// </summary>
    /// <param name="trials">The trials to sort; their numbers are distinct.</param>
    /// <remarks>
    ///     Trial numbers are unique within a study, so every correct sort produces the same order, and sorting the
    ///     numbers as primitive keys with the trials alongside gives exactly what the comparison-delegate sort gave
    ///     (plan 15: the delegate was called about n log n times per ask on the above list).
    /// </remarks>
    private static void SortByNumber(List<FrozenTrial> trials)
    {
        int n = trials.Count;
        if (n < 2)
            return;
        // Already ascending (always so on the multi-objective path, which builds both sides in the history's order):
        // sorting would leave every trial where it is, so it is skipped. Copying out and back regardless made that path
        // 10-20% slower than the in-place delegate sort it replaced (split bench, two objectives).
        bool ascending = true;
        for (int i = 1; i < n && ascending; i++)
            ascending = trials[i - 1].Number < trials[i].Number;
        if (ascending)
            return;
        var numbers = new int[n];
        var items = new FrozenTrial[n];
        for (int i = 0; i < n; i++)
        {
            items[i] = trials[i];
            numbers[i] = items[i].Number;
        }
        Array.Sort(numbers, items);
        for (int i = 0; i < n; i++)
            trials[i] = items[i];
    }

    /// <summary>Python <c>_get_infeasible_trial_score(trial) = sum(v for v in constraints.values() if v > 0)</c>.</summary>
    /// <param name="trial">The trial whose recorded state and values are used.</param>
    /// <returns>The sum of positive constraint violations, or positive infinity when feasibility information is unavailable.</returns>
    private static double GetInfeasibleTrialScore(FrozenTrial trial)
    {
        double sum = 0.0;
        // Most trials record no constraint, and then the loop below adds nothing: return its 0.0 without building the
        // empty constraints dictionary (plan 15; the split scores every trial on every ask, so that was one dictionary
        // per trial per ask, two thirds of what a 1,000-trial split allocated). A trial with any constraint, in the
        // old list format or the per-key one, takes the original path.
        if (!ConstrainedOptimization.HasConstraints(trial.SystemAttrs))
            return sum;
        foreach (var v in trial.Constraints.Values)
        {
            if (v > 0)
                sum += v;
        }
        return sum;
    }

    /// <summary>Python <c>_split_infeasible_trials(trials, n_below)</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The trials with smallest constraint violation and the remaining infeasible trials.</returns>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitInfeasibleTrials(
        IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        nBelow = Math.Min(nBelow, trials.Count);
        var sorted = trials
            .Select(t => (Trial: t, Score: GetInfeasibleTrialScore(t)))
            .OrderBy(x => x.Score)
            .Select(x => x.Trial)
            .ToList();
        return (sorted.Take(nBelow).ToList(), sorted.Skip(nBelow).ToList());
    }

    /// <summary>Python <c>_split_complete_trials_multi_objective(trials, study, n_below)</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The preferred Pareto-ranked trials and the remainder, using hypervolume to split a partial rank.</returns>
    /// <exception cref="ArgumentException">
    ///     <paramref name="nBelow" /> is negative or above the trial count, which only a custom <c>gamma</c> can produce:
    ///     Optuna's bare <c>assert 0 &lt; n_below &lt; len(trials)</c>, which fails the trial (QA-16).
    /// </exception>
    internal static (List<FrozenTrial> Below, List<FrozenTrial> Above) SplitCompleteTrialsMultiObjective(
        IReadOnlyList<FrozenTrial> trials, Study study, int nBelow)
    {
        if (nBelow == 0)
            return (new List<FrozenTrial>(), trials.ToList());
        if (nBelow == trials.Count)
            return (trials.ToList(), new List<FrozenTrial>());

        // Optuna asserts the open interval, so a gamma returning a negative count fails the trial with AssertionError().
        // This was a Debug.Assert, gone from the Release build, and the split went on with that count (QA-16).
        // AssertionError maps to ArgumentException (QA-80); a bare assert has no message, so the message is its condition.
        if (!(0 < nBelow && nBelow < trials.Count))
            throw new ArgumentException("0 < n_below < len(trials)");

        var directions = study.Directions;
        // lvals = np.array([trial.values]) * [(-1 if MAXIMIZE else 1) per objective]: the same product per value as the
        // LINQ projection this replaces (2026-12-08 perf pass: its iterators and enumerators were allocated per trial on
        // every MOTPE sample), with the signs read once.
        int nObjectives = directions.Count;
        var signs = new double[nObjectives];
        for (int i = 0; i < nObjectives; i++)
            signs[i] = directions[i] == StudyDirection.Maximize ? -1.0 : 1.0;
        var lvals = new double[trials.Count][];
        for (int t = 0; t < lvals.Length; t++)
        {
            var values = trials[t].Values!;
            var row = new double[values.Count];
            for (int i = 0; i < row.Length; i++)
                row[i] = signs[i] * values[i];
            lvals[t] = row;
        }

        var nondominationRanks = MultiObjective.FastNonDominationRank(lvals, nBelow: nBelow);

        // ranks, rank_counts = np.unique(nondomination_ranks, return_counts=True).
        var counts = new SortedDictionary<int, int>();
        foreach (int r in nondominationRanks)
            counts[r] = counts.TryGetValue(r, out int c) ? c + 1 : 1;
        var ranks = counts.Keys.ToArray();
        var rankCounts = counts.Values.ToArray();

        // last_rank_before_tiebreak = max(ranks[cumsum(rank_counts) <= n_below], initial=-1).
        int lastRankBeforeTiebreak = -1;
        int cumsum = 0;
        for (int i = 0; i < ranks.Length; i++)
        {
            cumsum += rankCounts[i];
            if (cumsum <= nBelow)
                lastRankBeforeTiebreak = Math.Max(lastRankBeforeTiebreak, ranks[i]);
        }

        var belowIndices = new List<int>();
        for (int i = 0; i < nondominationRanks.Length; i++)
        {
            if (nondominationRanks[i] <= lastRankBeforeTiebreak)
                belowIndices.Add(i);
        }

        if (belowIndices.Count < nBelow)
        {
            // Tie-break with the Hypervolume Subset Selection Problem (HSSP).
            System.Diagnostics.Debug.Assert(
                lastRankBeforeTiebreak + 1 < ranks.Length
                && ranks[lastRankBeforeTiebreak + 1] == lastRankBeforeTiebreak + 1);
            var needTiebreak = new List<int>();
            for (int i = 0; i < nondominationRanks.Length; i++)
                if (nondominationRanks[i] == lastRankBeforeTiebreak + 1)
                    needTiebreak.Add(i);

            var rankILvals = needTiebreak.Select(i => lvals[i]).ToArray();
            int subsetSize = nBelow - belowIndices.Count;
            var referencePoint = GetReferencePoint(rankILvals);
            var selected = Hypervolume.SolveHssp(rankILvals, needTiebreak.ToArray(), subsetSize, referencePoint);
            belowIndices.AddRange(selected);
        }

        var belowSet = new HashSet<int>(belowIndices);
        var below = new List<FrozenTrial>();
        var above = new List<FrozenTrial>();
        for (int i = 0; i < trials.Count; i++)
        {
            if (belowSet.Contains(i))
                below.Add(trials[i]);
            else
                above.Add(trials[i]);
        }
        return (below, above);
    }

    /// <summary>Python <c>_get_reference_point(loss_vals)</c> (sampler.py). <c>EPS = 1e-12</c>.</summary>
    /// <param name="lossVals">Objective rows converted to minimization, one solution per row.</param>
    /// <returns>A reference vector worse than the observed objective extremes in the operation's coordinate convention.</returns>
    private static double[] GetReferencePoint(double[][] lossVals)
    {
        int m = lossVals[0].Length;
        var referencePoint = new double[m];
        for (int k = 0; k < m; k++)
        {
            double worst = double.NegativeInfinity;  // np.max(loss_vals, axis=0)[k].
            foreach (var row in lossVals)
                worst = Math.Max(worst, row[k]);
            double r = Math.Max(1.1 * worst, 0.9 * worst);
            referencePoint[k] = r == 0.0 ? 1e-12 : r;
        }
        return referencePoint;
    }
}

/// <summary>
///     The last below/above split a TPE sampler computed, reused while the same trial records are split again (Rustuna
///     plan 13, item S5). Independent TPE (the default for several objectives) splits the history once per parameter, and
///     every parameter of a trial sees the same records, so a 40-parameter trial computed the same split 40 times: about
///     a quarter of a multi-objective run, in the non-domination ranks and the hypervolume tie-break.
/// </summary>
/// <remarks>
///     <para>
///         <b>Why the records themselves are the key.</b> <see cref="TpeTrialSplit.SplitTrials" /> is a function of the
///         records it is given (their state, values, intermediate values and constraints), the study's directions and
///         <c>n_below</c>. A finished record never changes, and a record changes reference whenever its trial is written
///         after a reader got it: storages publish a new record on every state change, and <c>InMemoryStorage</c>
///         copies a handed-out record before writing it. So the same references in the same order, of the same study,
///         with the same <c>n_below</c>, split the same way, and a cached split is returned only then. Anything else
///         (a new trial, another study, a running trial written by another worker under constant liar, a storage that
///         builds new records per read) misses and splits afresh, which is what the sampler did every time before.
///     </para>
///     <para>
///         Not thread-safe: the sampler calls it under its own monitor (THREADING.md §6.3), and a
///         <see cref="SamplerConcurrency.PerWorker" /> worker instance gets a cache of its own.
///     </para>
/// </remarks>
internal sealed class TpeSplitCache
{
    private OptunaSharp.Storages.BaseStorage? _storage;
    private int _studyId;
    private int _nBelow;
    // The key: the records of the cached split, in order, in the first _trialCount slots. The array is kept and refilled
    // across misses (2026-12-07 perf pass): a multivariate TPE ask misses on every new trial, and a new history-sized
    // copy per ask was the sampler's largest per-ask reference array. Slots past the count hold no record.
    private FrozenTrial[] _trials = Array.Empty<FrozenTrial>();
    private Storages.InMemoryStorage.SamplerHistory? _finishedPrefix;
    private int _trialCount;
    private List<FrozenTrial> _below = new();
    private List<FrozenTrial> _above = new();

    /// <summary>How many splits were computed rather than reused: a diagnostic the tests read.</summary>
    internal int Computed { get; private set; }

    /// <summary>
    ///     <see cref="TpeTrialSplit.SplitTrials" /> for these records, reused when the previous call split the very same
    ///     records of the same study with the same <paramref name="nBelow" />.
    /// </summary>
    /// <param name="study">The study the records belong to; its storage and id are part of the key.</param>
    /// <param name="trials">The records to split, in the order the sampler read them.</param>
    /// <param name="nBelow">The number of trials the preferred group should hold.</param>
    /// <returns>New lists the caller may change, holding the preferred and the remaining records by trial number.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="study" /> or <paramref name="trials" /> is null.</exception>
    /// <exception cref="Exception">Whatever <see cref="TpeTrialSplit.SplitTrials" /> throws on a miss; nothing is cached then.</exception>
    internal (List<FrozenTrial> Below, List<FrozenTrial> Above) Split(Study study, IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        ArgumentNullException.ThrowIfNull(study);
        ArgumentNullException.ThrowIfNull(trials);

        Refresh(study, trials, nBelow);

        // Copies: the cached lists must survive a caller that changes what it was given.
        return (new List<FrozenTrial>(_below), new List<FrozenTrial>(_above));
    }

    /// <summary>
    ///     <see cref="Split" /> without its defensive copies, for a caller that only reads the two groups: the cached lists
    ///     themselves (plan 15).
    /// </summary>
    /// <param name="study">The study the records belong to; its storage and id are part of the key.</param>
    /// <param name="trials">The records to split, in the order the sampler read them.</param>
    /// <param name="nBelow">The number of trials the preferred group should hold.</param>
    /// <returns>
    ///     The preferred and the remaining records by trial number, the same groups <see cref="Split" /> returns. <b>Never
    ///     change them</b>: a later call that reuses this split returns these very lists.
    /// </returns>
    /// <exception cref="ArgumentNullException"><paramref name="study" /> or <paramref name="trials" /> is null.</exception>
    /// <exception cref="Exception">Whatever <see cref="TpeTrialSplit.SplitTrials" /> throws on a miss; nothing is cached then.</exception>
    /// <remarks>
    ///     Safe to share: a split's lists are built by <see cref="TpeTrialSplit.SplitTrials" />, stored, and never changed
    ///     afterwards; a miss replaces the fields with new lists, so a list already handed out keeps its contents. TPE's
    ///     estimator build only reads them, and copying them cost two history-sized arrays per sampled parameter in
    ///     independent mode.
    /// </remarks>
    internal (IReadOnlyList<FrozenTrial> Below, IReadOnlyList<FrozenTrial> Above) SplitShared(
        Study study, IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        ArgumentNullException.ThrowIfNull(study);
        ArgumentNullException.ThrowIfNull(trials);

        Refresh(study, trials, nBelow);
        return (_below, _above);
    }

    /// <summary>Makes the cached split the split of these records: computes and stores it unless it already is.</summary>
    /// <param name="study">The study the records belong to; its storage and id are part of the key.</param>
    /// <param name="trials">The records to split, in the order the sampler read them.</param>
    /// <param name="nBelow">The number of trials the preferred group should hold.</param>
    /// <exception cref="Exception">Whatever <see cref="TpeTrialSplit.SplitTrials" /> throws on a miss; nothing is cached then.</exception>
    private void Refresh(Study study, IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        if (!Matches(study, trials, nBelow))
        {
            var (below, above) = TpeTrialSplit.SplitTrials(study, trials, nBelow);
            // Stored only after the split succeeded, so a throwing split leaves the previous entry consistent.
            if (trials is Storages.InMemoryStorage.SamplerHistory { Running: null } prefix)
            {
                // The prefix itself is an immutable key. Release any references
                // from the last mutable snapshot when switching representations.
                if (_finishedPrefix is null)
                    Array.Clear(_trials, 0, _trialCount);
                _finishedPrefix = prefix;
                _trialCount = prefix.Count;
            }
            else
            {
                if (_finishedPrefix is not null)
                    _trialCount = 0;
                StoreKey(trials);
                _finishedPrefix = null;
            }
            _storage = study.Storage;
            _studyId = study.StudyId;
            _nBelow = nBelow;
            _below = below;
            _above = above;
            Computed++;
        }
    }

    /// <summary>
    ///     Makes <paramref name="trials" /> the key: copies them into the kept array, growing it (to at least double) only
    ///     when it is too small, and clears the slots a shorter key no longer uses so they hold no record alive.
    /// </summary>
    /// <param name="trials">The records just split, in order.</param>
    private void StoreKey(IReadOnlyList<FrozenTrial> trials)
    {
        int count = trials.Count;
        if (_trials.Length < count)
            _trials = new FrozenTrial[Math.Max(count, 2 * _trials.Length)];
        else if (count < _trialCount)
            Array.Clear(_trials, count, _trialCount - count);
        if (trials is List<FrozenTrial> list)
            list.CopyTo(_trials);
        else
            for (int i = 0; i < count; i++)
                _trials[i] = trials[i];
        _trialCount = count;
    }

    /// <summary>Whether the cached split was computed from exactly these records of this study with this size.</summary>
    /// <param name="study">The study being sampled.</param>
    /// <param name="trials">The records about to be split.</param>
    /// <param name="nBelow">The requested size of the preferred group.</param>
    /// <returns>True when every key part matches, the records compared by reference and in order.</returns>
    private bool Matches(Study study, IReadOnlyList<FrozenTrial> trials, int nBelow)
    {
        if (_storage is null || !ReferenceEquals(_storage, study.Storage) || _studyId != study.StudyId
            || _nBelow != nBelow || _trialCount != trials.Count)
            return false;
        // Each parameter of independent TPE sees the same immutable prefix.
        // Other callers can supply a mutable list, which must still be checked.
        if (_finishedPrefix is not null && ReferenceEquals(_finishedPrefix, trials))
            return true;
        for (int i = 0; i < _trialCount; i++)
        {
            FrozenTrial previous = _finishedPrefix is null ? _trials[i] : _finishedPrefix[i];
            if (!ReferenceEquals(previous, trials[i]))
                return false;
        }
        return true;
    }
}
