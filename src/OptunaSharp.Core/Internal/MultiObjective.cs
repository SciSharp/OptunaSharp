using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Internal;

/// <summary>
///     Port of <c>optuna/study/_multi_objective.py</c>. The NumPy row-wise operations
///     (<c>np.unique(axis=0)</c> lexsort/dedupe) are reproduced in plain C# with identical
///     semantics — everything here is deterministic comparison logic, no RNG.
/// </summary>
internal static class MultiObjective
{
    /// <summary>Python <c>_get_pareto_front_trials_by_trials</c>.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="directions">The optimization direction of each objective, in objective-column order.</param>
    /// <param name="considerConstraint">Whether infeasible trials should be excluded before computing the Pareto front.</param>
    /// <returns>Completed nondominated trials, optionally restricted to feasible trials.</returns>
    /// <exception cref="NumSharp.ValueError">A completed trial's objective count differs from the supplied direction count.</exception>
    internal static List<FrozenTrial> GetParetoFrontTrialsByTrials(
        IEnumerable<FrozenTrial> trials,
        IReadOnlyList<StudyDirection> directions,
        bool considerConstraint = false)
    {
        // NOTE(nabenabe0928): Vectorization relies on all the trials being complete.
        var completeTrials = trials.Where(t => t.State == TrialState.Complete).ToList();
        if (considerConstraint)
            completeTrials = ConstrainedOptimization.GetFeasibleTrials(completeTrials);
        if (completeTrials.Count == 0)
            return new List<FrozenTrial>();

        if (completeTrials.Any(t => t.Values!.Count != directions.Count))
            throw new ValueError("The number of the values and the number of the objectives must be identical.");

        var lossValues = completeTrials
            .Select(t => t.Values!.Select((v, i) => NormalizeValue(v, directions[i])).ToArray())
            .ToArray();
        var onFront = IsParetoFront(lossValues, assumeUniqueLexsorted: false);
        var result = new List<FrozenTrial>();
        for (int i = 0; i < completeTrials.Count; i++)
        {
            if (onFront[i])
                result.Add(completeTrials[i]);
        }
        return result;
    }

    /// <summary>Python <c>_get_pareto_front_trials</c>.</summary>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="considerConstraint">Whether infeasible trials should be excluded before computing the Pareto front.</param>
    /// <returns>The study's completed nondominated trials after the requested feasibility filtering.</returns>
    internal static List<FrozenTrial> GetParetoFrontTrials(Study study, bool considerConstraint = false)
        => GetParetoFrontTrialsByTrials(study.Trials, study.Directions, considerConstraint);

    /// <summary>
    ///     Python <c>_fast_non_domination_rank</c>: non-domination rank based on the fast
    ///     non-dominated sort algorithm of constrained NSGA-II. Correct only up to the
    ///     top-<paramref name="nBelow" /> solutions.
    /// </summary>
    /// <param name="lossValues">Objective rows converted to minimization, one solution per row.</param>
    /// <param name="penalty">The aggregated constraint violation for each row, or null for unconstrained ranking.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The zero-based nondomination rank assigned to each input row.</returns>
    /// <exception cref="NumSharp.ValueError">The constraint-penalty count differs from the number of objective rows.</exception>
    internal static int[] FastNonDominationRank(double[][] lossValues, double[]? penalty = null, int? nBelow = null)
    {
        if (lossValues.Length == 0)
            return Array.Empty<int>();

        int below = nBelow ?? lossValues.Length;
        System.Diagnostics.Debug.Assert(below > 0, "n_below must be a positive integer.");

        if (penalty is null)
            return CalculateNondominationRank(lossValues, below);

        if (penalty.Length != lossValues.Length)
            throw new ValueError(
                "The length of penalty and loss_values must be same, but got " +
                string.Create(CultureInfo.InvariantCulture,
                    $"len(penalty)={penalty.Length} and len(loss_values)={lossValues.Length}."));

        var ranks = Enumerable.Repeat(-1, lossValues.Length).ToArray();
        var feasibleIndices = new List<int>();
        var infeasibleIndices = new List<int>();
        for (int i = 0; i < penalty.Length; i++)
        {
            // NaN penalties fall into neither bucket in NumPy (`penalty <= 0` and `penalty > 0`
            // are both false) — but Optuna guards NaN out upstream, and the final assert would
            // fire; mirror by treating NaN as infeasible-last like the Python assert expects.
            if (penalty[i] <= 0)
                feasibleIndices.Add(i);
            else
                infeasibleIndices.Add(i);
        }

        // First, we calculate the domination rank for feasible trials.
        var feasibleLoss = feasibleIndices.Select(i => lossValues[i]).ToArray();
        var feasibleRanks = CalculateNondominationRank(feasibleLoss, below);
        for (int i = 0; i < feasibleIndices.Count; i++)
            ranks[feasibleIndices[i]] = feasibleRanks[i];
        below -= feasibleIndices.Count;

        // Second, we calculate the domination rank for infeasible trials.
        int topRankInfeasible = feasibleRanks.Length == 0 ? 0 : feasibleRanks.Max() + 1;
        var infeasiblePenalty = infeasibleIndices.Select(i => new[] { penalty[i] }).ToArray();
        var infeasibleRanks = CalculateNondominationRank(infeasiblePenalty, below);
        for (int i = 0; i < infeasibleIndices.Count; i++)
            ranks[infeasibleIndices[i]] = topRankInfeasible + infeasibleRanks[i];

        System.Diagnostics.Debug.Assert(ranks.All(r => r != -1), "All the rank must be updated.");
        return ranks;
    }

    /// <summary>Python <c>_is_pareto_front_nd</c>.</summary>
    /// <param name="uniqueLexsortedLossValues">Distinct minimization objective rows sorted lexicographically.</param>
    /// <returns>A mask identifying nondominated input rows.</returns>
    private static bool[] IsParetoFrontNd(double[][] uniqueLexsortedLossValues)
    {
        var onFront = new bool[uniqueLexsortedLossValues.Length];
        IsParetoFrontNd(uniqueLexsortedLossValues, onFront);
        return onFront;
    }

    /// <summary>
    ///     <see cref="IsParetoFrontNd(double[][])" /> over the first rows of a buffer, into a caller's flags: the same
    ///     front, with the indices still in play compacted in place instead of copied into a new list per front.
    /// </summary>
    /// <param name="uniqueLexsortedLossValues">Unique rows in lexicographic order; every row has the same length.</param>
    /// <param name="onFront">Receives one flag per row (cleared first); at least as long as the rows.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="onFront" /> is shorter than the rows.</exception>
    /// <remarks>
    ///     <b>In place (2026-12-08 perf pass).</b> Python keeps <c>remaining_indices[np.any(...)]</c>: the surviving
    ///     indices in their order. Writing each survivor to the next free slot of the same buffer (the write position
    ///     never passes the read position) keeps that order, so every round tests the same rows against the same
    ///     nondominated row as the list version did; MOTPE peels dozens of fronts per trial, and each round allocated a
    ///     list.
    /// </remarks>
    private static void IsParetoFrontNd(ReadOnlySpan<double[]> uniqueLexsortedLossValues, Span<bool> onFront)
    {
        // As column 0 is sorted, we do not need it to judge dominance.
        int nTrials = uniqueLexsortedLossValues.Length;
        int nObjectives = nTrials == 0 ? 0 : uniqueLexsortedLossValues[0].Length;
        onFront.Slice(0, nTrials).Clear();
        int[] remainingIndices = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(nTrials, 1));
        try
        {
            for (int i = 0; i < nTrials; i++)
                remainingIndices[i] = i;
            int remainingCount = nTrials;

            while (remainingCount > 0)
            {
                // NOTE: trials[j] cannot dominate trials[i] for i < j because of lexsort.
                // Therefore, remaining_indices[0] is always non-dominated.
                int newNondominatedIndex = remainingIndices[0];
                onFront[newNondominatedIndex] = true;
                var nondominated = uniqueLexsortedLossValues[newNondominatedIndex];

                int kept = 0;
                for (int r = 0; r < remainingCount; r++)
                {
                    int idx = remainingIndices[r];
                    // np.any(loss_values[idx, 1:] < nondominated[1:]).
                    bool anyLess = false;
                    double[] row = uniqueLexsortedLossValues[idx];
                    for (int k = 1; k < nObjectives; k++)
                    {
                        if (row[k] < nondominated[k])
                        {
                            anyLess = true;
                            break;
                        }
                    }
                    if (anyLess)
                        remainingIndices[kept++] = idx;
                }
                remainingCount = kept;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(remainingIndices);
        }
    }

    /// <summary>Python <c>_is_pareto_front_2d</c>.</summary>
    /// <param name="uniqueLexsortedLossValues">Distinct minimization objective rows sorted lexicographically.</param>
    /// <returns>A mask identifying nondominated two-objective rows.</returns>
    private static bool[] IsParetoFront2d(double[][] uniqueLexsortedLossValues)
    {
        var onFront = new bool[uniqueLexsortedLossValues.Length];
        IsParetoFront2d(uniqueLexsortedLossValues, onFront);
        return onFront;
    }

    /// <summary>
    ///     <see cref="IsParetoFront2d(double[][])" /> over the first rows of a buffer, into a caller's flags (2026-12-08
    ///     perf pass: the front peeling reuses one flag buffer instead of a new array per front); the same scan.
    /// </summary>
    /// <param name="uniqueLexsortedLossValues">Unique two-objective rows in lexicographic order.</param>
    /// <param name="onFront">Receives one flag per row; at least as long as the rows.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="onFront" /> is shorter than the rows.</exception>
    private static void IsParetoFront2d(ReadOnlySpan<double[]> uniqueLexsortedLossValues, Span<bool> onFront)
    {
        int nTrials = uniqueLexsortedLossValues.Length;
        if (nTrials == 0)
            return;
        onFront[0] = true;
        double cummin = uniqueLexsortedLossValues[0][1];
        for (int i = 1; i < nTrials; i++)
        {
            double value1 = uniqueLexsortedLossValues[i][1];
            onFront[i] = value1 < cummin;  // True if cummin value1 is new minimum.
            cummin = Math.Min(cummin, value1);
        }
    }

    /// <summary>Python <c>_is_pareto_front_for_unique_sorted</c>.</summary>
    /// <param name="uniqueLexsortedLossValues">Distinct minimization objective rows sorted lexicographically.</param>
    /// <returns>A mask identifying nondominated rows in the supplied sorted sequence.</returns>
    private static bool[] IsParetoFrontForUniqueSorted(double[][] uniqueLexsortedLossValues)
    {
        int nObjectives = uniqueLexsortedLossValues.Length == 0 ? 0 : uniqueLexsortedLossValues[0].Length;
        if (nObjectives == 1)
        {
            var onFront = new bool[uniqueLexsortedLossValues.Length];
            if (onFront.Length > 0)
                onFront[0] = true;  // Only the first element is Pareto optimal.
            return onFront;
        }
        if (nObjectives == 2)
            return IsParetoFront2d(uniqueLexsortedLossValues);
        return IsParetoFrontNd(uniqueLexsortedLossValues);
    }

    /// <summary>
    ///     <see cref="IsParetoFrontForUniqueSorted(double[][])" /> over the first rows of a buffer, into a caller's flags:
    ///     the same dispatch on the objective count and the same fronts, without a flag array per call.
    /// </summary>
    /// <param name="uniqueLexsortedLossValues">Unique rows in lexicographic order; every row has the same length.</param>
    /// <param name="onFront">Receives one flag per row; at least as long as the rows.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="onFront" /> is shorter than the rows.</exception>
    private static void IsParetoFrontForUniqueSorted(ReadOnlySpan<double[]> uniqueLexsortedLossValues, Span<bool> onFront)
    {
        int nObjectives = uniqueLexsortedLossValues.Length == 0 ? 0 : uniqueLexsortedLossValues[0].Length;
        if (nObjectives == 1)
        {
            onFront.Slice(0, uniqueLexsortedLossValues.Length).Clear();
            if (uniqueLexsortedLossValues.Length > 0)
                onFront[0] = true;  // Only the first element is Pareto optimal.
            return;
        }
        if (nObjectives == 2)
        {
            IsParetoFront2d(uniqueLexsortedLossValues, onFront);
            return;
        }
        IsParetoFrontNd(uniqueLexsortedLossValues, onFront);
    }

    /// <summary>Python <c>_is_pareto_front(loss_values, assume_unique_lexsorted)</c>.</summary>
    /// <param name="lossValues">Objective rows converted to minimization, one solution per row.</param>
    /// <param name="assumeUniqueLexsorted">Whether duplicate removal and lexicographic sorting have already been performed.</param>
    /// <returns>A mask identifying the nondominated input rows.</returns>
    internal static bool[] IsParetoFront(double[][] lossValues, bool assumeUniqueLexsorted)
    {
        if (assumeUniqueLexsorted)
            return IsParetoFrontForUniqueSorted(lossValues);

        var (uniqueRows, orderInv) = UniqueRows(lossValues);
        var onFrontUnique = IsParetoFrontForUniqueSorted(uniqueRows);
        var onFront = new bool[lossValues.Length];
        for (int i = 0; i < lossValues.Length; i++)
            onFront[i] = onFrontUnique[orderInv[i]];
        return onFront;
    }

    /// <summary>Python <c>_calculate_nondomination_rank</c>.</summary>
    /// <param name="lossValues">Objective rows converted to minimization, one solution per row.</param>
    /// <param name="nBelow">The number of trials to assign to the preferred group or to cover by Pareto ranks.</param>
    /// <returns>The zero-based rank of each objective row; ranking may stop after the requested coverage.</returns>
    internal static int[] CalculateNondominationRank(double[][] lossValues, int? nBelow = null)
    {
        if (lossValues.Length == 0 || (nBelow is not null && nBelow <= 0))
            return new int[lossValues.Length];

        int nObjectives = lossValues[0].Length;
        if (nObjectives == 1)
        {
            // np.unique(loss_values[:, 0], return_inverse=True): rank = index into sorted uniques.
            var uniqueSorted = lossValues.Select(r => r[0]).Distinct().OrderBy(v => v).ToArray();
            var ranks1 = new int[lossValues.Length];
            for (int i = 0; i < lossValues.Length; i++)
                ranks1[i] = Array.BinarySearch(uniqueSorted, lossValues[i][0]);
            return ranks1;
        }

        // It ensures that trials[j] will not dominate trials[i] for i < j (np.unique lexsorts).
        var (uniqueRows, orderInv) = UniqueRows(lossValues);
        int nUnique = uniqueRows.Length;
        int below = Math.Min(nBelow ?? nUnique, nUnique);
        Span<int> ranks = nUnique <= 256 ? stackalloc int[nUnique] : new int[nUnique];
        if (nObjectives == 2 && TryRank2d(uniqueRows, ranks, below))
        {
            // Expand equal rows only after applying the cutoff to the unique rows.
            for (int i = 0; i < orderInv.Length; i++)
                orderInv[i] = ranks[orderInv[i]];
            return orderInv;
        }
        int rank = 0;
        // The rows not yet ranked, in their lexsorted order, with their indices into the unique rows. Python takes
        // indices[~on_front] and loss_values[~on_front] after every front; since the 2026-12-08 perf pass the survivors
        // are compacted in place instead (each written to the next free slot, so their order is kept and every front
        // tests the same rows in the same order), and one flag buffer serves every front: MOTPE ranks its trials on every
        // sample, and the arrays and lists per front were a tenth of a large MOTPE study's allocation. uniqueRows is this
        // call's own array (UniqueRows builds it), so overwriting its slots changes nothing anyone else holds.
        Span<int> indices = nUnique <= 256 ? stackalloc int[nUnique] : new int[nUnique];
        for (int i = 0; i < nUnique; i++)
            indices[i] = i;
        double[][] remaining = uniqueRows;
        int remainingCount = nUnique;
        bool[] onFront = System.Buffers.ArrayPool<bool>.Shared.Rent(Math.Max(nUnique, 1));
        try
        {
            while (nUnique - remainingCount < below)
            {
                IsParetoFrontForUniqueSorted(remaining.AsSpan(0, remainingCount), onFront);
                int kept = 0;
                for (int i = 0; i < remainingCount; i++)
                {
                    if (onFront[i])
                        ranks[indices[i]] = rank;
                    else
                    {
                        indices[kept] = indices[i];
                        remaining[kept] = remaining[i];
                        kept++;
                    }
                }
                remainingCount = kept;
                rank += 1;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<bool>.Shared.Return(onFront);
        }

        // Rank worse than the top n_below is defined as the worst rank.
        for (int i = 0; i < remainingCount; i++)
            ranks[indices[i]] = rank;

        for (int i = 0; i < orderInv.Length; i++)
            orderInv[i] = ranks[orderInv[i]];
        return orderInv;
    }

    /// <summary>
    ///     Rank two-objective rows in lexicographic order. Peeling one front at a time
    ///     accepts a row exactly when its second coordinate is a new strict minimum for
    ///     that front. These minima are nondecreasing by rank, so one upper-bound search
    ///     finds the first front that would accept each row.
    /// </summary>
    /// <param name="rows">Unique two-objective rows in lexicographic order.</param>
    /// <param name="ranks">
    ///     Destination for one zero-based rank per row. Discard partial output if the method returns false.
    /// </param>
    /// <param name="below">
    ///     Number of points to cover with complete fronts before collapsing all remaining ranks.
    /// </param>
    /// <returns>
    ///     False when a NaN in the second coordinate requires the general ranking algorithm, otherwise true.
    /// </returns>
    private static bool TryRank2d(double[][] rows, Span<int> ranks, int below)
    {
        int n = rows.Length;
        Span<double> minima = n <= 256 ? stackalloc double[n] : new double[n];
        int fronts = 0;
        for (int i = 0; i < n; i++)
        {
            double y = rows[i][1];
            if (double.IsNaN(y))
                return false; // Preserve the original Math.Min chain for unordered values.
            int lo = 0, hi = fronts;
            while (lo < hi)
            {
                int mid = lo + (hi - lo) / 2;
                if (y < minima[mid])
                    hi = mid;
                else
                    lo = mid + 1;
            }
            if (lo == fronts)
                fronts++;
            minima[lo] = y;
            ranks[i] = lo;
        }

        if (below < n)
        {
            // Optuna finishes the front containing the cutoff and collapses all later
            // fronts to the next rank. Duplicates still count just once at this point.
            Span<int> counts = fronts <= 256 ? stackalloc int[fronts] : new int[fronts];
            counts.Clear();
            foreach (int rank in ranks)
                counts[rank]++;
            int cutoff = 0;
            while (below > 0)
                below -= counts[cutoff++];
            for (int i = 0; i < n; i++)
                ranks[i] = Math.Min(ranks[i], cutoff);
        }
        return true;
    }

    /// <summary>Python <c>_dominates(trial0, trial1, directions)</c>.</summary>
    /// <param name="trial0">The trial being tested as a possible dominator.</param>
    /// <param name="trial1">The trial being tested as a possible dominated trial.</param>
    /// <param name="directions">The optimization direction of each objective, in objective-column order.</param>
    /// <returns>True when the first trial is no worse in every objective and better in at least one, under the trial-state rules.</returns>
    /// <exception cref="NumSharp.ValueError">The compared trials or supplied directions have different objective counts.</exception>
    internal static bool Dominates(FrozenTrial trial0, FrozenTrial trial1, IReadOnlyList<StudyDirection> directions)
    {
        var values0 = trial0.Values;
        var values1 = trial1.Values;

        if (trial0.State != TrialState.Complete)
            return false;

        if (trial1.State != TrialState.Complete)
            return true;

        System.Diagnostics.Debug.Assert(values0 is not null);
        System.Diagnostics.Debug.Assert(values1 is not null);

        if (values0!.Count != values1!.Count)
            throw new ValueError("Trials with different numbers of objectives cannot be compared.");

        if (values0.Count != directions.Count)
            throw new ValueError("The number of the values and the number of the objectives are mismatched.");

        // Python builds the two normalized lists, compares them, then takes all(v0 <= v1). The same tests run element by
        // element on the normalized values, with no list, iterator or closure (2026-12-07 perf pass: NSGA-II's parent
        // tournament calls this twice per trial). Equality is double.Equals, what SequenceEqual's default comparer used
        // (NaN equals NaN, 0.0 equals -0.0), so the answer is the one the arrays gave.
        int count = values0.Count;
        bool equal = true;
        for (int i = 0; i < count; i++)
        {
            if (!NormalizeValue(values0[i], directions[i]).Equals(NormalizeValue(values1[i], directions[i])))
            {
                equal = false;
                break;
            }
        }
        if (equal)
            return false;

        for (int i = 0; i < count; i++)
        {
            if (!(NormalizeValue(values0[i], directions[i]) <= NormalizeValue(values1[i], directions[i])))
                return false;
        }
        return true;
    }

    /// <summary>Python <c>_normalize_value</c>.</summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <param name="direction">The direction used to convert this objective to minimization.</param>
    /// <returns>The minimization-oriented value; missing values map to positive infinity.</returns>
    internal static double NormalizeValue(double? value, StudyDirection direction)
    {
        if (value is null)
            return double.PositiveInfinity;
        return direction == StudyDirection.Maximize ? -value.Value : value.Value;
    }

    /// <summary>
    ///     NumPy <c>np.unique(a, axis=0, return_inverse=True)</c>: rows sorted lexicographically
    ///     (leading column first), deduplicated, plus the inverse mapping original-row → unique-row.
    /// </summary>
    /// <param name="rows">The matrix rows to select or process.</param>
    /// <returns>Lexicographically sorted distinct rows and indices mapping each input row back to its distinct row.</returns>
    internal static (double[][] UniqueRows, int[] OrderInverse) UniqueRows(double[][] rows)
    {
        int n = rows.Length;
        var order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (a, b) => CompareRows(rows[a], rows[b]));

        // Preserve the exact sort and its representative for ties, including signed
        // zeros. A full set of unique rows needs no list growth or final copy.
        var uniqueRows = new double[n][];
        int distinct = 0;
        var orderInv = new int[n];
        for (int i = 0; i < n; i++)
        {
            int rowIdx = order[i];
            if (distinct == 0 || CompareRows(uniqueRows[distinct - 1], rows[rowIdx]) != 0)
                uniqueRows[distinct++] = rows[rowIdx];
            orderInv[rowIdx] = distinct - 1;
        }
        if (distinct != n)
            Array.Resize(ref uniqueRows, distinct);
        return (uniqueRows, orderInv);
    }

    /// <summary>
    ///     NumPy <c>np.unique(a, axis=0, return_index=True)</c>: rows sorted lexicographically and
    ///     deduplicated, plus the index of the FIRST occurrence (smallest original index) of each
    ///     unique row.
    /// </summary>
    /// <param name="rows">The matrix rows to select or process.</param>
    /// <returns>Lexicographically sorted distinct rows and each row's first original index.</returns>
    internal static (double[][] UniqueRows, int[] FirstIndices) UniqueRowsFirstIndex(double[][] rows)
    {
        int n = rows.Length;
        var order = Enumerable.Range(0, n).ToArray();
        // Tie-break equal rows by original index so the first occurrence is the smallest index.
        Array.Sort(order, (a, b) =>
        {
            int c = CompareRows(rows[a], rows[b]);
            return c != 0 ? c : a.CompareTo(b);
        });

        var uniqueRows = new List<double[]>();
        var firstIndices = new List<int>();
        for (int i = 0; i < n; i++)
        {
            int rowIdx = order[i];
            if (uniqueRows.Count == 0 || CompareRows(uniqueRows[^1], rows[rowIdx]) != 0)
            {
                uniqueRows.Add(rows[rowIdx]);
                firstIndices.Add(rowIdx);
            }
        }
        return (uniqueRows.ToArray(), firstIndices.ToArray());
    }

    /// <summary>Returns the sign of the first unequal coordinate comparison, or zero for equal rows.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <param name="b">The second numerical operand; its dimensions must agree with the first operand.</param>
    /// <returns>The sign of the first unequal coordinate comparison, or zero for equal rows.</returns>
    private static int CompareRows(double[] a, double[] b)
    {
        for (int i = 0; i < a.Length; i++)
        {
            // Plain comparisons (not CompareTo) so that -0.0 == 0.0, matching NumPy's sort.
            if (a[i] < b[i])
                return -1;
            if (a[i] > b[i])
                return 1;
        }
        return 0;
    }
}
