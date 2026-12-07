using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     Plan 15 (docs/plans/15-performance-pass-3.md), step F: TPE's single-objective split sorts (value, position) structs
///     instead of LINQ's stable <c>OrderBy</c>, builds both sides at their final sizes, sorts them by number on primitive
///     keys, and scores a trial without constraints without building its constraints dictionary. The split must be the
///     same lists in the same order; each test compares it with the replaced code, written out here.
/// </summary>
[TestClass]
public class TpeTrialSplitSortTests
{
    /// <summary>
    ///     Shuffled histories whose values come from a small pool, so ties are everywhere, with both zeros, both
    ///     infinities and NaN in the pool: for both directions and every size of the preferred group, the split equals the
    ///     LINQ stable sort, cut in two and sorted by number, trial for trial.
    /// </summary>
    /// <param name="seed">Seeds the history.</param>
    [TestMethod]
    [DataRow(1)]
    [DataRow(2)]
    [DataRow(3)]
    public void SingleObjectiveSplit_MatchesTheLinqStableSort_TrialForTrial(int seed)
    {
        var rng = new Random(seed);
        double[] pool = { -1.0, -0.0, 0.0, 0.5, 2.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN, 1e-300 };
        int n = 60;
        var numbers = Enumerable.Range(0, n).OrderBy(_ => rng.Next()).ToArray();
        var trials = new List<FrozenTrial>(n);
        foreach (int number in numbers)
            trials.Add(Trial(number, pool[rng.Next(pool.Length)]));

        foreach (StudyDirection direction in new[] { StudyDirection.Minimize, StudyDirection.Maximize })
        {
            Study study = Optuna.CreateStudy(direction: direction);
            for (int nBelow = 0; nBelow <= n; nBelow += 7)
            {
                var (below, above) = TpeTrialSplit.SplitTrials(study, trials, nBelow);
                var (expectedBelow, expectedAbove) = ReplacedSplit(trials, direction, nBelow);
                below.Select(t => t.Number).Should().Equal(expectedBelow.Select(t => t.Number), $"{direction}, n_below={nBelow}");
                above.Select(t => t.Number).Should().Equal(expectedAbove.Select(t => t.Number), $"{direction}, n_below={nBelow}");
            }
        }
    }

    /// <summary>
    ///     The 2026-12-07 selection path (a preferred group of at most 64 trials, picked in one pass without sorting the
    ///     history) and the sorting path above it give the replaced code's split, trial for trial: on a history read in
    ///     trial-number order, as the sampler reads it, and on a shuffled one, for every group size from 0 to the whole
    ///     history, both directions, with ties, both zeros, both infinities and NaN in the values.
    /// </summary>
    /// <param name="seed">Seeds the history.</param>
    /// <param name="shuffled">Whether the history is shuffled instead of in trial-number order.</param>
    [TestMethod]
    [DataRow(11, false)]
    [DataRow(12, true)]
    [DataRow(13, false)]
    public void SelectionAndSortingPaths_MatchTheReplacedSplit_ForEveryGroupSize(int seed, bool shuffled)
    {
        var rng = new Random(seed);
        double[] pool = { -1.0, -0.0, 0.0, 0.5, 2.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN, 1e-300, 3.25 };
        int n = 150;
        var numbers = Enumerable.Range(0, n).ToArray();
        if (shuffled)
            numbers = numbers.OrderBy(_ => rng.Next()).ToArray();
        var trials = new List<FrozenTrial>(n);
        foreach (int number in numbers)
        {
            // Half the values from the small pool (ties everywhere), half distinct.
            double value = rng.Next(2) == 0 ? pool[rng.Next(pool.Length)] : rng.NextDouble() * 10 - 5;
            trials.Add(Trial(number, value));
        }

        foreach (StudyDirection direction in new[] { StudyDirection.Minimize, StudyDirection.Maximize })
        {
            Study study = Optuna.CreateStudy(direction: direction);
            for (int nBelow = 0; nBelow <= n + 2; nBelow++)
            {
                var (below, above) = TpeTrialSplit.SplitTrials(study, trials, nBelow);
                var (expectedBelow, expectedAbove) = ReplacedSplit(trials, direction, nBelow);
                below.Select(t => t.Number).Should().Equal(expectedBelow.Select(t => t.Number), $"{direction}, n_below={nBelow}");
                above.Select(t => t.Number).Should().Equal(expectedAbove.Select(t => t.Number), $"{direction}, n_below={nBelow}");
            }
        }
    }

    /// <summary>
    ///     The ordinal one-pass constraint test (2026-12-07) answers as the lookup-and-walk does, which a plain
    ///     <see cref="Dictionary{TKey, TValue}" /> with the same entries still takes: the old-format key with and without a
    ///     value, per-constraint keys, and near misses on the length, the case and the separator.
    /// </summary>
    [TestMethod]
    public void HasConstraints_OrdinalPass_AnswersAsTheLookupAndWalk()
    {
        var cases = new List<(string Key, object? Value)[]>
        {
            System.Array.Empty<(string, object?)>(),
            new[] { ("constraints", (object?)null) },
            new[] { ("constraints", (object?)new List<object?> { 1.0 }) },
            new[] { ("constraints", (object?)new List<object?>()) },
            new[] { ("constraints:c", (object?)2.0) },
            new[] { ("constraints:", (object?)null) },
            new[] { ("constraint", (object?)1.0), ("constraintsX", (object?)1.0), ("Constraints", (object?)1.0) },
            new[] { ("tpe:relative_params:0", (object?)"{}"), ("constraints", (object?)null), ("constraints:z", (object?)null) },
            new[] { ("a", (object?)1), ("constraints_", (object?)1), ("constraints;c", (object?)1) },
        };
        foreach (var entries in cases)
        {
            var ordered = new OrderedDict<string, object?>();
            var plain = new Dictionary<string, object?>();
            foreach (var (key, value) in entries)
            {
                ordered[key] = value;
                plain[key] = value;
            }
            string description = string.Join(", ", entries.Select(e => $"{e.Key}={e.Value ?? "null"}"));
            ConstrainedOptimization.HasConstraints(ordered).Should().Be(
                ConstrainedOptimization.HasConstraints(plain), description);
        }

        // The answers themselves, so both paths cannot agree on a wrong one.
        ConstrainedOptimization.HasConstraints(new OrderedDict<string, object?> { ["constraints"] = null }).Should().BeFalse();
        ConstrainedOptimization.HasConstraints(new OrderedDict<string, object?> { ["constraints"] = new List<object?>() }).Should().BeTrue();
        ConstrainedOptimization.HasConstraints(new OrderedDict<string, object?> { ["constraints:"] = null }).Should().BeTrue();
        ConstrainedOptimization.HasConstraints(new OrderedDict<string, object?> { ["constraintsX"] = 1.0 }).Should().BeFalse();

        // The one-pass path is the one a trial's own attributes take: a dictionary built without a comparer is ordinal.
        var comparer = new OrderedDict<string, object?>().Comparer;
        (ReferenceEquals(comparer, EqualityComparer<string>.Default) || ReferenceEquals(comparer, StringComparer.Ordinal))
            .Should().BeTrue("the ordinal one-pass test is reached only through one of these two comparers");
    }

    /// <summary>
    ///     A trial with a constraint, in the per-key format or the old list format, still scores as infeasible and goes
    ///     above; the fast path only skips trials that record no constraint at all.
    /// </summary>
    [TestMethod]
    public void InfeasibleTrials_StillScoreThroughTheirConstraints()
    {
        Study study = Optuna.CreateStudy();
        var trials = new List<FrozenTrial>
        {
            Trial(0, 1.0),
            Trial(1, 0.5, new OrderedDict<string, object?> { ["constraints:c"] = 2.0 }),
            Trial(2, 0.25, new OrderedDict<string, object?> { ["constraints"] = new List<object?> { 3.0, -1.0 } }),
            Trial(3, 2.0, new OrderedDict<string, object?> { ["constraints:c"] = -1.0 }),
        };

        var (below, above) = TpeTrialSplit.SplitTrials(study, trials, 2);

        // The feasible trials 0 and 3 are the preferred two (values 1.0 and 2.0); 1 and 2 violate a constraint.
        below.Select(t => t.Number).Should().Equal(0, 3);
        above.Select(t => t.Number).Should().Equal(1, 2);
    }

    /// <summary>
    ///     The single-objective split before plan 15, for complete trials: LINQ's stable sort by value (descending for a
    ///     maximized objective), the first <paramref name="nBelow" /> below and the rest above, each sorted by number.
    /// </summary>
    /// <param name="trials">The complete trials.</param>
    /// <param name="direction">The objective's direction.</param>
    /// <param name="nBelow">The size of the preferred group.</param>
    /// <returns>The two sides.</returns>
    private static (List<FrozenTrial> Below, List<FrozenTrial> Above) ReplacedSplit(
        List<FrozenTrial> trials, StudyDirection direction, int nBelow)
    {
        nBelow = Math.Min(nBelow, trials.Count);
        var sorted = direction == StudyDirection.Minimize
            ? trials.OrderBy(t => t.Value!.Value).ToList()
            : trials.OrderByDescending(t => t.Value!.Value).ToList();
        var below = sorted.Take(nBelow).ToList();
        var above = sorted.Skip(nBelow).ToList();
        below.Sort((a, b) => a.Number.CompareTo(b.Number));
        above.Sort((a, b) => a.Number.CompareTo(b.Number));
        return (below, above);
    }

    /// <summary>A complete trial with the given number, value and system attributes.</summary>
    /// <param name="number">The trial number.</param>
    /// <param name="value">The objective value.</param>
    /// <param name="systemAttrs">The system attributes, where constraints are recorded; none when null.</param>
    /// <returns>The trial.</returns>
    private static FrozenTrial Trial(int number, double value, OrderedDict<string, object?>? systemAttrs = null)
    {
        var parameters = new OrderedDict<string, object?>();
        var distributions = new OrderedDict<string, BaseDistribution>();
        var userAttrs = new OrderedDict<string, object?>();
        var intermediateValues = new OrderedDict<long, double>();
        return new FrozenTrial(number, TrialState.Complete, value, DateTime.UnixEpoch, DateTime.UnixEpoch, parameters,
            distributions, userAttrs, systemAttrs ?? new OrderedDict<string, object?>(), intermediateValues, number);
    }
}
