using System;
using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.SmsEmoa;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     Unit tests for <see cref="SmsEmoaSurvival" /> — SMS-EMOA's environmental survival (least
///     hypervolume contribution in the worst nondomination front, pymoo's
///     <c>LeastHypervolumeContributionSurvival</c>). These pin the survival rule in objective space,
///     independent of the sampler wiring: worse fronts go first, and within the one overflowing front
///     the least-exclusive-hypervolume individual is dropped.
/// </summary>
[TestClass]
public class SmsEmoaSurvivalTests
{
    [TestMethod]
    public void TwoObjectives_EveryPartialRankMatchesRepeatedFrontRemoval()
    {
        var rng = new Random(421);
        double[] coordinates = { double.NegativeInfinity, -2, -1, -0.0, 0.0, 1, 2, 3, double.PositiveInfinity };
        for (int sample = 0; sample < 12; sample++)
        {
            var rows = Enumerable.Range(0, 50).Select(_ => new[]
            {
                coordinates[rng.Next(coordinates.Length)], coordinates[rng.Next(coordinates.Length)]
            }).ToArray();
            if (sample == 0)
                rows[4][1] = double.NaN;
            var (unique, inverse) = MultiObjective.UniqueRows(rows);
            var remaining = Enumerable.Range(0, unique.Length).ToList();
            var ranks = new int[unique.Length];
            int rank = 0;
            for (int below = 1; below <= rows.Length; below++)
            {
                if (remaining.Count > 0 && unique.Length - remaining.Count < below)
                {
                    var front = MultiObjective.IsParetoFront(remaining.Select(i => unique[i]).ToArray(),
                        assumeUniqueLexsorted: true);
                    for (int i = front.Length - 1; i >= 0; i--)
                        if (front[i])
                            remaining.RemoveAt(i);
                    rank++;
                    foreach (int i in remaining)
                        ranks[i] = rank;
                }
                var expected = inverse.Select(i => ranks[i]).ToArray();
                MultiObjective.FastNonDominationRank(rows, nBelow: below).Should().Equal(expected);
            }
        }
    }

    [TestMethod]
    public void ShuffledFront_TrimPreservesGeneralHypervolumeAndOriginalTieOrder()
    {
        // Equal spacing makes the interior contributions tie analytically. The
        // actual winner depends on the rounded volume for each omitted point.
        var rng = new Random(10);
        foreach (int count in new[] { 5, 17, 33 })
        {
            var rows = Enumerable.Range(0, count).OrderBy(_ => rng.Next())
                .Select(i => new[] { (double)i / count, 1.0 - (double)i / count }).ToArray();
            double[] reference = { 11.0, 11.0 };
            var current = Enumerable.Range(0, count).ToList();
            while (current.Count > 2)
            {
                double all = Hypervolume.ComputeHypervolume(current.Select(i => rows[i]).ToArray(), reference);
                int worst = current.OrderBy(skip => all - Hypervolume.ComputeHypervolume(
                    current.Where(i => i != skip).Select(i => rows[i]).ToArray(), reference)).First();
                current.Remove(worst);
                if (current.Count == 2 || current.Count == count - 1)
                    SmsEmoaSurvival.Select(rows, current.Count, new[] { 0.0, 0.0 }, new[] { 1.0, 1.0 })
                        .Should().Equal(current);
            }
        }
    }

    [TestMethod]
    public void Survival_RemovesLeastHypervolumeContributor_InSingleFront()
    {
        // Four mutually nondominated points. P3 sits right beside P2, so its exclusive hypervolume
        // contribution is by far the smallest and it is the one removed (μ+1 → μ).
        var loss = new[]
        {
            new[] { 0.0, 5.0 },    // 0 — extreme (min f1)
            new[] { 5.0, 0.0 },    // 1 — extreme (min f2)
            new[] { 2.0, 2.0 },    // 2 — genuine middle point
            new[] { 2.01, 1.99 },  // 3 — near-duplicate of 2, least contribution
        };

        var survivors = SmsEmoaSurvival.Select(
            loss, nSurvive: 3, ideal: new[] { 0.0, 0.0 }, nadir: new[] { 5.0, 5.0 });

        survivors.Should().BeEquivalentTo(new[] { 0, 1, 2 });
    }

    [TestMethod]
    public void Survival_DropsWorstFrontsFirst()
    {
        // Fronts: {0} dominates all; {1} dominates {2,3}; {2,3} last. n_survive=2 keeps the two best
        // fronts whole — no hypervolume needed since the second front fits exactly.
        var loss = new[]
        {
            new[] { 0.0, 0.0 },   // 0 — front 0
            new[] { 1.0, 1.0 },   // 1 — front 1
            new[] { 1.0, 2.0 },   // 2 — front 2
            new[] { 2.0, 1.0 },   // 3 — front 2
        };

        var survivors = SmsEmoaSurvival.Select(
            loss, nSurvive: 2, ideal: new[] { 0.0, 0.0 }, nadir: new[] { 2.0, 2.0 });

        survivors.Should().BeEquivalentTo(new[] { 0, 1 });
    }

    [TestMethod]
    public void Survival_RemovesADuplicatePoint()
    {
        // A duplicate has zero exclusive contribution, so exactly one copy is dropped while the spread
        // endpoints survive.
        var loss = new[]
        {
            new[] { 0.0, 2.0 },   // 0
            new[] { 1.0, 1.0 },   // 1
            new[] { 2.0, 0.0 },   // 2
            new[] { 1.0, 1.0 },   // 3 — duplicate of 1
        };

        var survivors = SmsEmoaSurvival.Select(
            loss, nSurvive: 3, ideal: new[] { 0.0, 0.0 }, nadir: new[] { 2.0, 2.0 });

        survivors.Should().HaveCount(3);
        survivors.Should().Contain(0).And.Contain(2);
        (System.Array.IndexOf(survivors, 1) >= 0 ^ System.Array.IndexOf(survivors, 3) >= 0)
            .Should().BeTrue("exactly one of the duplicate pair survives");
    }

    [TestMethod]
    public void Survival_TrivialBounds()
    {
        var loss = new[] { new[] { 0.0, 1.0 }, new[] { 1.0, 0.0 } };
        SmsEmoaSurvival.Select(loss, 5, new[] { 0.0, 0.0 }, new[] { 1.0, 1.0 })
            .Should().BeEquivalentTo(new[] { 0, 1 }, "n_survive ≥ n keeps everyone");
        SmsEmoaSurvival.Select(loss, 0, new[] { 0.0, 0.0 }, new[] { 1.0, 1.0 })
            .Should().BeEmpty("n_survive 0 keeps no one");
    }
}
