using System;
using System.Collections.Generic;
using System.Linq;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Tpe;

namespace OptunaSharp.Tests.Samplers;

/// <summary>Check that screening candidates preserves the winner of a full density evaluation.</summary>
[TestClass]
public class TpeCandidateSelectionTests
{
    [TestMethod]
    public void CandidateBuffer_OverwritesEveryColumnAndRejectsWrongShapes()
    {
        var mixture = new MixtureOfProductDistribution(new[] { 1.0 }, new BatchedDistributions[]
        {
            new BatchedTruncNormDistributions(new[] { 0.0 }, new[] { 1.0 }, -3, 3),
            new BatchedCategoricalDistributions(new double[,] { { 0.3, 0.7 } }),
            new BatchedDiscreteTruncNormDistributions(new[] { 2.0 }, new[] { 1.0 }, 0, 5, 1),
            new BatchedTruncLogNormDistributions(new[] { 0.0 }, new[] { 1.0 }, 0.1, 5)
        });
        var buffer = new double[24, 4];
        var rng = new LazyRandomState(42);
        var reference = new LazyRandomState(42);
        for (int pass = 0; pass < 3; pass++)
        {
            for (int i = 0; i < 24; i++)
                for (int d = 0; d < 4; d++)
                    buffer[i, d] = double.NaN;
            var expected = mixture.Sample(reference, 24);
            var actual = mixture.Sample(rng, 24, buffer);
            Assert.AreSame(buffer, actual);
            for (int i = 0; i < 24; i++)
                for (int d = 0; d < 4; d++)
                    Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i, d]), BitConverter.DoubleToInt64Bits(actual[i, d]));
        }
        Assert.AreEqual(23, mixture.Sample(rng, 23, buffer).GetLength(0));
        Assert.AreEqual(4, mixture.Sample(rng, 24, new double[24, 3]).GetLength(1));
    }

    [TestMethod]
    public void NoCandidates_RetainsTheSamplerError()
    {
        var sampler = new TPESampler(seed: 0, nStartupTrials: 0, nEiCandidates: 0, multivariate: false);
        var trial = Optuna.CreateStudy(sampler: sampler).Ask();
        var error = Assert.ThrowsExactly<NumSharp.ValueError>(() => trial.SuggestFloat("x", -1, 1));
        Assert.AreEqual("The size of `samples` must be positive, but got 0.", error.Message);
    }

    [TestMethod]
    public void Screening_PreservesFirstTieOneBitWinnersAndFirstNaN()
    {
        var rng = new Random(741);
        foreach (int kernels in new[] { 1, 7, 31, 32, 33, 127, 128, 129, 512, 2049 })
        {
            const int count = 24;
            var probabilities = new double[kernels, count];
            var samples = new double[count, 1];
            for (int i = 0; i < count; i++)
            {
                samples[i, 0] = i;
                for (int k = 0; k < kernels; k++)
                    probabilities[k, i] = Math.Exp(-rng.NextDouble() * (i % 3 == 0 ? 700 : 8));
            }
            var mixture = new MixtureOfProductDistribution(Enumerable.Repeat(1.0 / kernels, kernels).ToArray(),
                new BatchedDistributions[] { new BatchedCategoricalDistributions(probabilities) });
            var logs = mixture.LogPdf(samples);
            Assert.AreEqual(0, mixture.BestCandidate(samples, logs));
            for (int winner = 0; winner < count; winner++)
            {
                var below = (double[])logs.Clone();
                below[winner] = Math.BitIncrement(below[winner]);
                Assert.AreEqual(winner, mixture.BestCandidate(samples, below));
            }

            var leading = (double[])logs.Clone();
            leading[0] = double.PositiveInfinity;
            leading[12] = double.NaN;
            leading[19] = double.NaN;
            Assert.AreEqual(12, mixture.BestCandidate(samples, leading));
            // A high incumbent may not suppress a later NaN in the denominator.
            probabilities[kernels - 1, 11] = double.NaN;
            Assert.AreEqual(11, mixture.BestCandidate(samples, leading));
        }
    }

    [TestMethod]
    [DataRow(6, 16)]
    [DataRow(6, 17)]
    [DataRow(7, 18)]
    [DataRow(8, 19)]
    [DataRow(12, 33)]
    [DataRow(100, 129)]
    [DataRow(135, 37)]
    public void ContinuousBounds_RespectFirstTiesOneBitChangesAndInvalidRows(int dimensions, int kernels)
    {
        const int count = 24;
        var rng = new Random(79);
        var samples = new double[count, dimensions];
        var columns = new BatchedDistributions[dimensions];
        for (int d = 0; d < dimensions; d++)
        {
            for (int i = 0; i < count; i++)
                samples[i, d] = rng.NextDouble() * 2 - 1;
            var centers = Enumerable.Range(0, kernels).Select(_ => rng.NextDouble() - 0.5).ToArray();
            var widths = Enumerable.Range(0, kernels).Select(_ => 0.02 + rng.NextDouble()).ToArray();
            centers[^1] = 0;
            widths[^1] = 2;
            columns[d] = new BatchedTruncNormDistributions(centers, widths, -1, 1);
        }
        var weights = Enumerable.Repeat(1.0 / kernels, kernels).ToArray();
        var mixture = new MixtureOfProductDistribution(weights, columns);
        var logs = mixture.LogPdf(samples);
        Assert.AreEqual(0, mixture.BestCandidate(samples, logs));
        for (int i = 0; i < count; i++)
        {
            var below = (double[])logs.Clone();
            below[i] = Math.BitIncrement(below[i]);
            Assert.AreEqual(i, mixture.BestCandidate(samples, below));
        }
        logs[12] = double.NaN;
        Assert.AreEqual(12, mixture.BestCandidate(samples, logs));
        samples[5, 1] = double.NaN;
        Assert.AreEqual(5, mixture.BestCandidate(samples, logs));
        weights[^1] = 0;
        Assert.AreEqual(5, mixture.BestCandidate(samples, logs));
    }

    [TestMethod]
    [DataRow(1, 1)]
    [DataRow(6, 24)]
    [DataRow(7, 24)]
    [DataRow(8, 23)]
    [DataRow(40, 24)]
    public void ContinuousStudy_MatchesExhaustiveSelection(int dimensions, int candidates)
    {
        var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 97, multivariate: true, nEiCandidates: candidates));
        study.Optimize(t =>
        {
            double sum = 0;
            for (int d = 0; d < dimensions; d++)
            {
                double v = t.SuggestFloat($"x{d}", -10, 10);
                sum += v * v;
            }
            return sum;
        }, nTrials: 150);
        AssertExhaustiveSelection(study, seed: 97, candidates);
    }

    [TestMethod]
    public void MixedMultivariateStudy_MatchesExhaustiveSelection()
    {
        var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 3, nStartupTrials: 10, multivariate: true));
        study.Optimize(t =>
        {
            double a = t.SuggestFloat("a", -4, 4);
            double b = t.SuggestFloat("b", -4, 4);
            double lr = t.SuggestFloat("lr", 1e-4, 1.0, log: true);
            double c = t.SuggestFloat("c", 0, 2, step: 0.25);
            double d = t.SuggestFloat("d", -1, 3);
            return a * a + (b - 1) * (b - 1) + Math.Abs(Math.Log10(lr) + 2) + (c - 1.25) * (c - 1.25) + Math.Sin(d);
        }, nTrials: 50);
        AssertExhaustiveSelection(study, seed: 3);
    }

    [TestMethod]
    public void IndependentMultiObjectiveStudy_MatchesExhaustiveSelection()
    {
        var study = Optuna.CreateStudy(
            sampler: new TPESampler(seed: 11, nStartupTrials: 10),
            directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize });
        study.Optimize(t =>
        {
            double a = 0, b = 0;
            for (int i = 0; i < 4; i++)
            {
                double v = t.SuggestFloat($"x{i}", -5, 5);
                a += v * v;
                b += (v - 1.5) * (v - 1.5);
            }
            return new[] { a, b };
        }, nTrials: 40);
        AssertExhaustiveSelection(study, seed: 11);
    }

    // Replay the same draws from each completed prefix, scoring every row of both
    // mixtures. Startup uses a separate random sampler and consumes no TPE draws.
    private static void AssertExhaustiveSelection(Study study, int seed, int candidates = 24)
    {
        const int startup = 10;
        var rng = new LazyRandomState(seed);
        var trials = study.Trials;
        var history = trials.Take(startup).ToList();
        bool multiObjective = study.IsMultiObjective();
        foreach (var current in trials.Skip(startup))
        {
            int nBelow = multiObjective
                ? TpeTrialSplit.DefaultGammaMultiObjective(history.Count)
                : TpeTrialSplit.DefaultGamma(history.Count);
            var (below, above) = TpeTrialSplit.SplitTrials(study, history, nBelow);
            // These studies use independent sampling for multiple objectives and
            // a single ordered search space for one objective.
            if (multiObjective)
            {
                foreach (string name in current.Params.Keys)
                    AssertWinner(current, new[] { name }, below, above, rng, candidates);
            }
            else
            {
                var names = current.Params.Keys.OrderBy(name => name, StringComparer.Ordinal).ToArray();
                AssertWinner(current, names, below, above, rng, candidates);
            }
            history.Add(current);
        }
    }

    private static void AssertWinner(FrozenTrial current, string[] names, List<FrozenTrial> below,
        List<FrozenTrial> above, LazyRandomState rng, int candidates)
    {
        var distributions = names.Select(name => current.Distributions[name]).ToArray();
        var parameters = new ParzenEstimatorParameters(1.0, true, false, TpeTrialSplit.DefaultWeights, true);
        MixtureOfProductDistribution Fit(List<FrozenTrial> trials, double[]? weights = null)
        {
            // ParzenEstimator reserves the final entry of each column for the prior.
            var columns = names.Select((name, j) => trials
                .Select(t => distributions[j].ToInternalRepr(t.Params[name])).Append(0.0).ToArray()).ToArray();
            return new ParzenEstimator(columns, distributions, parameters, weights).MixtureDistribution;
        }

        var lower = Fit(below, current.Values!.Count > 1 ? Enumerable.Repeat(1.0, below.Count).ToArray() : null);
        var samples = lower.Sample(rng, candidates);
        var logBelow = lower.LogPdf(samples);
        var logAbove = Fit(above).LogPdf(samples);
        var scores = logBelow.Zip(logAbove, (l, g) => l - g).ToArray();
        int winner = Array.FindIndex(scores, double.IsNaN);
        if (winner < 0)
            winner = Array.IndexOf(scores, scores.Max());

        for (int j = 0; j < names.Length; j++)
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(samples[winner, j]),
                BitConverter.DoubleToInt64Bits((double)current.Params[names[j]]!),
                $"trial {current.Number}, parameter {names[j]}");
    }
}
