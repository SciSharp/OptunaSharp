using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.AgeMoea;
using OptunaSharp.Samplers.Differential;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.Samplers.ParticleSwarm;

namespace OptunaSharp.Tests.Samplers;

[TestClass]
public class VectorCandidateTests
{
    private static double[][] PopulationRows(int dim) =>
        Enumerable.Range(0, 6).Select(i => Enumerable.Range(0, dim)
            .Select(j => ((i + 3) * (j + 7) % 37) / 37.0).ToArray()).ToArray();

    private static void SameBits(double expected, double actual) =>
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    [TestMethod]
    public void DifferentialEvolution_PreservesDonorsForcedCoordinateAndFollowingDraws()
    {
        var rng = np.random.RandomState();
        foreach (int dim in new[] { 3, 4, 5, 6, 7, 8, 11, 12, 17, 129 })
        foreach (var strategy in new[] { DeStrategy.Rand1Bin, DeStrategy.Best1Bin })
        foreach (double cr in new[] { 0.0, 0.47, 1.0 })
        {
            rng.seed(71);
            var x = PopulationRows(dim);
            var de = new De(x, new double[] { 0, 1, 2, 3, 4, 5 }, cr: cr, strategy: strategy, seed: 71);
            for (int target = 0; target < x.Length; target++)
            {
                var used = new HashSet<int> { target };
                int Draw()
                {
                    int index;
                    do index = (int)NumPyDraws.RandInt(rng, 0, x.Length);
                    while (!used.Add(index));
                    return index;
                }
                int basis = strategy == DeStrategy.Best1Bin ? 0 : Draw();
                used.Add(basis);
                int plus = Draw(), minus = Draw();
                int forced = (int)NumPyDraws.RandInt(rng, 0, dim);
                double[] mask = NumPyDraws.Rand(rng, dim);
                double[] child = de.AskCandidate(target);
                for (int j = 0; j < dim; j++)
                {
                    double mutant = x[basis][j] + 0.8 * (x[plus][j] - x[minus][j]);
                    SameBits(j == forced || mask[j] < cr ? mutant : x[target][j], child[j]);
                }
            }
        }
    }

    [TestMethod]
    public void SwarmAndCrossover_MatchScalarUpdatesAndDrawOrder()
    {
        var rng = np.random.RandomState();
        var reference = np.random.RandomState();
        foreach (int dim in new[] { 3, 4, 5, 6, 7, 8, 11, 12, 17, 129 })
        {
            var x = PopulationRows(dim);
            var pso = new Pso(x, new double[] { 0, 1, 2, 3, 4, 5 }, seed: 71);
            reference.seed(71);
            for (int i = 1; i < x.Length; i++)
            {
                NumPyDraws.Rand(reference, dim); // personal best equals the initial position
                var social = NumPyDraws.Rand(reference, dim);
                var actual = pso.AskCandidate(i);
                for (int j = 0; j < dim; j++)
                {
                    double v = 1.49445 * social[j] * (x[0][j] - x[i][j]);
                    SameBits(x[i][j] + Math.Clamp(v, -0.2, 0.2), actual[j]);
                }
            }

            rng.seed(33);
            reference.seed(33);
            var child = new double[dim];
            foreach (double p in new[] { 0.0, 0.4, 1.0 })
            {
                new UniformCrossover(p).Combine(x[0], x[1], rng, child);
                var draws = NumPyDraws.Rand(reference, dim);
                for (int j = 0; j < dim; j++) SameBits(x[draws[j] >= p ? 1 : 0][j], child[j]);
            }
        }
    }

    [TestMethod]
    public void UniformCrossover_OverlappingLastBlockUsesOriginalDraws()
    {
        double nan = BitConverter.Int64BitsToDouble(0x7ff8000000001234L);
        double[] draws = { 0.5, Math.BitDecrement(0.5), double.NaN, 0.8 };
        for (int n = 0; n <= 33; n++)
        {
            var first = new double[n];
            var second = new double[n];
            var buffer = new double[n + 2];
            buffer[0] = 42;
            buffer[^1] = -42;
            var child = buffer.AsSpan(1, n);
            for (int j = 0; j < n; j++)
            {
                // Reusing an already written value as a draw flips the selection.
                first[j] = j % 2 == 0 ? 1.0 : double.PositiveInfinity;
                second[j] = j % 2 == 0 ? -0.0 : nan;
                child[j] = draws[j % draws.Length];
            }
            UniformCrossover.SelectParents(first, second, child, 0.5, child);
            for (int j = 0; j < n; j++)
                SameBits(draws[j % draws.Length] >= 0.5 ? second[j] : first[j], child[j]);
            SameBits(42, buffer[0]);
            SameBits(-42, buffer[^1]);
        }
    }

    [TestMethod]
    public void UniformCrossover_SeparateOffsetSpansMatchScalarSelection()
    {
        var rng = new Random(7103);
        var first = new double[132];
        var second = new double[132];
        var draws = new double[132];
        for (int i = 0; i < draws.Length; i++)
        {
            first[i] = -rng.NextDouble();
            second[i] = rng.NextDouble();
            draws[i] = i % 5 == 0 ? 0.5 : rng.NextDouble();
        }
        for (int n = 0; n <= 129; n++)
        {
            var output = new double[n + 2];
            output[0] = 42;
            output[^1] = -42;
            UniformCrossover.SelectParents(first.AsSpan(1), second.AsSpan(2), draws.AsSpan(3), 0.5,
                output.AsSpan(1, n));
            for (int j = 0; j < n; j++)
                SameBits(draws[j + 3] >= 0.5 ? second[j + 2] : first[j + 1], output[j + 1]);
            SameBits(42, output[0]);
            SameBits(-42, output[^1]);
        }
    }

    [TestMethod]
    public void UniformCrossover_RejectsShortInputsEvenWithExtraBackingStorage()
    {
        const int n = 9;
        var input = new double[n];
        var child = new double[n];
        for (int shortInput = 0; shortInput < 3; shortInput++)
        {
            // Select the short parent on the scalar path as well.
            double probability = shortInput == 1 ? 0.0 : 1.0;
            var error = Assert.Throws<Exception>(() => UniformCrossover.SelectParents(
                input.AsSpan(0, shortInput == 0 ? n - 1 : n),
                input.AsSpan(0, shortInput == 1 ? n - 1 : n),
                input.AsSpan(0, shortInput == 2 ? n - 1 : n), probability, child));
            Assert.IsTrue(error is ArgumentOutOfRangeException or IndexOutOfRangeException);
        }
    }

    [TestMethod]
    public void SimulatedBinary_MatchesBothFullChildrenAndTheNextDraw()
    {
        var rng = np.random.RandomState();
        var reference = np.random.RandomState();
        var study = Optuna.CreateStudy();
        foreach (int dim in new[] { 1, 3, 4, 5, 8, 9, 17, 257 })
        {
            var x = PopulationRows(dim);
            x[1][0] = x[0][0];
            var bounds = new double[dim, 2];
            for (int j = 0; j < dim; j++) bounds[j, 1] = 1;
            rng.seed(33);
            reference.seed(33);
            foreach (double use in new[] { 0.01, 0.5, 1.0 })
            foreach (double swap in new[] { 0.0, 0.55, 1.0 })
            {
                double[] actual = new SBXCrossover(15, swap, use).Crossover(x, rng, study, bounds);
                var u = NumPyDraws.Rand(reference, dim);
                var left = new double[dim];
                var right = new double[dim];
                for (int j = 0; j < dim; j++)
                {
                    double lo = Math.Min(x[0][j], x[1][j]);
                    double hi = Math.Max(x[0][j], x[1][j]);
                    double diff = Math.Max(hi - lo, 1e-10);
                    double Spread(double beta)
                    {
                        double alpha = 2 - Math.Pow(beta, -16);
                        return Math.Pow(u[j] > 1 / alpha ? 1 / (2 - u[j] * alpha) : u[j] * alpha, 1.0 / 16);
                    }
                    left[j] = 0.5 * ((lo + hi) - Spread(1 + 2 * lo / diff) * diff);
                    right[j] = 0.5 * ((lo + hi) + Spread(1 + 2 * (1 - hi) / diff) * diff);
                }
                var expected = SbxLike.CollapseTwoChildren(left, right, x[0], x[1], reference, use, swap);
                for (int j = 0; j < dim; j++) SameBits(expected[j], actual[j]);
                SameBits(NumPyDraws.Rand(reference), NumPyDraws.Rand(rng));
            }
        }
    }

    [TestMethod]
    public void DuplicateElimination_KeepsTheEuclideanThresholdAndRejectsNaNs()
    {
        foreach (int dim in new[] { 2, 4, 9, 17 })
        foreach (double delta in new[] { 0.0, 1e-16, Math.BitIncrement(1e-16), 1e-15, double.NaN })
        {
            var row = new double[dim];
            row[0] = delta;
            var pop = new Population(new[] { new double[dim], row });
            var filter = new DuplicateElimination();
            Assert.AreEqual(Math.Sqrt(delta * delta) <= 1e-16 ? 1 : 2, filter.Do(pop).Count);
            row[dim - 1] = 1e-16;
            Assert.AreEqual(Math.Sqrt(delta * delta + 1e-16 * 1e-16) <= 1e-16 ? 1 : 2, filter.Do(pop).Count);
        }
    }
}
