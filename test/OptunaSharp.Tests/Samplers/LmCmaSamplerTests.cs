using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using AwesomeAssertions;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.CmaEs;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     Tests for the paper-identical <see cref="LmCma" /> optimizer and its <see cref="LmCmaSampler" />.
///     LM-CMA (Loshchilov 2015) has no <c>cmaes</c>/Optuna/OptunaHub counterpart, so there is no upstream
///     trajectory to bit-match (unlike <c>CmaEsSamplerTests</c>). These are therefore behavioral gates:
///     convergence, same-seed determinism, and optimizer-state round-trip fidelity.
/// </summary>
[TestClass]
public class LmCmaSamplerTests
{
    [TestMethod]
    [DataRow(2)]
    [DataRow(7)]
    [DataRow(40)]
    public void EmptyDirectionStore_PreservesTheNumSharpStreamAcrossDrawsAndReseeds(int dimensions)
    {
        var optimizer = new LmCma(new double[dimensions], 1.0, seed: 873);
        var rng = NumSharp.np.random.RandomState();
        rng.seed(873);
        for (int k = 0; k < 20; k++)
        {
            if (k == 9) // reseed while the polar generator has a cached draw
            {
                optimizer.ReseedRng(1234);
                rng.seed(1234);
            }
            using var bits = rng.randint(0, 2, new NumSharp.Shape(dimensions), typeof(int));
            using var gaussian = rng.randn(1);
            var expected = bits.ToArray<int>().Select(bit => 2.0 * bit - 1.0).ToArray();
            optimizer.AskCandidate(k % optimizer.PopulationSize).Should().Equal(expected);
        }
    }

    [TestMethod]
    [DataRow(2)]
    [DataRow(3)]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(40)]
    public void StoredDirections_MatchScalarUpdatesBitForBit(int dimensions)
    {
        const int seed = 873;
        var optimizer = new LmCma(new double[dimensions], 0.9, seed, populationSize: 6, nVectors: 3);
        var rng = NumSharp.np.random.RandomState();
        rng.seed(seed);
        double scale = Math.Sqrt(1 - 1.0 / (10.0 * Math.Log(dimensions + 1)));
        double[] weights = { Math.Log(4) - Math.Log(1), Math.Log(4) - Math.Log(2), Math.Log(4) - Math.Log(3) };
        double total = weights[0] + weights[1] + weights[2];

        // Fill and recycle the store. The forward transform always takes the
        // dot with the original draw. The inverse uses the running result.
        for (int generation = 0; generation < 16; generation++)
        {
            var state = optimizer.ToState();
            var solutions = new List<(double[], double)>();
            var mean = new double[dimensions];
            for (int k = 1; k <= 6; k++)
            {
                using var bits = rng.randint(0, 2, new NumSharp.Shape(dimensions), typeof(int));
                using var gaussian = rng.randn(1);
                var z = bits.ToArray<int>().Select(bit => 2.0 * bit - 1).ToArray();
                int count = (int)((k == 1 ? 40.0 : 4.0) * Math.Abs(gaussian.ToArray<double>()[0]));
                var x = (double[])z.Clone();
                for (int pos = Math.Max(0, state.NStored - count); pos < state.NStored; pos++)
                {
                    int slot = state.Jarr[pos];
                    double weight = state.B[slot] * Dot(state.V[slot], z);
                    for (int i = 0; i < dimensions; i++)
                        x[i] = scale * x[i] + weight * state.P[slot][i];
                }
                var actual = optimizer.AskCandidate(k);
                for (int i = 0; i < dimensions; i++)
                {
                    x[i] = state.Mean[i] + state.Sigma * x[i];
                    if (k <= weights.Length) mean[i] += (weights[k - 1] / total) * x[i];
                }
                AssertBits(x, actual);
                solutions.Add((actual, k));
            }
            optimizer.Tell(solutions);
            state = optimizer.ToState();
            AssertBits(mean, state.Mean);
            for (int pos = 0; pos < state.NStored; pos++)
            {
                int slot = state.Jarr[pos];
                var v = (double[])state.P[slot].Clone();
                for (int j = 0; j < pos; j++)
                {
                    int older = state.Jarr[j];
                    double weight = state.D[older] * Dot(state.V[older], v);
                    for (int i = 0; i < dimensions; i++)
                        v[i] = (1.0 / scale) * v[i] - weight * state.V[older][i];
                }
                AssertBits(v, state.V[slot]);
            }
        }

        static double Dot(double[] a, double[] b)
        {
            double sum = 0.0;
            for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
            return sum;
        }

        static void AssertBits(double[] expected, double[] actual)
        {
            for (int i = 0; i < expected.Length; i++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]),
                    $"coordinate {i} of {expected.Length}");
        }
    }

    private static double Sphere(double[] x)
    {
        double s = 0;
        foreach (double v in x) s += v * v;
        return s;
    }

    // Axis-aligned ellipsoid with condition number 1e6 — the covariance-reconstruction stress test.
    private static double Ellipsoid(double[] x)
    {
        int n = x.Length;
        double s = 0;
        for (int i = 0; i < n; i++) s += Math.Pow(10.0, 6.0 * i / (n - 1)) * x[i] * x[i];
        return s;
    }

    // Drive the optimizer as a batch ask/tell object (this path exercises the paper's mirrored sampling).
    private static double Drive(LmCma opt, Func<double[], double> f, int generations)
    {
        double best = double.PositiveInfinity;
        for (int g = 0; g < generations; g++)
        {
            var sols = new List<(double[] X, double Value)>();
            for (int k = 0; k < opt.PopulationSize; k++)
            {
                double[] x = opt.Ask();
                double val = f(x);
                if (val < best) best = val;
                sols.Add((x, val));
            }
            opt.Tell(sols);
        }
        return best;
    }

    private static double[] Filled(int n, double v)
    {
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = v;
        return a;
    }

    // ---- optimizer: convergence -------------------------------------------------------------------

    [TestMethod]
    public void Optimizer_Sphere_Converges()
    {
        double best = Drive(new LmCma(Filled(10, 3.0), sigma: 2.0, seed: 1), Sphere, generations: 300);
        best.Should().BeLessThan(1e-8, "LM-CMA solves the sphere to near machine precision");
    }

    [TestMethod]
    public void Optimizer_IllConditionedEllipsoid_Descends()
    {
        // A broken Cholesky reconstruction would STALL once the easy axes are solved, unable to descend
        // the ill-conditioned valley — plateauing many orders above the start's ~1e7. Reaching < 100 (a
        // ~5-order descent) proves the reconstruction is genuinely learning the conditioning. LM-CMA is
        // deliberately slower than full CMA here (a limited-memory approximation at low n), so the gate is
        // "descends the valley", not "solves to precision".
        double best = Drive(new LmCma(Filled(10, 3.0), sigma: 2.0, seed: 3), Ellipsoid, generations: 2000);
        best.Should().BeLessThan(100.0, "LM-CMA descends the condition-1e6 valley (reconstruction works)");
    }

    // ---- optimizer: determinism & state round-trip ------------------------------------------------

    [TestMethod]
    public void Optimizer_SameSeed_IsReproducible()
    {
        double a = Drive(new LmCma(Filled(8, 2.0), 1.5, seed: 11), Sphere, generations: 50);
        double b = Drive(new LmCma(Filled(8, 2.0), 1.5, seed: 11), Sphere, generations: 50);
        b.Should().Be(a, "same seed ⇒ identical trajectory");
    }

    [TestMethod]
    public void Optimizer_StateRoundTrip_PreservesEverything()
    {
        var opt = new LmCma(Filled(12, 2.0), 1.5, seed: 5);
        Drive(opt, Sphere, generations: 40);   // build up mean/sigma/pc and the direction-vector store

        // Serialize → deserialize exactly as LmCmaSampler stores optimizer state between trials.
        string json = JsonSerializer.Serialize(opt.ToState());
        var restored = LmCma.FromState(JsonSerializer.Deserialize<LmCmaState>(json)!);

        restored.Mean.Should().Equal(opt.Mean);
        restored.Sigma.Should().Be(opt.Sigma);
        restored.Generation.Should().Be(opt.Generation);

        // After an identical reseed, the next candidate must be bit-identical — proving the reconstructed
        // Cholesky store (P/V/b/d/j/l) round-tripped, not just the scalars.
        opt.ReseedRng(999);
        restored.ReseedRng(999);
        restored.AskCandidate(1).Should().Equal(opt.AskCandidate(1));
    }

    // ---- sampler: end-to-end through a Study ------------------------------------------------------

    [TestMethod]
    public void Sampler_MinimizesSphere()
    {
        var study = Optuna.CreateStudy(sampler: new LmCmaSampler(seed: 1, nStartupTrials: 5));
        study.Optimize(t =>
        {
            double s = 0;
            for (int i = 0; i < 10; i++) { double x = t.SuggestFloat($"x{i}", -5, 5); s += x * x; }
            return s;
        }, nTrials: 800);

        study.BestValue.Should().BeLessThan(1e-2, "the sampler drives LM-CMA to a small sphere value");
    }

    [TestMethod]
    public void Sampler_Maximize_Works()
    {
        var study = Optuna.CreateStudy(
            direction: StudyDirection.Maximize, sampler: new LmCmaSampler(seed: 3, nStartupTrials: 5));
        study.Optimize(t =>
        {
            double s = 0;
            for (int i = 0; i < 8; i++) { double x = t.SuggestFloat($"x{i}", -5, 5); s += x * x; }
            return -s;   // optimum 0, approached from below
        }, nTrials: 500);

        study.BestValue.Should().BeGreaterThan(-1e-1, "direction flipping lets LM-CMA maximize -sphere");
    }

    [TestMethod]
    public void Sampler_GenerationAttr_IsAttributedPerTrial()
    {
        var study = Optuna.CreateStudy(sampler: new LmCmaSampler(seed: 42, nStartupTrials: 1));
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", -5, 5);
            double y = t.SuggestFloat("y", -5, 5);
            return x * x + y * y;
        }, nTrials: 20);

        // Trials past the startup phase carry the optimizer's generation stamp.
        study.Trials.Skip(5).Any(tr => tr.SystemAttrs.ContainsKey("lmcma:generation")).Should().BeTrue();
    }

    [TestMethod]
    public void Sampler_SingleDimension_FallsBackToIndependent()
    {
        // LM-CMA needs n > 1; a 1-D relative space must fall back to the independent sampler and still run.
        var study = Optuna.CreateStudy(sampler: new LmCmaSampler(seed: 2, nStartupTrials: 5));
        study.Optimize(t => { double x = t.SuggestFloat("x", -5, 5); return x * x; }, nTrials: 60);

        study.BestValue.Should().BeLessThan(25.0, "the fallback sampler still explores the 1-D space");
    }
}
