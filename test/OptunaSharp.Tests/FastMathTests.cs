using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests;

/// <summary>
///     The opt-in <see cref="FastMath" /> switch (2026-12-08 perf pass): off by default, reproducible when on (the same seed
///     gives the same trials), and off again gives back exactly the default results. Each test puts the switch back as it
///     found it; the class never runs beside other tests, because the switch is process-wide.
/// </summary>
[TestClass]
[DoNotParallelize]
public class FastMathTests
{
    /// <summary>The switch as the test found it.</summary>
    private bool _found;

    /// <summary>Records the switch before a test changes it.</summary>
    [TestInitialize]
    public void Remember() => _found = FastMath.Enabled;

    /// <summary>Puts the switch back.</summary>
    [TestCleanup]
    public void Restore() => FastMath.Enabled = _found;

    /// <summary>Without the environment variable, the switch starts off.</summary>
    /// <exception cref="AssertInconclusiveException">The test process was started with the environment variable set.</exception>
    [TestMethod]
    public void Enabled_IsOffByDefault()
    {
        if (Environment.GetEnvironmentVariable(FastMath.EnvironmentVariable) is not null)
            Assert.Inconclusive($"{FastMath.EnvironmentVariable} is set for this test process.");
        _found.Should().BeFalse();
    }

    /// <summary>
    ///     A seeded MOTPE study (independent sampling, where the log-sum-exp over the kernels is most of a sample) gives the
    ///     same trials twice with fast math on, and the default trials again once it is off.
    /// </summary>
    [TestMethod]
    public void Motpe_FastMathRuns_AreReproducible_AndOffRestoresTheDefault()
    {
        FastMath.Enabled = false;
        List<string> exact = RunMotpe();
        FastMath.Enabled = true;
        List<string> fast1 = RunMotpe();
        List<string> fast2 = RunMotpe();
        FastMath.Enabled = false;
        List<string> exactAgain = RunMotpe();

        fast2.Should().Equal(fast1);
        exactAgain.Should().Equal(exact);
    }

    /// <summary>
    ///     A seeded multivariate TPE study over a mix of plain, log-scale and stepped floats (one log-sum-exp over all of a
    ///     candidate's dimensions, where fast math takes the exponentials) gives the same trials twice with fast math on,
    ///     and the default trials again once it is off.
    /// </summary>
    [TestMethod]
    public void MultivariateTpe_FastMathRuns_AreReproducible_AndOffRestoresTheDefault()
    {
        FastMath.Enabled = false;
        List<string> exact = RunMultivariateTpe();
        FastMath.Enabled = true;
        List<string> fast1 = RunMultivariateTpe();
        List<string> fast2 = RunMultivariateTpe();
        FastMath.Enabled = false;
        List<string> exactAgain = RunMultivariateTpe();

        fast2.Should().Equal(fast1);
        exactAgain.Should().Equal(exact);
    }

    /// <summary>Fifty seeded multivariate TPE trials over five floats of three kinds, as round-trip strings.</summary>
    /// <returns>One line per trial: its parameter values in the order they were suggested, as "R" strings.</returns>
    private static List<string> RunMultivariateTpe()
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
        return study.Trials.Select(t => string.Join(",", t.Params.Values.Select(v => Convert.ToDouble(v).ToString("R")))).ToList();
    }

    /// <summary>Forty seeded MOTPE trials over four floats, as round-trip strings of their parameters.</summary>
    /// <returns>One line per trial: its parameter values in the order they were suggested, as "R" strings.</returns>
    private static List<string> RunMotpe()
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
        return study.Trials.Select(t => string.Join(",", t.Params.Values.Select(v => Convert.ToDouble(v).ToString("R")))).ToList();
    }
}
