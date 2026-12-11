using System;
using AwesomeAssertions;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     TPE parity over one float and one int parameter, from the 2026-12-11 QA run (<c>docs/qa/QA_RUN_2026-12-11.md</c>,
///     QA-94). Expected values are Optuna 5.0.0's output on CPython 3.12.12 / NumPy 2.4.2 (Windows x64). The finding was
///     filed as a bug and closed as the documented divergence: the default single-objective <see cref="TPESampler" /> is
///     multivariate, and there tied int observations pair with their bandwidths in NumPy's (unportable) tie order.
/// </summary>
/// <remarks>
///     Both tests use the objective <c>(x - 1)·(x - 1) + (z - 3)·(z - 3)·0.1</c> with <c>x ∈ [-5, 5]</c> and int
///     <c>z ∈ [0, 10]</c>, written with multiplications (not <c>Math.Pow</c>) so both languages compute the same bits. The
///     continuous values match to 1e-9 (relative), the tolerance <c>TpeSamplerParityTests</c> uses for the documented erf
///     divergence; the int must match exactly.
/// </remarks>
[TestClass]
public class Run3TpeParityTests
{
    /// <summary>
    ///     Runs <see cref="TPESampler" /> with <paramref name="sampler" /> on the shared objective and asserts the first
    ///     <paramref name="expected" />.Length trials against Optuna's <c>(x, z)</c> trajectory.
    /// </summary>
    /// <param name="sampler">The sampler under test, seeded as the Python run was.</param>
    /// <param name="expected">Optuna's parameters per trial, in trial order.</param>
    /// <param name="nTrials">The trials to run; at least <paramref name="expected" />.Length.</param>
    private static void AssertTrajectory(TPESampler sampler, (double X, long Z)[] expected, int nTrials)
    {
        var study = Optuna.CreateStudy(sampler: sampler);
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", -5.0, 5.0);
            long z = t.SuggestInt("z", 0, 10);
            return (x - 1.0) * (x - 1.0) + (z - 3) * (z - 3) * 0.1;
        }, nTrials: nTrials);

        var trials = study.Trials;
        for (int i = 0; i < expected.Length; i++)
        {
            double x = (double)trials[i].Params["x"]!;
            long z = (long)trials[i].Params["z"]!;
            x.Should().BeApproximately(expected[i].X, Math.Max(1e-9, 1e-9 * Math.Abs(expected[i].X)), $"trial {i} x");
            z.Should().Be(expected[i].Z, $"trial {i} z");
        }
    }

    /// <summary>
    ///     QA-94: the default <see cref="TPESampler" /> (multivariate, as Optuna 5 defaults it for one objective) matches
    ///     Optuna's trajectory through trial 11 and leaves it at trial 12, where two tied int observations take each other's
    ///     bandwidth.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         <b>Misaligned:</b> documented in <c>ParzenEstimator</c>'s class remark ("repeated discrete/int observations in
    ///         a multivariate study ... can pick a different sigma→kernel pairing") and in the samplers guide's Divergences
    ///         section. <c>compute_sigmas</c> sorts the kernel centers with <c>np.argsort</c>, whose default in NumPy 2.x
    ///         (x86-simd-sort) orders ties by a SIMD network that depends on the CPU; the port sorts stably. Re-running
    ///         Optuna with that argsort forced to <c>kind="stable"</c> makes the port match in 6 of 6 seeds, which confirms
    ///         the cause. The tie order cancels in the mixture's density but not in sampling (kernels are drawn by index), so
    ///         from the first tie-dependent draw the trajectories differ.
    ///     </para>
    ///     <para>
    ///         Optuna 5.0.0 <c>TPESampler(seed=1)</c>: trial 12 is <c>x=0.5114266134930692, z=0</c>; the port gives
    ///         <c>x=2.673042222658287, z=3</c>. The QA run filed this as a bug on the belief that the default sampler is
    ///         univariate, where the remark promises exactness; the default is multivariate, and the univariate case is
    ///         pinned exact by <see cref="Tpe_Independent_FloatAndInt_MatchesOptunaTrajectory" />. Known since 2026-10-19
    ///         as catalog Open item 18. If the port ever reproduces NumPy's tie order, extend <c>expected</c> past trial 11
    ///         and drop the attribute.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [Misaligned]
    public void Tpe_DefaultMultivariate_FloatAndInt_MatchesOptunaUntilTiedIntsPairDifferently()
    {
        // Optuna 5.0.0 trials 0-11 of TPESampler(seed=1): (x, z). Trial 12 is where the tie order decides (see remarks).
        (double X, long Z)[] expected =
        {
            (-0.8297799529742598, 7), (-4.998856251826551, 3), (-3.5324410918288693, 1), (-3.137397886223291, 3),
            (-1.0323252576933006, 5), (-0.8080548559670522, 7), (-2.9554775026848255, 9), (-4.726124068020738, 7),
            (-0.8269519763287301, 6), (-3.596130614047662, 2), (3.793597557484529, 9), (0.036554291026013375, 4),
        };

        AssertTrajectory(new TPESampler(seed: 1), expected, nTrials: 13);
    }

    /// <summary>
    ///     The independent TPE (<c>multivariate: false</c>) over the same float and int matches Optuna for all 24 trials,
    ///     ties included: while the "above" set holds fewer than 25 observations its kernel weights are uniform, so the tie
    ///     order cancels, as <c>ParzenEstimator</c>'s class remark states.
    /// </summary>
    /// <remarks>
    ///     Optuna 5.0.0, <c>TPESampler(seed=1, multivariate=False)</c>, 24 trials (the above set reaches 21 observations,
    ///     below the 25 at which the weights stop being uniform). Measured exact on the port on 2026-12-11, for the QA-94
    ///     follow-up that showed the claim holds for the path it names.
    /// </remarks>
    [TestMethod]
    public void Tpe_Independent_FloatAndInt_MatchesOptunaTrajectory()
    {
        (double X, long Z)[] expected =
        {
            (-0.8297799529742598, 7), (-4.998856251826551, 3), (-3.5324410918288693, 1), (-3.137397886223291, 3),
            (-1.0323252576933006, 5), (-0.8080548559670522, 7), (-2.9554775026848255, 9), (-4.726124068020738, 7),
            (-0.8269519763287301, 6), (-3.596130614047662, 2), (4.4162828135218435, 10), (0.5072294112082737, 5),
            (2.4446912160809893, 5), (2.6139811101836687, 4), (1.3805148264372482, 0), (1.0797238587490026, 0),
            (0.7583987315035499, 0), (0.5899669420847, 2), (4.166803574981509, 2), (0.16036294035324666, 4),
            (2.5481854598866645, 2), (0.733204565464429, 4), (0.12817618340091919, 4), (-1.903701800806186, 5),
        };

        AssertTrajectory(new TPESampler(seed: 1, multivariate: false), expected, nTrials: expected.Length);
    }
}
