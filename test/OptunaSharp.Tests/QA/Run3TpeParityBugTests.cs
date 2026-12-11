using System;
using AwesomeAssertions;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     TPE parity bug found by the 2026-12-11 QA run (<c>docs/qa/QA_RUN_2026-12-11.md</c>, QA-94). Expected values are
///     Optuna 5.0.0's output on CPython 3.12.12 / NumPy 2.4.2 (Windows x64, the i9 workstation). The test fails today and
///     passes once the divergence is fixed (or is re-marked <c>[Misaligned]</c> if the owner keeps it), at which point its
///     <c>[OpenBugs]</c> attribute should be removed.
/// </summary>
[TestClass]
public class Run3TpeParityBugTests
{
    /// <summary>
    ///     QA-94: the default <see cref="TPESampler" /> (univariate) over one float and one int parameter leaves Optuna's
    ///     trajectory two trials after the random startup, although <c>ParzenEstimator</c>'s class remark promises an exact
    ///     match on this path ("in the independent path, discrete params while the above set has &lt;25 observations ...
    ///     the 1-D tie order cancels").
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Optuna 5.0.0, <c>TPESampler(seed=1)</c>, objective <c>(x - 1)·(x - 1) + (z - 3)·(z - 3)·0.1</c> with
    ///         <c>x ∈ [-5, 5]</c> and int <c>z ∈ [0, 10]</c>: trials 0-11 agree with the port to 1e-9 (the documented erf
    ///         tolerance), trial 12 is <c>x=0.5114266134930692, z=0</c> in Optuna and <c>x=2.673042222658287, z=3</c> in the
    ///         port. Seed 2 leaves at trial 12 too (Optuna <c>x=0.7743003407074666, z=3</c>), seed 0 at trial 22; the
    ///         2026-12-11 replay fuzz diverged in 6 of 6 seeds of this space and in every TPE configuration over spaces with
    ///         an int or stepped parameter.
    ///     </para>
    ///     <para>
    ///         Root cause, confirmed: re-running Optuna with <c>parzen_estimator.np.argsort</c> forced to
    ///         <c>kind="stable"</c> makes the port match in 6 of 6 seeds. The int observations repeat, and NumPy 2.x's
    ///         default <c>argsort</c> (x86-simd-sort) orders ties differently from the port's stable sort (1,609 of 2,000
    ///         random small integer arrays differ on this machine). The tie order cancels in the mixture's density, as the
    ///         remark says, but not in its sampling: <c>compute_sigmas</c> hands each kernel the sigma of its sorted
    ///         position, <c>_sample</c> draws kernels by index, so two tied kernels with swapped sigmas yield different
    ///         candidates. The remark's exactness claim for the independent path is therefore wrong whenever discrete
    ///         observations repeat, which is the common case for any int parameter. NumPy's tie order depends on the CPU's
    ///         SIMD dispatch, so a fix would either port that sort network or narrow the claim and re-mark this test
    ///         <c>[Misaligned]</c>; the expected values here are the ones measured on x64 Windows with NumPy 2.4.2.
    ///     </para>
    ///     <para>
    ///         The divergence itself has been known since 2026-10-19 (catalog Open item 18: "seeded TPE splits from Python
    ///         after 11–17 trials when params repeat values"); what this run adds is the confirmed cause, the minimal case
    ///         on the default sampler, and the remark's wrong claim. The same item asks to soften the README's
    ///         "bit-identical" claim if the tie order is not ported.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [OpenBugs]
    public void Tpe_DefaultUnivariate_FloatAndInt_MatchesOptunaTrajectory()
    {
        // Optuna 5.0.0 trials 0-12 of TPESampler(seed=1): (x, z).
        (double X, long Z)[] expected =
        {
            (-0.8297799529742598, 7), (-4.998856251826551, 3), (-3.5324410918288693, 1), (-3.137397886223291, 3),
            (-1.0323252576933006, 5), (-0.8080548559670522, 7), (-2.9554775026848255, 9), (-4.726124068020738, 7),
            (-0.8269519763287301, 6), (-3.596130614047662, 2), (3.793597557484529, 9), (0.036554291026013375, 4),
            (0.5114266134930692, 0),
        };

        var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 1));
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", -5.0, 5.0);
            long z = t.SuggestInt("z", 0, 10);
            // Multiplications (not Math.Pow) so both languages compute the same bits.
            return (x - 1.0) * (x - 1.0) + (z - 3) * (z - 3) * 0.1;
        }, nTrials: expected.Length);

        var trials = study.Trials;
        for (int i = 0; i < expected.Length; i++)
        {
            double x = (double)trials[i].Params["x"]!;
            long z = (long)trials[i].Params["z"]!;
            // The documented erf divergence allows ~1e-15 relative noise in the continuous values; 1e-9 is the
            // tolerance TpeSamplerParityTests uses. The int must match exactly.
            x.Should().BeApproximately(expected[i].X, Math.Max(1e-9, 1e-9 * Math.Abs(expected[i].X)), $"trial {i} x");
            z.Should().Be(expected[i].Z, $"trial {i} z");
        }
    }
}
