using System;

namespace OptunaSharp;

/// <summary>
///     The opt-in fast-math switch (a beyond-Optuna setting, off by default). When <see cref="Enabled" /> is on, the TPE
///     sampler's hottest transcendental functions come from vectorized implementations instead of <see cref="Math.Exp" />,
///     <see cref="Math.Log" /> and the C library's <c>erfc</c>: faster and deterministic, but not bit-identical to Optuna or
///     to OptunaSharp's default results.
/// </summary>
/// <remarks>
///     <para>
///         <b>What it changes.</b> Two computations of <see cref="Samplers.TPESampler" />, each a whole vector at a time
///         (four doubles with AVX2, two with SSE2 or NEON):
///         <list type="bullet">
///             <item>the mixture log density's log-sum-exp over the Parzen kernels (one exponential per candidate and kernel,
///             the hottest loop of a long TPE or MOTPE study), two vectors interleaved;</item>
///             <item>the candidates' sampling: the Newton iterations that invert the truncated normal's log CDF
///             (<c>_ndtri_exp</c>, about five steps over every candidate coordinate per ask), with a vectorized
///             <c>log Φ</c> built from fdlibm's <c>erfc</c> and <c>erf</c> approximations, the fast exponential and a
///             vectorized fdlibm logarithm (2026-12-08).</item>
///         </list>
///         Everything else, the samplers' random draws and every other function included, is unchanged.
///     </para>
///     <para>
///         <b>Measured</b> (2026-12-08, worker2's Xeon 8269CY, paired against the default on the same build): a
///         1,000-trial, 40-parameter, two-objective MOTPE study (independent TPE, the multi-objective default) 26 % faster,
///         a 300-trial, 6-parameter MOTPE study 18 %, a 500-trial, 6-parameter single-objective TPE study (multivariate, the
///         single-objective default) 8 %, a 500-trial mixed-space one 5 %. A 1,000-trial, 40-parameter and a 150-trial,
///         100-parameter single-objective (multivariate) TPE study are unchanged: with that many dimensions most of each
///         candidate's product kernels lie so far away that the default path already skips their exponentials (an
///         all-underflow vector costs one comparison on both paths). In those studies the faster exponentials changed no
///         sampled value. The Gaussian-process sampler was measured with a vectorized Matérn exponential too and left out:
///         its exponentials are a small share of its time, and the changed last bits altered its optimizer's path enough to
///         make single studies slower, not faster.
///     </para>
///     <para>
///         The vectorized quantile solve, measured the same way against fast math with the log-sum-exp alone (worker2,
///         3 rounds): the 500-trial TPE study 6 % faster, a 150-trial, 100-parameter one 9 %, the 1,000-trial, 40-parameter
///         one 5 %, the 300-trial MOTPE study 4 %, the mixed-space TPE study 3 %.
///     </para>
///     <para>
///         <b>Accuracy.</b> The exponential and the logarithm are FreeBSD's fdlibm algorithms (error under one ulp), the
///         same quality class as the platform's <see cref="Math.Exp" /> and <see cref="Math.Log" />; the normal CDF's
///         <c>erfc</c> and <c>log Φ</c> are within a few ulps of the default ones. Their last bits can differ from the
///         platform's for some inputs. Those differences change acquisition values and sampled coordinates in their last
///         bits, which can change which candidate a sampler picks, so a seeded study's trials differ from the default's
///         (and from Python Optuna's) once a tie or near-tie is broken differently. Its optimization quality is
///         statistically the same.
///     </para>
///     <para>
///         <b>Determinism.</b> The fast functions give the same bits on every vector width (SSE2, AVX2, AVX-512, NEON) and
///         on machines without vector hardware: they use only IEEE-754 additions, subtractions, multiplications, divisions,
///         comparisons and integer operations on the bit patterns, never a fused multiply-add or a library call, and each
///         has a scalar twin that performs a lane's operations in its order (checked 2026-12-08: the same study hashes with
///         AVX2, with SSE only and with hardware intrinsics off). The rest of a study, fast math on or off, calls
///         <see cref="Math" />, that is the platform's C runtime, as Python Optuna does, so across operating systems a
///         fast-math study reproduces exactly as far as a default one does.
///     </para>
///     <para>
///         <b>When to use it.</b> Large TPE histories (thousands of trials, and MOTPE above all, where the log-sum-exp is
///         most of a sample), when matching Optuna's exact trajectory does not matter. Leave it off for parity with Python
///         Optuna and for results that match OptunaSharp's own earlier runs bit for bit.
///     </para>
///     <para>
///         <b>Scope and threading.</b> The switch is process-wide and read once at the start of each sampler computation, so
///         changing it while a study runs affects the next sample, not one in progress. Turn it on before optimizing (or
///         set the environment variable <see cref="EnvironmentVariable" /> to <c>1</c> or <c>true</c> before the process
///         starts) rather than flipping it between concurrent studies.
///     </para>
/// </remarks>
/// <example>
///     <code>
///     OptunaSharp.FastMath.Enabled = true;   // before creating or optimizing studies
///     var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 1));
///     study.Optimize(trial => Objective(trial), nTrials: 5000);
///     </code>
/// </example>
public static class FastMath
{
    /// <summary>
    ///     The environment variable that turns fast math on for the whole process when it holds <c>1</c> or <c>true</c>
    ///     (case-insensitive) as the type is first used; any other value, or none, leaves it off.
    /// </summary>
    public const string EnvironmentVariable = "OPTUNASHARP_FASTMATH";

    /// <summary>The switch, volatile so a change made on one thread is seen by sampler threads at their next read.</summary>
    private static volatile bool _enabled = ReadEnvironment();

    /// <summary>
    ///     Whether the TPE sampler uses the vectorized fast-math functions (see the class remarks for what changes and what
    ///     does not). Off by default, or on from the start when <see cref="EnvironmentVariable" /> says so.
    /// </summary>
    /// <value><see langword="true" /> to trade bit-for-bit Optuna parity for speed; <see langword="false" /> (the default)
    ///     for Optuna's exact results.</value>
    public static bool Enabled
    {
        get => _enabled;
        set => _enabled = value;
    }

    /// <summary>Reads <see cref="EnvironmentVariable" /> once, at type initialization.</summary>
    /// <returns>Whether the variable is <c>1</c> or <c>true</c> (case-insensitive, surrounding spaces ignored).</returns>
    /// <remarks>
    ///     A process that may not read its environment (a sandbox throwing <see cref="System.Security.SecurityException" />)
    ///     keeps the default, off: the setting is an optimization and must never stop OptunaSharp from loading.
    /// </remarks>
    private static bool ReadEnvironment()
    {
        string? value;
        try
        {
            value = Environment.GetEnvironmentVariable(EnvironmentVariable);
        }
        catch (System.Security.SecurityException)
        {
            return false;
        }
        if (value is null)
            return false;
        value = value.Trim();
        return value == "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);
    }
}
