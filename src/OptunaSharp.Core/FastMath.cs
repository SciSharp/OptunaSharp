using System;

namespace OptunaSharp;

/// <summary>
///     The opt-in fast-math switch (a beyond-Optuna setting, off by default). When <see cref="Enabled" /> is on, the hot
///     exponentials of the TPE sampler come from a vectorized implementation instead of <see cref="Math.Exp" />: faster,
///     deterministic across machines, but not bit-identical to Optuna or to OptunaSharp's default results.
/// </summary>
/// <remarks>
///     <para>
///         <b>What it changes.</b> With the switch on, <see cref="Samplers.TPESampler" />'s mixture log density (its
///         log-sum-exp over the Parzen kernels, one exponential per candidate and kernel, the hottest loop of a long TPE or
///         MOTPE study) evaluates the exponential a whole vector at a time (four doubles with AVX2, two with SSE2 or NEON),
///         two vectors interleaved. Everything else, the samplers' random draws and every other function included, is
///         unchanged.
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
///         <b>Accuracy.</b> The exponential is FreeBSD's fdlibm algorithm (error under one ulp), the same quality class as
///         the platform's <see cref="Math.Exp" />, but its last bit can differ from the platform's for some inputs. Those
///         last-bit differences change acquisition values in their last bits, which can change which candidate a sampler
///         picks, so a seeded study's trials differ from the default's (and from Python Optuna's) once a tie or near-tie is
///         broken differently. Its optimization quality is statistically the same.
///     </para>
///     <para>
///         <b>Determinism.</b> Results are bit-identical across vector widths (SSE2, AVX2, AVX-512, NEON), machines without
///         vector hardware, operating systems and C runtimes: the implementation uses only IEEE-754 additions,
///         multiplications, one division, comparisons and integer operations on the bit patterns, never a fused
///         multiply-add or a library call. A seeded fast-math study therefore reproduces everywhere.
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
    ///     Whether the TPE sampler uses the vectorized fast exponential (see the class remarks for what changes and what does
    ///     not). Off by default, or on from the start when <see cref="EnvironmentVariable" /> says so.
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
