using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Crash bugs in the samplers that have no Optuna counterpart, found by the 2026-12-11 QA run
///     (<c>docs/qa/QA_RUN_2026-12-11.md</c>, QA-90 to QA-93 and QA-96). There is no Python oracle for these samplers, so
///     each test states the contract Optuna gives every sampler: a value Optuna accepts as a COMPLETE result (an infinite
///     value, a constant value, an enqueued out-of-range parameter) never makes the next <c>Ask</c> throw, and a
///     configuration the constructor accepts never fails inside a trial. All of them were fixed on 2026-12-11 (see each
///     test's <b>Fixed</b> note); the tests now guard the fixes.
/// </summary>
/// <remarks>
///     Every study runs single-threaded with a fixed seed, so a failure reproduces exactly; the xNES and MOEA/D tests
///     sweep many seeds because their numerical failure depends on the trajectory, and naming every failing seed in the
///     assertion message keeps the report useful on a CPU whose OpenBLAS kernels shift where the trajectory breaks.
/// </remarks>
[TestClass]
public class Run3SamplerRobustnessBugTests
{
    /// <summary>
    ///     Runs <paramref name="nTrials" /> trials and returns the exception the optimize loop threw, or null.
    /// </summary>
    /// <param name="study">The study to optimize; its sampler is the one under test.</param>
    /// <param name="objective">A multi-objective objective; single-objective callers wrap their value in an array.</param>
    /// <param name="nTrials">The number of trials to run.</param>
    /// <returns>The exception that ended the run early, or null when every trial ran.</returns>
    /// <remarks>
    ///     A sampler exception escapes <c>Study.Optimize</c> (the optimize loop catches only the objective's own
    ///     exceptions listed in <c>catch</c>), which is exactly what these tests detect. The logger is silenced for the
    ///     run because a failing sampler logs a stack trace per trial, and restored afterwards so other tests keep their
    ///     verbosity.
    /// </remarks>
    private static Exception? RunCatching(Study study, Func<Trial, IReadOnlyList<double>> objective, int nTrials)
    {
        int verbosity = OptunaLogging.GetVerbosity();
        OptunaLogging.SetVerbosity(LogLevel.Critical);
        try
        {
            study.Optimize(objective, nTrials: nTrials);
            return null;
        }
        catch (Exception e)
        {
            return e;
        }
        finally
        {
            // Global logging state: always restore it, or later tests log at the wrong level.
            OptunaLogging.SetVerbosity(verbosity);
        }
    }

    /// <summary>
    ///     QA-90: SMS-EMOA must survive an infinite objective value. Optuna stores <c>±inf</c> as a COMPLETE value (only
    ///     NaN fails a trial), and the NSGA-II family keeps running; SMS-EMOA's survival throws
    ///     <c>ValueError: All points must dominate or equal the reference point ...</c> once the infinite trial joins a
    ///     generation's merge.
    /// </summary>
    /// <param name="badValue">The infinite value trial 2 reports for its first objective.</param>
    /// <param name="secondDirectionMaximize">Whether the second objective is maximized (it changes which trial breaks).</param>
    /// <remarks>
    ///     <c>SmsEmoaSampler.IdealNadir</c> takes the ideal and nadir over the survivors including the infinite loss, so
    ///     <c>Normalize</c> computes <c>(loss − ideal) / (nadir − ideal)</c> as <c>inf / inf</c> (or <c>(−inf) − (−inf)</c>)
    ///     = NaN, <c>Math.Min(NaN, ref)</c> keeps the NaN, and <c>Hypervolume.ComputeHypervolume</c> rejects the point.
    ///     Measured on <c>9c55c23</c>: <c>+inf</c> with the second objective maximized throws at trial 7, <c>−inf</c>
    ///     at trial 10 (minimized) and trial 9 (maximized); <c>+inf</c> with both minimized happens to finish. In the
    ///     2026-12-11 fuzz, 9 of 28 two- and three-objective SMS-EMOA runs with occasional infinite values crashed this
    ///     way; NSGA-II, NSGA-III, MOEA/D, RVEA, AGE-MOEA-2, JANUS-MOO and MOTPE never did.
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> <c>IdealNadir</c> bounds the normalization box with finite values only, a
    ///         <c>+inf</c> loss normalizes onto the reference point (it contributes nothing), a <c>−inf</c> loss is placed a
    ///         reference span below the column's best finite coordinate (<c>SmsEmoaSurvival.FloorNegativeInfinity</c>, so
    ///         it ranks first with a finite contribution), and a NaN coordinate goes to the reference point. Seeded runs
    ///         without infinite values are bit-identical to before.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [DataRow(double.PositiveInfinity, true)]
    [DataRow(double.NegativeInfinity, false)]
    [DataRow(double.NegativeInfinity, true)]
    public void SmsEmoa_InfiniteObjectiveValue_DoesNotCrashSurvival(double badValue, bool secondDirectionMaximize)
    {
        var study = Optuna.CreateStudy(
            directions: new[] { StudyDirection.Minimize, secondDirectionMaximize ? StudyDirection.Maximize : StudyDirection.Minimize },
            sampler: new SmsEmoaSampler(populationSize: 4, seed: 0));

        Exception? error = RunCatching(study, t =>
        {
            double x = t.SuggestFloat("x", 0, 1);
            double y = t.SuggestFloat("y", 0, 1);
            // Trial 2 of the random initial population reports an infinite first objective; all others are finite.
            return new[] { t.Number == 2 ? badValue : x, 1 - x + y };
        }, nTrials: 12);

        error.Should().BeNull($"an infinite objective value is a COMPLETE result Optuna accepts, but the run threw {error}");
        study.Trials.Count.Should().Be(12);
    }

    /// <summary>
    ///     QA-91: xNES must not hand out NaN parameters or throw from its own update. On plain bounded problems the study
    ///     ends with <c>ValueError: `nan` is invalid value.</c> (a NaN candidate) or <c>LinAlgError</c> (the solve of
    ///     <c>σB</c> in <c>XnesOptimizer.Tell</c>, or <c>eigh</c> in its matrix exponential).
    /// </summary>
    /// <param name="space">Which search space the objective suggests: <c>floats</c>, <c>ints</c> or <c>stepped</c>.</param>
    /// <param name="nTrials">The trials per seed; enough for the measured failures to appear.</param>
    /// <remarks>
    ///     Measured on <c>9c55c23</c> (popsize 4, seeds 0-39, 150 trials): two floats in <c>[-1, 1]</c> minimizing
    ///     <c>a² + b²</c> crash in 4/40 seeds (seed 5 at trial 41), two ints in <c>[0, 10]</c> in 3/40 (seed 0 at trial
    ///     117, <c>Singular matrix</c>), a stepped float plus a float in 35/40 (seed 0 at trial 67), and with default
    ///     settings a log/int/stepped space crashed in 4/4 seeds within 200 trials. SNES, OpenAI-ES, LM-CMA, VkD-CMA, DE and
    ///     PSO crash in none of the same runs. <c>XnesOptimizer.Tell</c> reconstructs each noise vector as
    ///     <c>s = (σB)⁻¹(x − µ)</c> from the candidate as evaluated; once the sampler clamps or rounds a candidate the
    ///     reconstructed <c>s</c> no longer comes from <c>N(0, I)</c>, its outer products blow up <c>∇M</c>, and
    ///     <c>exp(η_B/2·∇B)</c> overflows <c>B</c> (or makes <c>σB</c> singular). Nothing checks that the updated
    ///     distribution is finite. Known since 2026-11-08 as catalog Open item 31 (a 3-D quadratic failed 6 of 100
    ///     seeds), where xNES was only left out of the parallel no-repeat test; this is the first test that pins it.
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> the ES base records each member's candidate index, and xNES
    ///         (<c>TellsAskedCandidates</c>) is told every member as it was asked, before the clamp and the grid snap, so
    ///         the reconstructed noise is the drawn <c>N(0, I)</c> noise paired with the evaluated point's value. A trial
    ///         enqueued with fixed parameters is still told as evaluated. <c>XnesOptimizer.Tell</c> also commits a step
    ///         only when the new mean, step size and transform are finite and the solve and matrix exponential succeed,
    ///         otherwise it consumes the generation without moving and warns. On 20 seeds per problem the fixed xNES
    ///         crashes nowhere (the old one crashed 19/20 on a stepped float, 9/20 with the optimum on the box edge, 3/20
    ///         on ints, 2/20 on Rosenbrock) and its median best value is equal or better on sphere-5, quad-10, the edge,
    ///         int and stepped problems, within the spread on Rosenbrock-3 and log-3. Seeded xNES trajectories differ from
    ///         before wherever a member was clamped or snapped; SNES and OpenAI-ES are unchanged.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [DataRow("floats", 150)]
    [DataRow("ints", 150)]
    [DataRow("stepped", 150)]
    public void Xnes_PlainBoundedProblems_NeverProduceNaNOrSingularUpdates(string space, int nTrials)
    {
        var failures = new List<string>();
        for (int seed = 0; seed < 40; seed++)
        {
            var study = Optuna.CreateStudy(sampler: new XnesSampler(seed: seed, popsize: 4));
            Exception? error = RunCatching(study, t => space switch
            {
                "floats" => new[] { Math.Pow(t.SuggestFloat("a", -1, 1), 2) + Math.Pow(t.SuggestFloat("b", -1, 1), 2) },
                "ints" => new[] { Math.Pow(t.SuggestInt("a", 0, 10) - 3, 2) + t.SuggestInt("b", 0, 10) },
                _ => new[] { Math.Pow(t.SuggestFloat("a", -1, 1, step: 0.25), 2) + Math.Pow(t.SuggestFloat("b", -1, 1), 2) },
            }, nTrials);
            if (error is not null)
                failures.Add($"seed {seed} at trial {study.Trials.Count - 1}: {error.GetType().Name}: {error.Message}");
        }

        failures.Should().BeEmpty("xNES must keep its search distribution finite on a bounded {0} problem", space);
    }

    /// <summary>
    ///     QA-92: RVEA must survive a constant objective and objectives of huge magnitude. At the first generation
    ///     boundary (trial = population size) the study ends with NumPy's <c>ValueError: high &lt;= 0</c>: the
    ///     angle-penalized-distance survival keeps one individual, and drawing two parents from it calls
    ///     <c>randint(0, 0)</c>.
    /// </summary>
    /// <param name="objectiveKind"><c>flat</c> returns <c>[1, 1]</c> for every trial; <c>huge</c> returns <c>1e300·a</c> terms.</param>
    /// <remarks>
    ///     <c>RveaApdSurvival.Select</c> translates every loss vector by the ideal point and divides by its length. A
    ///     constant objective makes every translated vector zero (length floored at <c>1e-64</c>), and squares of
    ///     <c>1e300</c>-sized values overflow the length to infinity; either way every dot product with a reference vector
    ///     is 0, every individual falls into niche 0, and one survivor remains. Measured on <c>9c55c23</c>: 4/4 seeds of
    ///     each kind crash at trial 8 with population 8. NSGA-II, NSGA-III, MOEA/D (all three scalarizations), SMS-EMOA,
    ///     AGE-MOEA-2, JANUS-MOO and MOTPE run both objectives to the end. A plateau is an ordinary objective shape
    ///     (a metric saturated at its maximum), so this is reachable in real studies.
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> the survival tops up to the crossover's parent count with the next-best individuals
    ///         by APD when fewer niches are occupied (pymoo keeps one survivor but mates with replacement; the shared
    ///         NSGA-II selection draws without replacement), mates the whole population when fewer finite individuals
    ///         exist than parents, and computes vector norms through a rescaled path when <c>Σv²</c> overflows (in the
    ///         survival and in the reference-vector adaptation). Seeded runs that had enough survivors and no overflow are
    ///         bit-identical to before.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [DataRow("flat")]
    [DataRow("huge")]
    public void Rvea_DegenerateObjectives_DoNotCrashAtTheFirstGeneration(string objectiveKind)
    {
        var study = Optuna.CreateStudy(
            directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
            sampler: new RveaSampler(populationSize: 8, seed: 0));

        Exception? error = RunCatching(study, t =>
        {
            double a = t.SuggestFloat("a", 0, 1);
            double b = t.SuggestFloat("b", 0, 1);
            return objectiveKind == "flat" ? new[] { 1.0, 1.0 } : new[] { 1e300 * a, 1e300 * (1 - a) + b };
        }, nTrials: 30);

        error.Should().BeNull($"a {objectiveKind} objective is a valid study, but the run threw {error}");
        study.Trials.Count.Should().Be(30);
    }

    /// <summary>
    ///     QA-96: a configuration that a sampler accepts must not fail later inside a trial. LM-CMA, VkD-CMA and
    ///     OpenAI-ES take arguments their algorithms cannot run with and then end the study mid-run with a NaN
    ///     parameter (<c>ValueError: `nan` is invalid value.</c>) or a raw <c>IndexOutOfRangeException</c>; the
    ///     constructor should reject (or the sampler clamp) them, as SNES, DE, PSO, TuRBO, MOEA/D and RVEA do for their
    ///     own invalid arguments.
    /// </summary>
    /// <param name="config">Which sampler and argument to build; see the switch for the exact constructor call.</param>
    /// <remarks>
    ///     Measured on <c>9c55c23</c>, minimizing <c>a² + b²</c> over <c>[-1, 1]²</c>, 40 trials, seed 0:
    ///     <c>VkdCmaSampler(kInit: 2)</c> (k equal to the dimension) gives a NaN parameter at trial 7 with or without
    ///     <c>kAdapt</c>; <c>kInit: 3</c> throws <c>IndexOutOfRangeException</c> in <c>VkdCma.KAdaptation</c> at trial
    ///     7; <c>kInit: -1</c> throws <c>ArgumentOutOfRangeException</c> from a <c>List</c> capacity at trial 1.
    ///     <c>LmCmaSampler(nVectors: 1)</c> throws <c>IndexOutOfRangeException</c> in <c>LmCma.UpdateSet</c> at trial
    ///     13, <c>nVectors: 0</c> at trial 7, and <c>nVectors: -1</c> an <c>OverflowException</c> at trial 1.
    ///     <c>LmCmaSampler(popsize: 1)</c> and <c>VkdCmaSampler(popsize: 1)</c> give a NaN parameter at trial 2 (Optuna's
    ///     own <c>CmaEsSampler(popsize=1)</c> fails its first CMA-ES trial with cmaes' assertion message instead, which
    ///     the port reproduces). <c>OpenAiEsSampler(sigma: 0)</c> gives a NaN parameter at trial 9, while
    ///     <c>SnesSampler</c> and <c>XnesSampler</c> reject a zero sigma in their constructors. The dimension of the
    ///     search space is only known at the first relative sample, so for <c>kInit</c> a clamp to the dimension minus
    ///     one (or a clear error there) is the realistic fix.
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> the constructors reject what no search space can run: <c>LmCmaSampler</c>
    ///         <c>popsize</c> or <c>nVectors</c> below 2, <c>VkdCmaSampler</c> <c>popsize</c> below 2 or a negative
    ///         <c>kInit</c>, <c>OpenAiEsSampler</c> a σ that is not strictly positive and finite, and (the same class,
    ///         found while fixing) a <c>popsize</c> below 2 on SNES, xNES and OpenAI-ES and an odd one on mirrored
    ///         OpenAI-ES, which their optimizers used to reject only at the first relative sample. A <c>kInit</c> at or
    ///         above the dimension is lowered to <c>dimension − 1</c> when VkD-CMA builds its optimizer, with a warning.
    ///         The rows from <c>lm_nvectors_negative</c> on were added with the fix.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [DataRow("vkd_kinit_eq_dim")]
    [DataRow("vkd_kinit_gt_dim")]
    [DataRow("vkd_kinit_eq_dim_fixed_k")]
    [DataRow("vkd_kinit_negative")]
    [DataRow("lm_nvectors_1")]
    [DataRow("lm_nvectors_0")]
    [DataRow("lm_popsize_1")]
    [DataRow("vkd_popsize_1")]
    [DataRow("openaies_sigma_0")]
    [DataRow("lm_nvectors_negative")]
    [DataRow("openaies_sigma_nan")]
    [DataRow("openaies_popsize_1")]
    [DataRow("openaies_mirrored_odd")]
    [DataRow("snes_popsize_1")]
    [DataRow("xnes_popsize_1")]
    public void AcceptedConfiguration_NeverFailsInsideATrial(string config)
    {
        BaseSampler sampler;
        try
        {
            sampler = config switch
            {
                "vkd_kinit_eq_dim" => new VkdCmaSampler(seed: 0, kInit: 2),
                "vkd_kinit_gt_dim" => new VkdCmaSampler(seed: 0, kInit: 3),
                // A fixed rank (no k-adaptation) gave the same NaN at k = N; the clamp must cover it too.
                "vkd_kinit_eq_dim_fixed_k" => new VkdCmaSampler(seed: 0, kInit: 2, kAdapt: false),
                "vkd_kinit_negative" => new VkdCmaSampler(seed: 0, kInit: -1),
                "lm_nvectors_1" => new LmCmaSampler(seed: 0, nVectors: 1),
                "lm_nvectors_0" => new LmCmaSampler(seed: 0, nVectors: 0),
                "lm_popsize_1" => new LmCmaSampler(seed: 0, popsize: 1),
                "vkd_popsize_1" => new VkdCmaSampler(seed: 0, popsize: 1),
                "openaies_sigma_0" => new OpenAiEsSampler(seed: 0, sigma: 0),
                "lm_nvectors_negative" => new LmCmaSampler(seed: 0, nVectors: -1),
                "openaies_sigma_nan" => new OpenAiEsSampler(seed: 0, sigma: double.NaN),
                "openaies_popsize_1" => new OpenAiEsSampler(seed: 0, popsize: 1, mirrored: false),
                "openaies_mirrored_odd" => new OpenAiEsSampler(seed: 0, popsize: 5, mirrored: true),
                "snes_popsize_1" => new SnesSampler(seed: 0, popsize: 1),
                "xnes_popsize_1" => new XnesSampler(seed: 0, popsize: 1),
                _ => throw new ArgumentOutOfRangeException(nameof(config), config, "unknown configuration"),
            };
        }
        catch (Exception e) when (e is ArgumentException or NumSharp.ValueError)
        {
            // Rejecting the argument up front is one of the two acceptable outcomes: the test then passes.
            return;
        }

        var study = Optuna.CreateStudy(sampler: sampler);
        Exception? error = RunCatching(study, t =>
        {
            double a = t.SuggestFloat("a", -1, 1);
            double b = t.SuggestFloat("b", -1, 1);
            return new[] { a * a + b * b };
        }, nTrials: 40);

        error.Should().BeNull($"{config} was accepted by the constructor, so its study must run, but trial {study.Trials.Count - 1} threw {error}");
    }

    /// <summary>
    ///     QA-93: MOEA/D must survive an enqueued trial whose parameters lie outside the distributions. Optuna keeps such a
    ///     value (it warns <c>Fixed parameter x with value 50.0 is out of range ...</c>) and the trial completes; once it
    ///     is in MOEA/D's initial population, later children come out NaN and the study ends with
    ///     <c>ValueError: `nan` is invalid value.</c>
    /// </summary>
    /// <remarks>
    ///     Measured on <c>9c55c23</c> (population 6, 3 neighbors, 60 trials, x and y in <c>[-5, 5]</c>, enqueued
    ///     <c>{x: 50, y: -40}</c>): 12 of 30 seeds crash, seed 0 at trial 6, the first offspring. With x alone 6/30, with an
    ///     extra int parameter 8/30. NSGA-II with every crossover (SBX, VSBX, BLX-α, SPX, UNDX) plus polynomial mutation
    ///     runs the same scenario without a crash in Python Optuna and in the port alike (0/30 each), so the shared
    ///     operators survive the out-of-range parent there; the MOEA/D path (its neighborhood mating pool keeps the
    ///     out-of-range member, and <c>MoeadOffspring.Generate</c> transforms parents without clipping before SBX and the
    ///     polynomial mutation) does not. (NSGA-II survives because Optuna's <c>perform_crossover</c> redraws parents
    ///     until the child lies in the search space.)
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> <c>MoeadOffspring.ClampIntoBounds</c> moves each transformed parent coordinate
    ///         that lies outside its bounds onto the nearer bound before the crossover (NaN, the log of a non-positive
    ///         value, to the lower one). Parents inside the box are untouched, so seeded runs without out-of-range
    ///         parents are bit-identical to before.
    ///     </para>
    /// </remarks>
    [TestMethod]
    public void MoeaD_OutOfRangeEnqueuedTrial_DoesNotProduceNaNChildren()
    {
        var failures = new List<string>();
        for (int seed = 0; seed < 30; seed++)
        {
            var study = Optuna.CreateStudy(
                directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
                sampler: new MoeaDSampler(populationSize: 6, nNeighbors: 3, seed: seed));
            study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 50.0, ["y"] = -40.0 });
            Exception? error = RunCatching(study, t =>
            {
                double x = t.SuggestFloat("x", -5, 5);
                double y = t.SuggestFloat("y", -5, 5);
                return new[] { x * x + y * y, (x - 1) * (x - 1) };
            }, nTrials: 60);
            if (error is not null)
                failures.Add($"seed {seed} at trial {study.Trials.Count - 1}: {error.GetType().Name}: {error.Message}");
        }

        failures.Should().BeEmpty("an enqueued out-of-range trial is legal in Optuna and must not poison MOEA/D's offspring");
    }
}
