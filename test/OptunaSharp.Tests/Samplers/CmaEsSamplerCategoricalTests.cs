using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Samplers;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     <see cref="CmaEsSampler" /> on search spaces with categorical parameters: the finding it fixes reproduced, the
///     fix proved against the reference sampler, and the opt-out proved against Optuna.
/// </summary>
/// <remarks>
///     <para>
///         <b>The finding</b> (TraderLab's hybrid audit, 2026-12-01): Optuna's CmaEsSampler hands every categorical
///         parameter to its independent sampler, so CMA-ES never learns them; their draws do not depend on the
///         objective at all, and in a hybrid study they explain most of how CMA-ES ranks its samples.
///         <c>learnCategoricals: false</c> keeps that behavior, bit for bit (<see cref="OptOut_EqualsOptunasCmaEsSampler" />),
///         and <see cref="OptOut_CategoricalDraws_IgnoreTheObjective" /> reproduces the finding.
///     </para>
///     <para>
///         <b>The fix</b> (the default): CatCMA with margin learns them, driven as OptunaHub's <c>catcmawm</c> sampler
///         (registry commit 403c2a27) drives it. <see cref="Default_EqualsTheReferenceSampler" /> holds every trial and
///         every stored state to the reference's, recorded by <c>oracle/gen_catcmawm_oracle.py</c>;
///         <see cref="Default_LearnsTheRewardedChoice" /> shows the learning itself.
///     </para>
/// </remarks>
[TestClass]
public class CmaEsSamplerCategoricalTests
{
    private static readonly Lazy<JsonElement> OracleDoc = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "oracle", "catcmawm_oracle.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    /// <summary>The oracle's reference-sampler cases, by index, with a readable label.</summary>
    /// <returns>One row per case: its index and "objective/seed".</returns>
    public static IEnumerable<object[]> ReferenceCases()
        => OracleDoc.Value.GetProperty("sampler_cases").EnumerateArray()
            .Select((c, i) => new object[] { i, $"{c.GetProperty("objective").GetString()}/{c.GetProperty("seed").GetInt32()}" });

    /// <summary>The oracle's Optuna CmaEsSampler cases, by index, with a readable label.</summary>
    /// <returns>One row per case: its index and "objective/seed".</returns>
    public static IEnumerable<object[]> OptunaCases()
        => OracleDoc.Value.GetProperty("optuna_cases").EnumerateArray()
            .Select((c, i) => new object[] { i, $"{c.GetProperty("objective").GetString()}/{c.GetProperty("seed").GetInt32()}" });

    // ---- the fix, proved ------------------------------------------------------------------------------

    /// <summary>
    ///     The default sampler is the reference sampler, trial for trial: every trial's parameters and value, and the
    ///     bytes of every optimizer state it stores (the SHA-256 of cmaes' pickle), equal the ones OptunaHub's
    ///     CatCmawmSampler produced with the same seed. Covers every kind of parameter (continuous, log, integer,
    ///     stepped, log integer, stepped float, categorical of strings, ints and bools), a space without a numerical
    ///     parameter, a maximized study and a categorical parameter searched alone.
    /// </summary>
    /// <param name="index">The oracle case.</param>
    /// <param name="label">The case's objective and seed (for the test name).</param>
    [DataTestMethod]
    [DynamicData(nameof(ReferenceCases), DynamicDataSourceType.Method)]
    public void Default_EqualsTheReferenceSampler(int index, string label)
    {
        CatCmaWmOracleTests.RequireOracleHost();
        JsonElement c = OracleDoc.Value.GetProperty("sampler_cases")[index];
        var direction = c.GetProperty("direction").GetString() == "maximize" ? StudyDirection.Maximize : StudyDirection.Minimize;
        // A numeric-only space is CatCMA's only under catCmaEverySpace (TraderLab's hybrid); every other case runs the
        // defaults.
        bool numericOnly = c.GetProperty("objective").GetString() == "numeric";
        var study = Optuna.CreateStudy(
            sampler: new CmaEsSampler(seed: c.GetProperty("seed").GetInt32(), catCmaEverySpace: numericOnly), direction: direction);

        study.Optimize(Objective(c.GetProperty("objective").GetString()!), nTrials: c.GetProperty("n_trials").GetInt32());

        List<FrozenTrial> trials = study.Trials;
        AssertTrials(trials, c.GetProperty("trials"), label);
        var states = c.GetProperty("states").EnumerateArray().ToList();
        var actualStates = trials.Where(t => t.SystemAttrs.Keys.Any(k => k.StartsWith("catcmawm:optimizer:", StringComparison.Ordinal))).ToList();
        actualStates.Select(t => t.Number).Should().Equal(states.Select(s => s.GetProperty("trial").GetInt32()),
            $"{label}: the same trials store a state");
        for (int i = 0; i < states.Count; i++)
            StoredStateSha256(actualStates[i]).Should().Be(states[i].GetProperty("sha256").GetString(),
                $"{label}: the state trial {actualStates[i].Number} stored is cmaes' pickle, byte for byte");
    }

    /// <summary>
    ///     A journal storage round-trips every stored sample through JSON (its own writes are read back from the log),
    ///     and the run still equals the reference sampler's: the raw Gaussian samples and the one-hot rows decode to the
    ///     same bits. A second storage over the same file then resumes the study from the stored pickle.
    /// </summary>
    [TestMethod]
    public void JournalStorage_RoundTripsTheSamples_AndResumes()
    {
        CatCmaWmOracleTests.RequireOracleHost();
        JsonElement c = OracleDoc.Value.GetProperty("sampler_cases")[0];
        string dir = Path.Combine(Path.GetTempPath(), "optunasharp-catcma-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string file = Path.Combine(dir, "journal.log");
            var storage = new JournalStorage(new JournalFileBackend(file));
            var study = Optuna.CreateStudy(storage: storage, studyName: "s", sampler: new CmaEsSampler(seed: c.GetProperty("seed").GetInt32()));
            study.Optimize(Objective(c.GetProperty("objective").GetString()!), nTrials: c.GetProperty("n_trials").GetInt32());
            AssertTrials(study.Trials, c.GetProperty("trials"), "journal");

            // A fresh storage reads everything back from the file; a fresh sampler restores the latest stored state
            // from its JSON-decoded chunks and keeps learning from the JSON-decoded samples.
            var resumedSampler = new CmaEsSampler(seed: 99);
            var resumed = Optuna.LoadStudy(studyName: "s", storage: new JournalStorage(new JournalFileBackend(file)), sampler: resumedSampler);
            resumed.Optimize(Objective(c.GetProperty("objective").GetString()!), nTrials: 30);
            resumedSampler.CatRestoreCount.Should().Be(1, "one restore, then the told optimizer is kept");
            resumed.Trials.Count(t => t.SystemAttrs.ContainsKey("catcmawm:optimizer:0")).Should()
                .BeGreaterThan(c.GetProperty("states").GetArrayLength(), "the resumed run told further generations");
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    ///     The learning itself: on objectives that reward one choice of three, the default sampler moves toward it and
    ///     the opt-out stays at chance. Each run's last 60 of 120 trials, five seeds.
    /// </summary>
    /// <param name="rewarded">The choice the objective rewards.</param>
    /// <remarks>
    ///     The ceiling is the margin's, by design: CatCMA with margin keeps every other choice at
    ///     <c>q_min = (1 - 0.73^(1/(N_int + N_cat))) / (K - 1)</c> = 0.135 here, so it draws the learned choice at most
    ///     73 % of the time and never stops trying the others. Measured on seeds 0-9 (2026-12-01): learned 0.55-0.80
    ///     (mean 0.73 for "a", 0.74 for "c"), drawn 0.23-0.47 (mean 0.32, 0.34); seeds 0-4 differ by at least 0.27.
    /// </remarks>
    [DataTestMethod]
    [DataRow("a")]
    [DataRow("c")]
    public void Default_LearnsTheRewardedChoice(string rewarded)
    {
        CatCmaWmOracleTests.RequireOracleHost();
        var learned = new List<double>();
        var drawn = new List<double>();
        for (int seed = 0; seed < 5; seed++)
        {
            learned.Add(RewardedShare(new CmaEsSampler(seed: seed), rewarded));
            drawn.Add(RewardedShare(new CmaEsSampler(seed: seed, learnCategoricals: false), rewarded));
            learned[seed].Should().BeGreaterThan(drawn[seed] + 0.2,
                $"seed {seed}: CatCMA learns that `{rewarded}` pays, the independent sampler does not");
        }
        learned.Average().Should().BeGreaterThan(0.65, "near the margin's 73 % ceiling");
        drawn.Average().Should().BeLessThan(0.40, "a third, as uniform draws over three choices");
    }

    // ---- the opt-out, proved ---------------------------------------------------------------------------

    /// <summary>
    ///     <c>learnCategoricals: false</c> is Optuna's CmaEsSampler, trial for trial, on spaces with categorical
    ///     parameters (with and without margin): the parameters and values Optuna 5.0 produced with the same seed.
    /// </summary>
    /// <param name="index">The oracle case.</param>
    /// <param name="label">The case's objective and seed (for the test name).</param>
    [DataTestMethod]
    [DynamicData(nameof(OptunaCases), DynamicDataSourceType.Method)]
    public void OptOut_EqualsOptunasCmaEsSampler(int index, string label)
    {
        CatCmaWmOracleTests.RequireOracleHost();
        JsonElement c = OracleDoc.Value.GetProperty("optuna_cases")[index];
        var sampler = new CmaEsSampler(seed: c.GetProperty("seed").GetInt32(),
            withMargin: c.GetProperty("with_margin").GetBoolean(), learnCategoricals: false);
        var study = Optuna.CreateStudy(sampler: sampler);

        study.Optimize(Objective(c.GetProperty("objective").GetString()!), nTrials: c.GetProperty("n_trials").GetInt32());

        AssertTrials(study.Trials, c.GetProperty("trials"), label);
        study.Trials.SelectMany(t => t.SystemAttrs.Keys).Should().NotContain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal),
            "the opt-out never runs CatCMA");
    }

    /// <summary>
    ///     The finding reproduced: with <c>learnCategoricals: false</c> (Optuna's behavior) the categorical draws are the
    ///     same whichever choice the objective rewards, so CMA-ES never learns them; with the default they follow the
    ///     objective.
    /// </summary>
    [TestMethod]
    public void OptOut_CategoricalDraws_IgnoreTheObjective()
    {
        List<string> DrawsUnder(CmaEsSampler sampler, string rewarded)
        {
            var study = Optuna.CreateStudy(sampler: sampler);
            study.Optimize(t => RewardOne(t, rewarded), nTrials: 80);
            return study.Trials.Select(t => (string)t.Params["c"]!).ToList();
        }

        List<string> optOutA = DrawsUnder(new CmaEsSampler(seed: 3, learnCategoricals: false), "a");
        List<string> optOutC = DrawsUnder(new CmaEsSampler(seed: 3, learnCategoricals: false), "c");
        optOutA.Should().Equal(optOutC, "Optuna's CmaEsSampler draws categorical parameters without looking at the values");

        List<string> learnedA = DrawsUnder(new CmaEsSampler(seed: 3), "a");
        List<string> learnedC = DrawsUnder(new CmaEsSampler(seed: 3), "c");
        learnedA.Should().NotEqual(learnedC, "CatCMA's draws follow the objective");
    }

    /// <summary>
    ///     [Misaligned] The default diverges from Optuna on purpose: its relative search space keeps the categorical
    ///     parameters (Optuna's drops them), while the opt-out's drops them as Optuna's does.
    /// </summary>
    [TestMethod]
    [Misaligned]
    public void Default_RelativeSpaceKeepsCategoricals_UnlikeOptuna()
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(seed: 1));
        study.Optimize(t => RewardOne(t, "a"), nTrials: 3);
        FrozenTrial anyTrial = study.Trials[^1];

        OrderedDict<string, BaseDistribution> learned = new CmaEsSampler(seed: 1).InferRelativeSearchSpace(study, anyTrial);
        OrderedDict<string, BaseDistribution> optuna = new CmaEsSampler(seed: 1, learnCategoricals: false).InferRelativeSearchSpace(study, anyTrial);

        learned.Keys.Should().Equal("c", "x");
        optuna.Keys.Should().Equal("x");
    }

    // ---- fallbacks ---------------------------------------------------------------------------------------

    /// <summary>
    ///     Options CatCMA has no counterpart for keep Optuna's behavior: with separable CMA-ES (or <c>x0</c>,
    ///     <c>lrAdapt</c>, <c>sourceTrials</c>) the categorical parameters stay with the independent sampler.
    /// </summary>
    [TestMethod]
    public void Default_WithSeparableCma_LeavesCategoricalsToTheIndependentSampler()
    {
        var study = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 2, useSeparableCma: true));
        study.Optimize(t =>
        {
            // Two numerical parameters: separable CMA-ES falls back to plain CMA on a one-dimensional space.
            double y = t.SuggestFloat("y", -1, 1);
            return RewardOne(t, "a") + y * y;
        }, nTrials: 12);

        study.Trials.SelectMany(t => t.SystemAttrs.Keys).Should().NotContain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal));
        study.Trials.SelectMany(t => t.SystemAttrs.Keys).Should().Contain(k => k.StartsWith("sepcma:", StringComparison.Ordinal),
            "the numerical parameters still go to separable CMA-ES");
    }

    /// <summary>
    ///     A space whose integer grid would make CatCMA's stored state too large (here 2²⁰ + 1 values) is sampled as
    ///     Optuna samples it, categorical parameters independently, instead of exhausting memory as the reference does.
    /// </summary>
    [TestMethod]
    public void Default_WithAHugeIntegerRange_FallsBackToOptunasPath()
    {
        var study = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 4));
        study.Optimize(t =>
        {
            long n = t.SuggestInt("n", 0, 1 << 20);
            return RewardOne(t, "c") + Math.Abs(n - 1000) / 1000.0;
        }, nTrials: 12);

        FrozenTrial last = study.Trials[^1];
        new CmaEsSampler(seed: 4).InferRelativeSearchSpace(study, last).Keys.Should().Equal("n", "x");
        study.Trials.SelectMany(t => t.SystemAttrs.Keys).Should().NotContain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal));
        study.Trials.SelectMany(t => t.SystemAttrs.Keys).Should().Contain(k => k.StartsWith("cma:", StringComparison.Ordinal));
    }

    /// <summary>
    ///     A dynamic space that changes shape before the first tell: trials 1-5 were asked for {c, extra, x} (fresh
    ///     generation-0 optimizers, raw samples of two coordinates), later trials for {c, x}. The tell takes the first
    ///     population of samples that fit the current optimizer and skips the others, where the reference sampler fails
    ///     the trial on the mixed shapes.
    /// </summary>
    [TestMethod]
    public void DynamicSpace_BeforeTheFirstTell_SkipsSamplesOfAnotherShape()
    {
        var study = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 6));
        study.Optimize(t =>
        {
            double v = RewardOne(t, "b");
            // Trials 0-4 suggest one more float; from trial 5 on the intersection space drops it.
            if (t.Number < 5)
                v += t.SuggestFloat("extra", 0, 1);
            return v;
        }, nTrials: 20);

        List<FrozenTrial> trials = study.Trials;
        trials.Should().OnlyContain(t => t.State == TrialState.Complete, "no trial fails on another shape's sample");
        // {c, x} takes a population of 4 + floor(3 ln 2) = 6: trials 6-11 are the first six asked for it (trials 1-5
        // were asked for {c, extra, x}), so trial 12 tells them and stores the first state.
        trials.First(t => t.SystemAttrs.ContainsKey("catcmawm:optimizer:0")).Number.Should().Be(12);
        trials.Where(t => t.Number is >= 1 and <= 5)
            .Should().OnlyContain(t => ((System.Collections.IList)t.SystemAttrs["catcmawm:v_raw"]!).Count == 2);
    }

    /// <summary>
    ///     Which numeric-only spaces CatCMA takes: none by default (Optuna's CMA-ES, as every numeric parity test pins);
    ///     with <c>catCmaEverySpace</c> a space of two or more parameters, but not a single parameter, which Optuna's
    ///     CMA-ES searches and CatCMA's reference refuses.
    /// </summary>
    [TestMethod]
    public void NumericSpaces_AreCatCmasOnlyWithCatCmaEverySpace()
    {
        static IEnumerable<string> KeysOf(Study study) => study.Trials.SelectMany(t => t.SystemAttrs.Keys);

        var byDefault = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 9));
        byDefault.Optimize(Numeric, nTrials: 15);
        KeysOf(byDefault).Should().NotContain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal));
        KeysOf(byDefault).Should().Contain(k => k.StartsWith("cma:", StringComparison.Ordinal));

        var everySpace = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 9, catCmaEverySpace: true));
        everySpace.Optimize(Numeric, nTrials: 15);
        KeysOf(everySpace).Should().Contain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal));
        KeysOf(everySpace).Should().NotContain(k => k.StartsWith("cma:", StringComparison.Ordinal));
        everySpace.Trials.Skip(1).Should().OnlyContain(t => !t.SystemAttrs.ContainsKey("catcmawm:c"),
            "a numeric-only space keeps no categorical sample");

        var oneParameter = Optuna.CreateStudy(sampler: new CmaEsSampler(seed: 9, catCmaEverySpace: true));
        oneParameter.Optimize(t => t.SuggestFloat("x", -1, 1) * t.SuggestFloat("x", -1, 1), nTrials: 15);
        KeysOf(oneParameter).Should().NotContain(k => k.StartsWith("catcmawm:", StringComparison.Ordinal));
        KeysOf(oneParameter).Should().Contain(k => k.StartsWith("cma:", StringComparison.Ordinal));
    }

    /// <summary>A worker instance (per-worker concurrency) keeps the opt-out: it is configuration, not state.</summary>
    [TestMethod]
    public void WorkerInstance_KeepsTheOptOut()
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(seed: 1));
        study.Optimize(t => RewardOne(t, "a"), nTrials: 3);

        var optOutWorker = (CmaEsSampler)new CmaEsSampler(seed: 1, learnCategoricals: false).CreateWorkerInstance()!;
        var learningWorker = (CmaEsSampler)new CmaEsSampler(seed: 1).CreateWorkerInstance()!;

        optOutWorker.InferRelativeSearchSpace(study, study.Trials[^1]).Keys.Should().Equal("x");
        learningWorker.InferRelativeSearchSpace(study, study.Trials[^1]).Keys.Should().Equal("c", "x");
    }

    // ---- helpers -------------------------------------------------------------------------------------------

    /// <summary>A bowl in one float plus a penalty off one choice of three: the learning probes' objective.</summary>
    /// <param name="t">The trial.</param>
    /// <param name="rewarded">The choice that pays.</param>
    /// <returns>The value.</returns>
    private static double RewardOne(Trial t, string rewarded)
    {
        double x = t.SuggestFloat("x", -3, 3);
        string c = t.SuggestCategorical("c", new[] { "a", "b", "c" });
        return (x - 0.5) * (x - 0.5) + (c == rewarded ? 0.0 : 2.0);
    }

    /// <summary>The share of trials 60-119 of a 120-trial run that chose the rewarded value.</summary>
    /// <param name="sampler">The sampler.</param>
    /// <param name="rewarded">The choice that pays.</param>
    /// <returns>The share, 0 to 1.</returns>
    private static double RewardedShare(CmaEsSampler sampler, string rewarded)
    {
        var study = Optuna.CreateStudy(sampler: sampler);
        study.Optimize(t => RewardOne(t, rewarded), nTrials: 120);
        return study.Trials.Skip(60).Count(t => (string)t.Params["c"]! == rewarded) / 60.0;
    }

    /// <summary>The objectives of <c>gen_catcmawm_oracle.py</c>, by name, computing the same bits from the same parameters.</summary>
    /// <param name="name">The oracle's objective name.</param>
    /// <returns>The objective.</returns>
    /// <exception cref="ArgumentException">No objective has that name.</exception>
    private static Func<Trial, double> Objective(string name) => name switch
    {
        "mixed" => Mixed,
        "kernel" => Kernel,
        "two_cats" => TwoCats,
        "float_cat" => FloatCat,
        "neg_float_cat" => t => -FloatCat(t),
        "single_cat" => t => t.SuggestCategorical("c", new[] { "a", "b", "c" }) == "b" ? 0.0 : 1.0,
        "numeric" => Numeric,
        _ => throw new ArgumentException($"no objective named {name}", nameof(name)),
    };

    /// <summary>The oracle's <c>mixed_objective</c>: every kind of numerical parameter plus two categoricals.</summary>
    /// <param name="t">The trial.</param>
    /// <returns>The value.</returns>
    private static double Mixed(Trial t)
    {
        double x = t.SuggestFloat("x", -5.0, 5.0);
        double lx = t.SuggestFloat("lx", 1e-3, 10.0, log: true);
        long i = t.SuggestInt("i", -3, 3);
        long j = t.SuggestInt("j", 0, 10, step: 2);
        long li = t.SuggestInt("li", 1, 64, log: true);
        double y = t.SuggestFloat("y", 0.0, 1.0, step: 0.25);
        string c = t.SuggestCategorical("c", new[] { "a", "b", "c" });
        long d = t.SuggestCategorical("d", new[] { 1, 2, 3, 4 });
        double v = (x - 1.0) * (x - 1.0) + (lx - 1.0) * (lx - 1.0) + (i - 1.0) * (i - 1.0) + (j - 4.0) * (j - 4.0) / 4.0;
        v = v + (li - 8.0) * (li - 8.0) / 16.0 + (y - 0.5) * (y - 0.5);
        return v + (c == "b" ? 0.0 : 3.0) + (d == 3 ? 0.0 : 2.0);
    }

    /// <summary>The oracle's <c>numeric_objective</c>: a numeric-only space (CatCMA's under <c>catCmaEverySpace</c>).</summary>
    /// <param name="t">The trial.</param>
    /// <returns>The value.</returns>
    private static double Numeric(Trial t)
    {
        double x = t.SuggestFloat("x", -3.0, 3.0);
        double lx = t.SuggestFloat("lx", 0.01, 100.0, log: true);
        long n = t.SuggestInt("n", 0, 20);
        double s = t.SuggestFloat("s", -1.0, 1.0, step: 0.1);
        return (x - 0.5) * (x - 0.5) + (lx - 2.0) * (lx - 2.0) / 10.0 + (n - 13.0) * (n - 13.0) / 4.0 + (s - 0.3) * (s - 0.3);
    }

    /// <summary>The oracle's <c>kernel_objective</c>: grids and categoricals only.</summary>
    /// <param name="t">The trial.</param>
    /// <returns>The value.</returns>
    private static double Kernel(Trial t)
    {
        long a = t.SuggestInt("a", 0, 9);
        long b = t.SuggestInt("b", 0, 9);
        long e = t.SuggestInt("e", 2, 20, step: 3);
        string c1 = t.SuggestCategorical("c1", new[] { "x", "y" });
        long c2 = t.SuggestCategorical("c2", new[] { 10, 20, 30 });
        bool c3 = t.SuggestCategorical("c3", new[] { true, false });
        double v = (a - 7.0) * (a - 7.0) + (b - 2.0) * (b - 2.0) + (e - 11.0) * (e - 11.0) / 9.0;
        return v + (c1 == "y" ? 0.0 : 4.0) + (c2 == 20 ? 0.0 : 2.0) + (c3 == false ? 0.0 : 1.0);
    }

    /// <summary>The oracle's <c>two_cats_objective</c>: two categoricals and nothing else.</summary>
    /// <param name="t">The trial.</param>
    /// <returns>The value.</returns>
    private static double TwoCats(Trial t)
    {
        string c1 = t.SuggestCategorical("c1", new[] { "a", "b", "c", "d" });
        string c2 = t.SuggestCategorical("c2", new[] { "p", "q", "r" });
        return (c1 == "c" ? 0.0 : 5.0) + (c2 == "p" ? 0.0 : 1.0) + (c1 == "a" && c2 == "r" ? 1.5 : 0.0);
    }

    /// <summary>The oracle's <c>float_cat_objective</c>: two floats and a categorical moving their bowl.</summary>
    /// <param name="t">The trial.</param>
    /// <returns>The value.</returns>
    private static double FloatCat(Trial t)
    {
        double x = t.SuggestFloat("x", -3.0, 3.0);
        double y = t.SuggestFloat("y", -3.0, 3.0);
        string c = t.SuggestCategorical("c", new[] { "left", "mid", "right" });
        double cx = c == "left" ? -2.0 : c == "mid" ? 0.0 : 2.0;
        return (x - cx) * (x - cx) + (y + 1.0) * (y + 1.0) + (c == "right" ? 0.0 : 0.5);
    }

    /// <summary>Asserts a run's trials equal the oracle's: the same parameters (types and bits) and values.</summary>
    /// <param name="trials">The C# trials.</param>
    /// <param name="expected">The oracle's trials.</param>
    /// <param name="because">The failure context.</param>
    private static void AssertTrials(IReadOnlyList<FrozenTrial> trials, JsonElement expected, string because)
    {
        var rows = expected.EnumerateArray().ToList();
        trials.Count.Should().Be(rows.Count, because);
        for (int n = 0; n < rows.Count; n++)
        {
            string where = $"{because}, trial {n}";
            JsonElement row = rows[n];
            var names = row.GetProperty("params").EnumerateObject().Select(p => p.Name).ToList();
            trials[n].Params.Keys.Should().BeEquivalentTo(names, where);
            foreach (JsonProperty p in row.GetProperty("params").EnumerateObject())
            {
                object? actual = trials[n].Params[p.Name];
                switch (p.Value.ValueKind)
                {
                    case JsonValueKind.String:
                        actual.Should().Be(p.Value.GetString(), $"{where} {p.Name}");
                        break;
                    case JsonValueKind.True:
                    case JsonValueKind.False:
                        actual.Should().Be(p.Value.GetBoolean(), $"{where} {p.Name}");
                        break;
                    default:
                        if (actual is long l)
                            l.Should().Be(p.Value.GetInt64(), $"{where} {p.Name}");
                        else
                            BitConverter.DoubleToInt64Bits((double)actual!).Should().Be(
                                BitConverter.DoubleToInt64Bits(p.Value.GetDouble()),
                                $"{where} {p.Name}: {(double)actual!:R} vs {p.Value.GetDouble():R}");
                        break;
                }
            }
            double value = row.GetProperty("value").GetDouble();
            BitConverter.DoubleToInt64Bits(trials[n].Value!.Value).Should().Be(BitConverter.DoubleToInt64Bits(value),
                $"{where} value: {trials[n].Value!.Value:R} vs {value:R}");
        }
    }

    /// <summary>The SHA-256 of the CatCMAwM pickle a trial stored, from its hex chunks in index order.</summary>
    /// <param name="trial">A trial holding a state.</param>
    /// <returns>The digest, lowercase hex.</returns>
    private static string StoredStateSha256(FrozenTrial trial)
    {
        int count = trial.SystemAttrs.Keys.Count(k => k.StartsWith("catcmawm:optimizer:", StringComparison.Ordinal));
        string hex = string.Concat(Enumerable.Range(0, count).Select(i => (string)trial.SystemAttrs[$"catcmawm:optimizer:{i}"]!));
        return Convert.ToHexString(SHA256.HashData(Convert.FromHexString(hex))).ToLowerInvariant();
    }
}
