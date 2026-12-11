using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Sampler parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected values are
///     Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each test fails today and passes once fixed, at which point its
///     <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4SamplerParityBugTests
{
    /// <summary>
    ///     QA-105: QA-31's fix (<c>Trial.MirrorIntoThreadCache</c>) stops working as soon as a trial writes anything other
    ///     than a parameter before its first suggestion. A batch of asked <c>QMCSampler</c> trials that are each tagged
    ///     with a user attribute (or report an intermediate value) right after <c>ask</c> is sampled exactly as before
    ///     QA-31: trials 1-3 at random, and the whole Sobol sequence of the study shifted by three trials.
    /// </summary>
    /// <remarks>
    ///     <para>Python's <c>InMemoryStorage</c> writes copy-on-write with a <em>shallow</em> <c>copy.copy</c> and gives a
    ///     fresh dictionary only to the field it writes: <c>set_trial_user_attr</c> replaces <c>user_attrs</c>,
    ///     <c>set_trial_intermediate_value</c> replaces <c>intermediate_values</c>, and the new record still shares
    ///     <c>params</c> and <c>distributions</c> with the object the <c>Trial</c> holds as <c>_cached_frozen_trial</c>.
    ///     Trial 0's first suggestion fetches the per-ask trial cache (QMC's <c>infer_relative_search_space</c> reads the
    ///     RUNNING trials) after the attribute write, so the cache holds that newer record; <c>_suggest</c> then writes
    ///     <c>x</c> into the shared dictionaries in place, the cache shows it, and trial 1 takes Sobol point 0. Whether
    ///     the cache sees a trial's later parameters therefore depends on which <em>dictionary</em> it shares, not on
    ///     whether any write came first.</para>
    ///     <para>The port encodes the coarser rule "the cache sees this trial's writes exactly when it was fetched before
    ///     the trial's first storage write" (the remarks of <c>MirrorIntoThreadCache</c>, and its
    ///     <c>_cacheAliasWriteVersion</c> check), so any earlier write of another field turns the mirroring off.</para>
    ///     <para>Observed 2026-12-11, the QA-31 scenario (seed 5, four asks, <c>x ∈ [-3, 3]</c>, then one more trial) with
    ///     one write per trial before the suggestions. Optuna 5.0.0, with or without the write:
    ///     <c>-1.668040973461563, -3.0, 0.0, 1.5, -1.5</c>. The port, with the write:
    ///     <c>-1.668040973461563, 2.224393837064259, -1.7596850679634415, 2.5116654476275295, -3.0</c>. The minimal form
    ///     (seed 1, two asks, <c>t0.set_user_attr</c>, then <c>y ∈ [0, 5]</c> on each) gives trial 1 Optuna's <c>0.0</c>
    ///     and the port's <c>3.6016224672107904</c>. Found by the QA run 4 API fuzzer with <c>QMCSampler</c> (7 of 300
    ///     programs) and shrunk with <c>bisect_qmc.py</c>.</para>
    /// </remarks>
    /// <param name="write">The write each trial makes right after <c>ask</c>: <c>user_attr</c> or <c>report</c>.</param>
    [TestMethod]
    [OpenBugs]
    [DataRow("user_attr")]
    [DataRow("report")]
    public void Qmc_BatchedAsk_WriteBeforeFirstSuggestion_StillUsesSearchSpaceOfRunningTrials(string write)
    {
        var study = Optuna.CreateStudy(sampler: new QMCSampler(seed: 5));
        var batch = Enumerable.Range(0, 4).Select(_ => study.Ask()).ToList();
        // Tag every trial before any of them suggests, the order a worker pool that labels its jobs produces.
        for (int k = 0; k < batch.Count; k++)
        {
            if (write == "user_attr")
                batch[k].SetUserAttr("job", (long)k);
            else
                batch[k].Report(k, 0);
        }
        var xs = batch.Select(t => t.SuggestFloat("x", -3, 3)).ToList();
        for (int k = 0; k < batch.Count; k++)
            study.Tell(batch[k], xs[k] * xs[k]);
        var last = study.Ask();
        double xl = last.SuggestFloat("x", -3, 3);
        study.Tell(last, xl * xl);

        study.Trials.Select(t => PythonRepr.FloatRepr((double)t.Params["x"]!))
            .Should().Equal("-1.668040973461563", "-3.0", "0.0", "1.5", "-1.5");
    }

    /// <summary>
    ///     QA-106: <c>QMCSampler.SampleIndependent</c> must fill the per-ask trial cache, as Optuna's
    ///     <c>sample_independent</c> does with <c>study._get_trials(deepcopy=False, states=_SUGGESTED_STATES,
    ///     use_cache=True)</c>. The port reads through <c>Study.GetTrialsForSampler</c>, which for the in-memory storage
    ///     is a zero-copy view of the live trial list (dce5885, 2026-11-09, the plan-14 TPE pass) and never fills the
    ///     cache. The cache is then filled later, by the next trial's <c>infer_relative_search_space</c>, and shows
    ///     parameters Optuna's older snapshot does not.
    /// </summary>
    /// <remarks>
    ///     <para>Until a trial finishes COMPLETE or PRUNED, QMC unions the distributions of the RUNNING trials it reads
    ///     from that cache, which <c>ask</c> and <c>tell</c> reset. In both interleavings below a reset is followed by an
    ///     independent draw of <c>x</c> for a trial that already suggested <c>k</c>. Optuna's draw fills the cache with
    ///     that trial's record as of <c>{k}</c>; the storage then writes <c>x</c> copy-on-write into a new record, so the
    ///     cached one never shows it, and trial 1's union is <c>{k}</c>: its <c>x</c> is drawn independently. The port's
    ///     cache is first filled by trial 1's own inference, after <c>x</c> was written, so the union is
    ///     <c>{k, x}</c> and trial 1 takes Sobol point 0. QA-31's mirroring cannot apply: Python's snapshot was taken
    ///     before the write, the port's after it.</para>
    ///     <para>Observed 2026-12-11, <c>QMCSampler(seed=1)</c>: Optuna 5.0.0 gives <c>k = 2</c>, the other trial's
    ///     <c>x = 0.4406489868843162</c> and trial 1's <c>x = -0.9997712503653102</c>; the port gives the same first two
    ///     and <c>-1.0</c>. Found by the QA run 4 API fuzzer (programs 193 and 258 of 300 with <c>QMCSampler</c>) and
    ///     shrunk with <c>bisect_qmc.py</c>. Only QMC reads RUNNING trials through the cache, so the other samplers that
    ///     use the zero-copy view (TPE, which reads finished trials only) cannot be affected. Only
    ///     <see cref="OptunaSharp.Storages.InMemoryStorage" /> (the default storage) has the zero-copy view: on a journal
    ///     file the port's reads fill the cache and match Optuna (the <c>ask</c> interleaving, checked the same day).</para>
    /// </remarks>
    /// <param name="reset">What resets the cache between the two suggestions: <c>tell</c> (trial 0 failed, three asks)
    ///     or <c>ask</c> (a third ask between trial 0's two suggestions).</param>
    [TestMethod]
    [OpenBugs]
    [DataRow("tell")]
    [DataRow("ask")]
    public void Qmc_IndependentDrawAfterCacheReset_FreezesTheSnapshotLikeOptuna(string reset)
    {
        var study = Optuna.CreateStudy(sampler: new QMCSampler(seed: 1));
        Trial early;
        Trial t1;
        long k;
        if (reset == "tell")
        {
            var t0 = study.Ask();
            t1 = study.Ask();
            early = study.Ask();
            k = early.SuggestInt("k", 0, 5);
            // A FAIL keeps QMC on the RUNNING union (only COMPLETE and PRUNED end it) and resets the cache.
            study.Tell(t0, state: TrialState.Fail);
        }
        else
        {
            early = study.Ask();
            t1 = study.Ask();
            k = early.SuggestInt("k", 0, 5);
            study.Ask();
        }
        // Optuna's independent draw fills the cache here, with the record that shows only k.
        double xEarly = early.SuggestFloat("x", -1, 1);
        double x1 = t1.SuggestFloat("x", -1, 1);

        new[] { k.ToString(), PythonRepr.FloatRepr(xEarly), PythonRepr.FloatRepr(x1) }
            .Should().Equal("2", "0.4406489868843162", "-0.9997712503653102");
    }
}
