using System;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Extensions;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Dependency-injection bug found by the 2026-12-11 QA run (<c>docs/qa/QA_RUN_2026-12-11.md</c>, QA-97). The test
///     fails today and passes once fixed (the factory isolates a registered sampler per study, or the instance overload
///     is documented as single-study and the class example stops using it), at which point its <c>[OpenBugs]</c>
///     attribute should be removed.
/// </summary>
[TestClass]
public class Run3DependencyInjectionBugTests
{
    /// <summary>
    ///     QA-97: the wiring <see cref="OptunaServiceCollectionExtensions" />' own class example shows
    ///     (<c>AddOptunaSampler(new TPESampler(seed: 0))</c>, a shared storage, <c>AddOptunaStudyFactory</c>) must let
    ///     the factory build a second study after the first one has finished. Today the second study's first relative
    ///     sample throws <c>ValueError: `IntersectionSearchSpace` cannot handle multiple studies.</c>
    /// </summary>
    /// <param name="samplerKind"><c>tpe</c> (the class example's <c>TPESampler(seed: 0)</c>) or <c>cmaes</c>.</param>
    /// <remarks>
    ///     <para>
    ///         An instance registration is a singleton, so both studies get the same sampler object. The sampler's
    ///         <c>IntersectionSearchSpace</c> remembers the first study's id and refuses any other study in the same
    ///         storage, exactly as Optuna's does when one sampler object serves two studies. Optuna has no factory that
    ///         hands one sampler to many studies, though; this DI layer does, and its documentation promises otherwise:
    ///         the overload's footgun note says to prefer the transient factory overload "unless exactly one study uses the
    ///         container at a time", and here the studies run one after another. The class-level example registers exactly
    ///         this overload and then calls <c>CreateStudy("run-42")</c>, which implies more runs. TPE is affected because
    ///         Optuna 5's single-objective TPE samples multivariately, through that search space; CMA-ES and GP are affected
    ///         the same way. The transient overload, <c>AddOptunaSampler(_ =&gt; new TPESampler(seed: 0))</c>, runs both
    ///         studies.
    ///     </para>
    ///     <para>
    ///         Measured on <c>9c55c23</c>: <c>run-42</c> completes 15 trials, <c>run-43</c> fails after 1 trial (its first
    ///         startup trial is independent) for both samplers.
    ///     </para>
    ///     <para>
    ///         Known since the third pre-release review (2026-10-28, <c>notes/release-review-2026-10-28-pass3.md</c> in the
    ///         catalog, "New LOW / NIT"): the class example registers one sampler for every study and the second study
    ///         fails. That review also measured that with a fresh in-memory storage per study, CMA-ES silently stays at
    ///         generation 0, as Python does. Nothing changed since and no test pinned it; this one does.
    ///     </para>
    /// </remarks>
    [TestMethod]
    [OpenBugs]
    [DataRow("tpe")]
    [DataRow("cmaes")]
    public void InstanceRegisteredSampler_FactoryBuildsASecondStudy(string samplerKind)
    {
        var services = new ServiceCollection();
        services.AddOptunaSampler(samplerKind == "tpe" ? new TPESampler(seed: 0) : new CmaEsSampler(seed: 0));
        services.AddOptunaStorage(new InMemoryStorage());
        services.AddOptunaStudyFactory(o => o.DefaultDirection = StudyDirection.Maximize);
        using var provider = services.BuildServiceProvider();
        var factory = provider.GetRequiredService<IOptunaStudyFactory>();

        int verbosity = OptunaLogging.GetVerbosity();
        OptunaLogging.SetVerbosity(LogLevel.Critical);
        try
        {
            foreach (var name in new[] { "run-42", "run-43" })
            {
                var study = factory.CreateStudy(name);
                Action run = () => study.Optimize(
                    t => -Math.Pow(t.SuggestFloat("x", -1, 1), 2) - Math.Pow(t.SuggestFloat("y", -1, 1), 2), nTrials: 15);

                run.Should().NotThrow($"study {name} runs after the previous one finished, one study at a time");
                study.Trials.Count.Should().Be(15);
            }
        }
        finally
        {
            // Global logging state: always restore it, or later tests log at the wrong level.
            OptunaLogging.SetVerbosity(verbosity);
        }
    }
}
