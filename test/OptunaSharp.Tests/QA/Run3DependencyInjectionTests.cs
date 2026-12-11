using System;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Extensions;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Dependency-injection behavior from the 2026-12-11 QA run (<c>docs/qa/QA_RUN_2026-12-11.md</c>, QA-97): the factory
///     can build one study after another when the sampler is registered the way the documentation now shows (a factory,
///     transient by default), and a sampler registered as an instance serves one study only, exactly as one Optuna sampler
///     object does.
/// </summary>
/// <remarks>
///     QA-97 found that <see cref="OptunaServiceCollectionExtensions" />' class example registered a sampler instance and
///     then built studies by name, and that the instance overload's note allowed sharing "unless exactly one study uses the
///     container at a time": both were wrong, since sequential studies fail too. Optuna 5.0.0 fails identically (one
///     <c>TPESampler</c> or <c>CmaEsSampler</c> passed to two <c>create_study</c> calls on one storage: the second study's
///     first trial raises <c>ValueError: `IntersectionSearchSpace` cannot handle multiple studies.</c>), so the fix is the
///     documentation and the example, not the sampler.
/// </remarks>
[TestClass]
public class Run3DependencyInjectionTests
{
    /// <summary>
    ///     Builds a container with the given sampler registration, a shared in-memory storage and the study factory, and runs
    ///     two studies one after the other, 15 trials each.
    /// </summary>
    /// <param name="register">Registers the sampler on the service collection.</param>
    /// <returns>Per study (<c>run-42</c>, then <c>run-43</c>): the exception its optimize loop threw (null if none) and
    ///     the study itself, whose trials stay readable after the container is disposed (the storage instance is
    ///     referenced by the study).</returns>
    /// <remarks>
    ///     The logger is silenced for the run because a failing trial logs a stack trace, and restored afterwards: it is
    ///     process-wide state other tests rely on.
    /// </remarks>
    private static (Exception? Error, Study Study)[] RunTwoStudies(Action<IServiceCollection> register)
    {
        var services = new ServiceCollection();
        register(services);
        services.AddOptunaStorage(new InMemoryStorage());
        services.AddOptunaStudyFactory(o => o.DefaultDirection = StudyDirection.Maximize);
        using var provider = services.BuildServiceProvider();
        var factory = provider.GetRequiredService<IOptunaStudyFactory>();

        var results = new (Exception? Error, Study Study)[2];
        int verbosity = OptunaLogging.GetVerbosity();
        OptunaLogging.SetVerbosity(LogLevel.Critical);
        try
        {
            string[] names = { "run-42", "run-43" };
            for (int i = 0; i < names.Length; i++)
            {
                var study = factory.CreateStudy(names[i]);
                Exception? error = null;
                try
                {
                    study.Optimize(
                        t => -Math.Pow(t.SuggestFloat("x", -1, 1), 2) - Math.Pow(t.SuggestFloat("y", -1, 1), 2), nTrials: 15);
                }
                catch (Exception e)
                {
                    error = e;
                }
                results[i] = (error, study);
            }
        }
        finally
        {
            OptunaLogging.SetVerbosity(verbosity);
        }
        return results;
    }

    /// <summary>
    ///     The wiring <see cref="OptunaServiceCollectionExtensions" />' class example now shows (a sampler factory, transient
    ///     by default, a shared storage, the study factory) builds a second study after the first one has finished.
    /// </summary>
    /// <param name="samplerKind"><c>tpe</c> (the example's <c>TPESampler(seed: 0)</c>) or <c>cmaes</c>.</param>
    [TestMethod]
    [DataRow("tpe")]
    [DataRow("cmaes")]
    public void FactoryRegisteredSampler_FactoryBuildsConsecutiveStudies(string samplerKind)
    {
        var results = RunTwoStudies(s => s.AddOptunaSampler(
            _ => samplerKind == "tpe" ? new TPESampler(seed: 0) : new CmaEsSampler(seed: 0)));

        foreach (var (error, study) in results)
        {
            error.Should().BeNull("every study gets a sampler of its own");
            study.Trials.Count.Should().Be(15);
        }
    }

    /// <summary>
    ///     A sampler registered as an instance serves one study: the second study the factory builds fails its first
    ///     relative sample with Optuna's own error, as the instance overload now documents.
    /// </summary>
    /// <param name="samplerKind"><c>tpe</c> (multivariate by default for one objective) or <c>cmaes</c>.</param>
    /// <remarks>
    ///     Measured against Optuna 5.0.0 on 2026-12-11: the first study completes 15 trials; the second study's trial 0
    ///     computes its relative search space at its first suggest (TPE and CMA-ES both ask the intersection search space
    ///     before any trial has completed), raises <c>ValueError: `IntersectionSearchSpace` cannot handle multiple
    ///     studies.</c>, is stored as FAIL, and the error ends the optimize loop, leaving one trial. The port does the same.
    /// </remarks>
    [TestMethod]
    [DataRow("tpe")]
    [DataRow("cmaes")]
    public void InstanceRegisteredSampler_SecondStudyFailsAsInOptuna(string samplerKind)
    {
        var results = RunTwoStudies(s => s.AddOptunaSampler(
            samplerKind == "tpe" ? new TPESampler(seed: 0) : new CmaEsSampler(seed: 0)));

        results[0].Error.Should().BeNull("the first study is the one the shared sampler serves");
        results[0].Study.Trials.Count.Should().Be(15);
        results[1].Error.Should().BeOfType<NumSharp.ValueError>()
            .Which.Message.Should().Be("`IntersectionSearchSpace` cannot handle multiple studies.");
        results[1].Study.Trials.Should().ContainSingle()
            .Which.State.Should().Be(TrialState.Fail, "Optuna stores the trial whose suggest raised as FAIL");
    }
}
