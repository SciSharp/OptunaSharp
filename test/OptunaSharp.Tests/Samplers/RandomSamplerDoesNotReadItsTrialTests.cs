using System.Collections.Generic;
using AwesomeAssertions;
using OptunaSharp.Distributions;
using OptunaSharp.Pruners;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     <see cref="Trial" />'s suggestion path passes its cached trial instead of a fresh <c>_get_latest_trial()</c> view to
///     a sampler of exactly <see cref="RandomSampler" />'s type when the pruner does not filter the study (2026-12-07 perf
///     pass): the view would be built and never read. These tests pin the two facts that rest on, so a change that makes
///     either read its argument fails here first.
/// </summary>
[TestClass]
public class RandomSamplerDoesNotReadItsTrialTests
{
    /// <summary>
    ///     <see cref="RandomSampler.SampleIndependent" /> never dereferences its study or its trial: with both null it draws
    ///     exactly what it draws with a real study and trial, value for value and stream position for stream position, for
    ///     every distribution kind.
    /// </summary>
    [TestMethod]
    public void SampleIndependent_ReadsNeitherItsStudyNorItsTrial()
    {
        var distributions = new List<BaseDistribution>
        {
            new FloatDistribution(-10, 10),
            new FloatDistribution(1e-5, 1e-1, log: true),
            new FloatDistribution(0.1, 0.9, step: 0.2),
            new IntDistribution(1, 100),
            new IntDistribution(1, 128, log: true),
            new IntDistribution(0, 20, step: 5),
            new CategoricalDistribution(new CategoricalChoice[] { "adam", "sgd", "rmsprop" }),
        };
        Study study = Optuna.CreateStudy();
        Trial trial = study.Ask();

        var withArguments = new RandomSampler(seed: 7);
        var withNulls = new RandomSampler(seed: 7);
        for (int round = 0; round < 25; round++)
        {
            foreach (var distribution in distributions)
            {
                object? expected = withArguments.SampleIndependent(study, trial.GetLatestTrial(), "p", distribution);
                object? actual = withNulls.SampleIndependent(null!, null!, "p", distribution);
                actual.Should().Be(expected, $"round {round}, {distribution}");
            }
        }
    }

    /// <summary>
    ///     A study with the default pruner and the random sampler suggests the same values whether or not the shortcut is
    ///     taken: a subclass of <see cref="RandomSampler" /> (which the exact-type test excludes, so it gets the view) and
    ///     the sampler itself draw the same studies, and the study filter of a non-filtering pruner is the study itself.
    /// </summary>
    [TestMethod]
    public void ShortcutAndViewPaths_SuggestTheSameValues()
    {
        static List<object?> Run(BaseSampler sampler)
        {
            var study = Optuna.CreateStudy(sampler: sampler, pruner: new MedianPruner());
            var values = new List<object?>();
            study.Optimize(t =>
            {
                double x = t.SuggestFloat("x", -5, 5);
                long n = t.SuggestInt("n", 0, 10);
                string c = t.SuggestCategorical("c", new[] { "a", "b", "c" });
                values.Add(x);
                values.Add(n);
                values.Add(c);
                return x * x + n + (c == "a" ? 1 : 0);
            }, nTrials: 30);
            return values;
        }

        new MedianPruner().FiltersStudy.Should().BeFalse("the shortcut applies only when the pruner does not filter");
        Run(new RandomSampler(seed: 11)).Should().Equal(Run(new ViewReadingRandomSampler(seed: 11)));
    }

    /// <summary>A <see cref="RandomSampler" /> subclass, so <see cref="Trial" /> hands it the view, which it checks it got.</summary>
    private sealed class ViewReadingRandomSampler : RandomSampler
    {
        /// <summary>Seeds the generator as the base sampler does.</summary>
        /// <param name="seed">The seed.</param>
        public ViewReadingRandomSampler(int seed) : base(seed: seed)
        {
        }

        /// <inheritdoc />
        public override object? SampleIndependent(
            Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
        {
            // The view the suggestion path builds is a running trial with this study's id; reading it proves it was built.
            trial.State.Should().Be(TrialState.Running);
            return base.SampleIndependent(study, trial, paramName, paramDistribution);
        }
    }
}
