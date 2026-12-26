using System;
using System.Linq;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Extensions;
using OptunaSharp.Pruners;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Visualization.Plotly;
using OptunaSharp.Visualization.Plotly.Extensions;

namespace OptunaSharp.Tests;

/// <summary>
///     Tests for the Microsoft.Extensions.DependencyInjection wire-up: the Core
///     <c>OptunaSharp.Extensions</c> composition root (sampler / pruner / storage + study factory) and the
///     Visualization.Plotly <see cref="IOptunaPlotlyVisualizer" /> facade. These prove the registrations
///     resolve the expected instances and that the study factory honors both the container's services and
///     Optuna's own defaults when a piece is left unregistered.
/// </summary>
[TestClass]
public class DependencyInjectionTests
{
    [TestMethod]
    public void AddOptunaStudyFactory_Composes_RegisteredSamplerStorageAndDefaultDirection()
    {
        var sampler = new RandomSampler(seed: 0);
        var storage = new InMemoryStorage();

        var provider = new ServiceCollection()
            .AddOptunaSampler(sampler)
            .AddOptunaStorage(storage)
            .AddOptunaStudyFactory(o => o.DefaultDirection = StudyDirection.Maximize)
            .BuildServiceProvider();

        // The abstractions resolve to the exact instances registered.
        provider.GetRequiredService<BaseSampler>().Should().BeSameAs(sampler);
        provider.GetRequiredService<BaseStorage>().Should().BeSameAs(storage);

        var factory = provider.GetRequiredService<IOptunaStudyFactory>();
        Study study = factory.CreateStudy();

        // The option default is applied when CreateStudy is called with no explicit direction.
        study.Direction.Should().Be(StudyDirection.Maximize);

        study.Optimize(t => t.SuggestFloat("x", -10, 10), nTrials: 5);
        study.Trials.Should().HaveCount(5);
    }

    [TestMethod]
    public void CreateStudy_ExplicitArguments_OverrideOptionDefaults()
    {
        var provider = new ServiceCollection()
            .AddOptunaStorage(new InMemoryStorage())
            .AddOptunaStudyFactory(o => o.DefaultDirection = StudyDirection.Maximize)
            .BuildServiceProvider();

        var factory = provider.GetRequiredService<IOptunaStudyFactory>();

        // An explicit direction argument wins over OptunaStudyOptions.DefaultDirection.
        Study study = factory.CreateStudy(direction: StudyDirection.Minimize);
        study.Direction.Should().Be(StudyDirection.Minimize);
    }

    [TestMethod]
    public void AddOptunaStudyFactory_WithoutRegistrations_UsesOptunaDefaults()
    {
        // No sampler / pruner / storage registered: the factory must fall back to Optuna's own defaults
        // (in-memory storage, single-objective minimize) rather than throwing.
        var provider = new ServiceCollection()
            .AddOptunaStudyFactory()
            .BuildServiceProvider();

        Study study = provider.GetRequiredService<IOptunaStudyFactory>().CreateStudy();

        study.Should().NotBeNull();
        study.Direction.Should().Be(StudyDirection.Minimize);

        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 3);
        study.Trials.Should().HaveCount(3);
    }

    [TestMethod]
    public void AddOptunaSampler_Factory_HonorsTransientLifetime()
    {
        var provider = new ServiceCollection()
            .AddOptunaSampler(_ => new RandomSampler(seed: 1), ServiceLifetime.Transient)
            .BuildServiceProvider();

        // A transient registration yields a fresh sampler per resolution.
        var first = provider.GetRequiredService<BaseSampler>();
        var second = provider.GetRequiredService<BaseSampler>();
        first.Should().NotBeSameAs(second);
    }

    /// <summary>
    ///     Regression for the shared-sampler default: the sampler and pruner factory registrations default to
    ///     transient, so two studies built by the study factory never share a sampler or a pruner. Both hold
    ///     per-study state, and a Python <c>create_study()</c> builds its own default sampler per call.
    /// </summary>
    [TestMethod]
    public void StudyFactory_DefaultFactoryRegistrations_GiveEachStudyItsOwnSamplerAndPruner()
    {
        var services = new ServiceCollection()
            .AddOptunaSampler(_ => new RandomSampler(seed: 1))
            .AddOptunaPruner(_ => new MedianPruner())
            .AddOptunaStudyFactory();

        services.Single(d => d.ServiceType == typeof(BaseSampler)).Lifetime.Should().Be(ServiceLifetime.Transient);
        services.Single(d => d.ServiceType == typeof(BasePruner)).Lifetime.Should().Be(ServiceLifetime.Transient);

        using var provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateScopes = true, ValidateOnBuild = true });
        var factory = provider.GetRequiredService<IOptunaStudyFactory>();
        Study first = factory.CreateStudy();
        Study second = factory.CreateStudy();

        first.Sampler.Should().NotBeSameAs(second.Sampler);
        first.Pruner.Should().NotBeSameAs(second.Pruner);
    }

    /// <summary>
    ///     Regression for the root-provider factory: resolved inside a scope, the study factory takes a scoped
    ///     sampler and storage from that scope. The singleton factory resolved them from the root, which
    ///     scope validation rejects ("Cannot resolve scoped service … from root provider") and which, without
    ///     validation, turned the scoped registrations into application-wide singletons.
    /// </summary>
    [TestMethod]
    public void StudyFactory_ResolvedInScope_UsesThatScopesRegistrations()
    {
        var services = new ServiceCollection()
            .AddOptunaSampler(_ => new RandomSampler(seed: 2), ServiceLifetime.Scoped)
            .AddOptunaStorage(_ => new InMemoryStorage(), ServiceLifetime.Scoped)
            .AddOptunaStudyFactory();
        services.Single(d => d.ServiceType == typeof(IOptunaStudyFactory)).Lifetime
            .Should().Be(ServiceLifetime.Transient);

        using var provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateScopes = true, ValidateOnBuild = true });
        using var scope = provider.CreateScope();
        Study study = scope.ServiceProvider.GetRequiredService<IOptunaStudyFactory>().CreateStudy(studyName: "scoped");

        study.Sampler.Should().BeSameAs(scope.ServiceProvider.GetRequiredService<BaseSampler>());
        scope.ServiceProvider.GetRequiredService<BaseStorage>().GetAllStudies()
            .Should().ContainSingle(s => s.StudyName == "scoped");

        // Another scope has its own storage, which the first scope's study never touched.
        using var otherScope = provider.CreateScope();
        otherScope.ServiceProvider.GetRequiredService<BaseStorage>().GetAllStudies().Should().BeEmpty();
    }

    /// <summary>
    ///     An application with two databases gives each a key, and a study factory with the same key builds its studies there. What has no registration of
    ///     that key comes from the ones without a key.
    /// </summary>
    [TestMethod]
    public void AKeyedStudyFactory_UsesTheServicesOfItsKey()
    {
        var reports = new InMemoryStorage();
        var trials = new InMemoryStorage();
        var shared = new InMemoryStorage();
        var sampler = new RandomSampler(seed: 1);
        using ServiceProvider provider = new ServiceCollection()
            .AddKeyedSingleton<BaseStorage>("reports", reports)
            .AddKeyedSingleton<BaseStorage>("trials", trials)
            .AddKeyedSingleton<BaseSampler>("trials", sampler)
            .AddOptunaStorage(shared)
            .AddOptunaPruner(new NopPruner())
            .AddOptunaStudyFactory()
            .AddKeyedOptunaStudyFactory("reports", o => o.DefaultDirection = StudyDirection.Maximize)
            .AddKeyedOptunaStudyFactory("reports", o => o.DefaultDirection = StudyDirection.Minimize)
            .AddKeyedOptunaStudyFactory("trials")
            .AddKeyedOptunaStudyFactory("neither")
            .BuildServiceProvider(validateScopes: true);

        Study report = provider.GetRequiredKeyedService<IOptunaStudyFactory>("reports").CreateStudy("r");
        Study trial = provider.GetRequiredKeyedService<IOptunaStudyFactory>("trials").CreateStudy("t");
        provider.GetRequiredKeyedService<IOptunaStudyFactory>("neither").CreateStudy("n");
        provider.GetRequiredService<IOptunaStudyFactory>().CreateStudy("u");

        reports.GetAllStudies().Select(s => s.StudyName).Should().Equal("r");
        trials.GetAllStudies().Select(s => s.StudyName).Should().Equal("t");
        shared.GetAllStudies().Select(s => s.StudyName).Should().Equal("n", "u");
        report.Direction.Should().Be(StudyDirection.Maximize, "the first registration of a key counts");
        trial.Sampler.Should().BeSameAs(sampler);
        report.Sampler.Should().NotBeSameAs(sampler);
        trial.Pruner.Should().BeOfType<NopPruner>();

        // Without a key it is the ordinary factory.
        new ServiceCollection().AddKeyedOptunaStudyFactory(null).BuildServiceProvider().GetRequiredService<IOptunaStudyFactory>().Should().NotBeNull();
    }

    /// <summary>
    ///     What the packages register is built once for each application or scope, whichever of its types is asked for, and once for every call of an
    ///     <c>Add…</c> method. Building that fails is tried again, because a database may only have been away for a moment.
    /// </summary>
    /// <param name="lifetime">The lifetime of both registrations.</param>
    [TestMethod]
    [DataRow(ServiceLifetime.Singleton)]
    [DataRow(ServiceLifetime.Scoped)]
    [DataRow(ServiceLifetime.Transient)]
    public void EveryRegistration_HasAnObjectOfItsOwn(ServiceLifetime lifetime)
    {
        int failures = 1;
        var services = new ServiceCollection();
        services.AddShared<ThrowawayStorage>(
            _ => failures-- > 0 ? throw new TimeoutException("the database is away") : new ThrowawayStorage("a"), lifetime, typeof(BaseStorage));
        services.AddShared<ThrowawayStorage>(_ => new ThrowawayStorage("b"), lifetime, typeof(BaseStorage));
        using ServiceProvider provider = services.BuildServiceProvider(validateScopes: true);
        ThrowawayStorage[] all;
        using (IServiceScope scope = provider.CreateScope())
        {
            IServiceProvider sp = scope.ServiceProvider;
            ((Action)(() => _ = sp.GetServices<BaseStorage>().ToList())).Should().Throw<TimeoutException>();
            all = sp.GetServices<BaseStorage>().Cast<ThrowawayStorage>().ToArray();
            all.Select(s => s.Name).Should().Equal("a", "b");
            if (lifetime == ServiceLifetime.Transient)
                sp.GetServices<ThrowawayStorage>().Should().NotIntersectWith(all);
            else
                sp.GetServices<ThrowawayStorage>().Should().Equal(all);
            using IServiceScope second = provider.CreateScope();
            (second.ServiceProvider.GetServices<BaseStorage>().First() == all[0]).Should().Be(lifetime == ServiceLifetime.Singleton);
        }
        all.Should().OnlyContain(s => s.Disposed == (lifetime != ServiceLifetime.Singleton), "a scope disposes what it has built");
        provider.Dispose();
        all.Should().OnlyContain(s => s.Disposed);
    }

    /// <summary>A storage that tells whether it was disposed.</summary>
    /// <param name="name">Tells two of them apart.</param>
    private sealed class ThrowawayStorage(string name) : InMemoryStorage, IDisposable
    {
        /// <summary>Its name.</summary>
        public string Name => name;

        /// <summary>Whether the container has disposed it.</summary>
        public bool Disposed { get; private set; }

        /// <inheritdoc />
        public void Dispose() => Disposed = true;
    }

    [TestMethod]
    public void AddOptunaPlotlyVisualization_Registers_FacadeAndDefaultCustomization()
    {
        var customization = new PlotlyChartCustomization();

        var provider = new ServiceCollection()
            .AddOptunaPlotlyVisualization(customization)
            .BuildServiceProvider();

        var visualizer = provider.GetRequiredService<IOptunaPlotlyVisualizer>();
        visualizer.DefaultCustomization.Should().BeSameAs(customization);

        // The default customization is separately resolvable.
        provider.GetRequiredService<PlotlyChartCustomization>().Should().BeSameAs(customization);

        // The facade produces a real figure over a completed study.
        var study = Optuna.CreateStudy();
        study.Optimize(t => t.SuggestFloat("x", -1, 1), nTrials: 4);
        visualizer.PlotOptimizationHistory(study).Should().NotBeNull();
    }

    [TestMethod]
    public void AddOptunaPlotlyVisualization_WithoutCustomization_ResolvesFacade()
    {
        var provider = new ServiceCollection()
            .AddOptunaPlotlyVisualization()
            .BuildServiceProvider();

        var visualizer = provider.GetRequiredService<IOptunaPlotlyVisualizer>();
        visualizer.DefaultCustomization.Should().BeNull();
    }
}
