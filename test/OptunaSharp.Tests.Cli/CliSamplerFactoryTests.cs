using System;
using AwesomeAssertions;
using OptunaSharp.Cli;
using OptunaSharp.Samplers;

namespace OptunaSharp.Tests.Cli;

/// <summary>
///     Unit tests for the CLI's reflection sampler construction (<see cref="SamplerFactory" />, the port
///     of the <c>ask</c> command's <c>getattr(optuna.samplers, name)(**json.loads(kwargs))</c>).
/// </summary>
[TestClass]
public class CliSamplerFactoryTests
{
    [TestMethod]
    public void RandomSampler_NoKwargs_Constructs()
        => SamplerFactory.Create("RandomSampler", kwargsJson: null).Should().BeOfType<RandomSampler>();

    [TestMethod]
    public void RandomSampler_SeedKwarg_Constructs()
        => SamplerFactory.Create("RandomSampler", "{\"seed\": 0}").Should().BeOfType<RandomSampler>();

    [TestMethod]
    public void TPESampler_NoKwargs_Constructs()
        => SamplerFactory.Create("TPESampler", kwargsJson: null).Should().BeOfType<TPESampler>();

    [TestMethod]
    public void TPESampler_SeedKwarg_Constructs()
        => SamplerFactory.Create("TPESampler", "{\"seed\": 42}").Should().BeOfType<TPESampler>();

    [TestMethod]
    public void GridSampler_WithoutRequiredSearchSpace_Throws()
    {
        // GridSampler's constructor requires search_space (no default), which no kwarg supplies.
        Action act = () => SamplerFactory.Create("GridSampler", kwargsJson: null);
        act.Should().Throw<NumSharp.ValueError>();
    }

    [TestMethod]
    public void UnknownSampler_ThrowsAttributeError()
    {
        Action act = () => SamplerFactory.Create("NoSuchSampler", kwargsJson: null);
        act.Should().Throw<NumSharp.AttributeError>().WithMessage("*optuna.samplers*NoSuchSampler*");
    }

    [TestMethod]
    public void NonObjectKwargsJson_ThrowsValueError()
    {
        Action act = () => SamplerFactory.Create("RandomSampler", "[1, 2, 3]");
        act.Should().Throw<NumSharp.ValueError>();
    }

    /// <summary>
    ///     A keyword that names no constructor parameter raises Python's <c>TypeError</c>, naming the keyword (QA-95 of
    ///     <c>docs/qa/QA_RUN_2026-12-11.md</c>; it used to be a <c>ValueError</c> that listed every key).
    /// </summary>
    [TestMethod]
    public void UnmatchedKwarg_ThrowsTypeErrorNamingIt()
    {
        Action act = () => SamplerFactory.Create("RandomSampler", "{\"no_such_parameter\": 1}");
        act.Should().Throw<NumSharp.TypeError>()
            .WithMessage("RandomSampler.__init__() got an unexpected keyword argument 'no_such_parameter'");
    }

    /// <summary>
    ///     With several unknown keywords, the first one in the JSON object's order is named, as Python names the first
    ///     keyword it cannot bind; known keywords before it do not matter.
    /// </summary>
    [TestMethod]
    public void SeveralUnmatchedKwargs_TheFirstInOrderIsNamed()
    {
        Action act = () => SamplerFactory.Create("TPESampler", "{\"seed\": 1, \"n_startup_trial\": 5, \"bogus\": 2}");
        act.Should().Throw<NumSharp.TypeError>()
            .WithMessage("TPESampler.__init__() got an unexpected keyword argument 'n_startup_trial'");
    }

    /// <summary>
    ///     A keyword is known in either spelling the binding accepts: Python's snake_case or the C# parameter name.
    /// </summary>
    [TestMethod]
    public void KnownKwarg_InEitherSpelling_Constructs()
    {
        SamplerFactory.Create("TPESampler", "{\"n_startup_trials\": 5}").Should().BeOfType<TPESampler>();
        SamplerFactory.Create("TPESampler", "{\"nStartupTrials\": 5}").Should().BeOfType<TPESampler>();
    }

    /// <summary>
    ///     A known keyword whose value cannot bind (a string for an int seed) still fails with the port's
    ///     <c>ValueError</c>: only unknown keywords take Python's <c>TypeError</c> text.
    /// </summary>
    [TestMethod]
    public void KnownKwarg_WithUnbindableValue_ThrowsValueError()
    {
        Action act = () => SamplerFactory.Create("RandomSampler", "{\"seed\": \"not a number\"}");
        act.Should().Throw<NumSharp.ValueError>();
    }
}
