using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers;

/// <summary>
///     Multi-objective sampler using the NSGA-II algorithm. Port of
///     <c>optuna/samplers/nsgaii/_sampler.py: NSGAIISampler</c>.
///
///     NSGA-II ("Nondominated Sorting Genetic Algorithm II") is a fast, elitist multi-objective
///     genetic algorithm. See <a href="https://doi.org/10.1109/4235.996017">Deb et al. (2002)</a>.
///
///     <para><b>Parity.</b> The default (<see cref="UniformCrossover" /> + no mutation object) path is
///     bit-exact against Optuna: uniform crossover copies parent values verbatim and mutated-away
///     parameters are resampled by the independent <see cref="RandomSampler" /> (both MT19937). Every
///     RNG draw runs through <see cref="LazyRandomState" />, and the generation / parent-cache system
///     attributes are byte-identical, so full study state matches. The arithmetic crossovers
///     (BLX-α/SBX/vSBX/SPX) stay bit-exact; <see cref="UNDXCrossover" /> is tolerance-bounded for
///     ≥2 numerical parameters (managed QR vs LAPACK — see its note) but keeps RNG lock-step.</para>
///
///     <para><b>Conditional parameters.</b> To optimize <i>conditional</i> (define-by-run, branch-defined)
///     hyperparameters — which otherwise fall out of the intersection search space and are resampled at
///     random on every trial — use <see cref="NSGAIIICptSampler" /> (NSGA-III-CPT), the OptunaSharp variant
///     that carries a <see cref="OptunaSharp.Samplers.NsgaiiiCpt.ConditionalParams" /> rule set. This sampler itself is a bit-exact Optuna
///     port with no such extension.</para>
/// </summary>
/// <seealso cref="NSGAIIICptSampler" />
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.NSGAIISampler.html">Official Optuna NSGAIISampler reference.</seealso>
public class NSGAIISampler : BaseGASampler
{
    private readonly RandomSampler _randomSampler;
    private readonly LazyRandomState _rng;
    private readonly IntersectionSearchSpace _searchSpace;

    private readonly Func<Study, List<FrozenTrial>, List<FrozenTrial>> _elitePopulationSelectionStrategy;
    private readonly Func<Study, OrderedDict<string, BaseDistribution>, List<FrozenTrial>, OrderedDict<string, object?>>
        _childGenerationStrategy;
    private readonly Action<Study, FrozenTrial, TrialState, IReadOnlyList<double>?> _afterTrialStrategy;

    /// <param name="populationSize">
    ///     Number of individuals (trials) in a generation. Must be &gt;= <c>crossover.NParents</c>
    ///     (3 for <see cref="UNDXCrossover" />/<see cref="SPXCrossover" />, else 2).
    /// </param>
    /// <param name="mutation">
    ///     Mutation applied when creating child individuals. If <c>null</c>, the parameter selected
    ///     for mutation is instead resampled independently using <see cref="RandomSampler" />.
    /// </param>
    /// <param name="mutationProb">
    ///     Probability of mutating each parameter. If <c>null</c>, <c>1 / len(parent.params)</c> is used.
    /// </param>
    /// <param name="crossover">
    ///     Crossover applied when creating child individuals. <see cref="UniformCrossover" /> is
    ///     always applied to categorical parameters, and by default to the others.
    /// </param>
    /// <param name="crossoverProb">Probability that a crossover occurs when creating a new individual.</param>
    /// <param name="swappingProb">Probability of swapping each parameter of the parents during crossover.</param>
    /// <param name="seed">Seed for random number generator.</param>
    /// <param name="constraintsFunc">
    ///     Deprecated (v5.0.0). Optional function computing objective constraints (a value strictly
    ///     larger than 0 means a constraint is violated). Handled by constrained domination.
    /// </param>
    /// <param name="elitePopulationSelectionStrategy">Experimental (v3.3.0). Overrides elite selection.</param>
    /// <param name="childGenerationStrategy">Experimental (v3.3.0). Overrides child generation.</param>
    /// <param name="afterTrialStrategy">Experimental (v3.3.0). Overrides the after-trial procedure.</param>
    /// <summary>Configures NSGA-II population selection, crossover, mutation, and trial-completion hooks.</summary>
    /// <exception cref="NumSharp.ValueError">Population size is below two or the crossover parent count, or a configured reproduction probability is invalid.</exception>
    public NSGAIISampler(
        int populationSize = 50,
        BaseMutation? mutation = null,
        double? mutationProb = null,
        BaseCrossover? crossover = null,
        double crossoverProb = 0.9,
        double swappingProb = 0.5,
        int? seed = null,
        Func<FrozenTrial, IEnumerable<double>>? constraintsFunc = null,
        Func<Study, List<FrozenTrial>, List<FrozenTrial>>? elitePopulationSelectionStrategy = null,
        Func<Study, OrderedDict<string, BaseDistribution>, List<FrozenTrial>, OrderedDict<string, object?>>?
            childGenerationStrategy = null,
        Action<Study, FrozenTrial, TrialState, IReadOnlyList<double>?>? afterTrialStrategy = null)
        : base(populationSize)
    {
        // TODO(ohta): Reconsider the default value of each parameter.
        if (populationSize < 2)
            throw new ValueError("`population_size` must be greater than or equal to 2.");

        if (constraintsFunc is not null)
        {
            string msg = string.Format(Deprecations.Template, "`constraints_func`", "5.0.0", "7.0.0");
            OptunaWarnings.Warn(
                $"{msg} Use `optuna.trial.Trial.set_constraint` instead.", WarningCategory.FutureWarning);
        }
        // Optuna raises an ExperimentalWarning (warn_experimental_argument) for after_trial_strategy,
        // child_generation_strategy and elite_population_selection_strategy. OptunaSharp targets the
        // Optuna 5.x surface and treats these as stable, so those warnings are intentionally omitted.

        crossover ??= new UniformCrossover(swappingProb);

        if (populationSize < crossover.NParents)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Using {crossover}," +
                $" the population size should be greater than or equal to {crossover.NParents}." +
                $" The specified `population_size` is {populationSize}."));

        _randomSampler = new RandomSampler(seed);
        _rng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();

        _elitePopulationSelectionStrategy = elitePopulationSelectionStrategy
            ?? new NSGAIIElitePopulationSelectionStrategy(populationSize, constraintsFunc).Select;
        _childGenerationStrategy = childGenerationStrategy
            ?? new NSGAIIChildGenerationStrategy(
                mutation, mutationProb, crossover, crossoverProb, swappingProb, constraintsFunc, _rng).Generate;
        _afterTrialStrategy = afterTrialStrategy
            ?? new NSGAIIAfterTrialStrategy(constraintsFunc).Call;
    }

    /// <inheritdoc />
    public override void ReseedRng()
    {
        _randomSampler.ReseedRng();
        // Python: self._rng.rng.seed(), fresh OS entropy: 128 bits through numpy's own key construction,
        // so concurrent workers never share a stream (THREADING.md §6.3).
        OsEntropySeed.Reseed(_rng.Rng);
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        var calculated = _searchSpace.Calculate(study);
        // Calculate returns a sorted dictionary of its own on every call. When none of its distributions is a single value
        // (the usual case) it already is the result, entry for entry, and is handed out instead of copied (2026-12-07 perf
        // pass); nothing else holds it.
        if (!HasSingleValueDistribution(calculated))
            return calculated;

        // Sized for the whole calculated space: this runs on every trial, and growing the result from empty reallocated
        // it several times for a few dozen parameters (plan 14).
        var searchSpace = new OrderedDict<string, BaseDistribution>(calculated.Count);
        foreach (var (name, distribution) in calculated)
        {
            // The untransform of _SearchSpaceTransform does not assume a single value, so single
            // value objects are sampled via sample_independent, not sample_relative.
            if (distribution.Single())
                continue;
            searchSpace[name] = distribution;
        }
        return searchSpace;
    }

    /// <summary>Whether any distribution of <paramref name="searchSpace" /> is a single value, which relative sampling skips.</summary>
    /// <param name="searchSpace">The calculated intersection search space.</param>
    /// <returns><c>true</c> when the relative search space must be a filtered copy.</returns>
    private static bool HasSingleValueDistribution(OrderedDict<string, BaseDistribution> searchSpace)
    {
        foreach (var (_, distribution) in searchSpace)
        {
            if (distribution.Single())
                return true;
        }
        return false;
    }

    /// <inheritdoc />
    public override List<FrozenTrial> SelectParent(Study study, int generation)
    {
        var combined = GetPopulation(study, generation - 1);
        combined.AddRange(GetParentPopulation(study, generation - 1));
        return _elitePopulationSelectionStrategy(study, combined);
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        int generation = GetTrialGeneration(study, trial);
        var parentPopulation = GetParentPopulation(study, generation);
        if (parentPopulation.Count == 0)
            return new OrderedDict<string, object?>();
        var child = _childGenerationStrategy(study, searchSpace, parentPopulation);
        // Two trials asked at once that draw the same parents and crossover mask, with no mutation, build one child;
        // generate again while a running trial holds it. Never redraws sequentially, so seeded runs match Optuna. When
        // every redraw is held (a population collapsed onto one point), the trial is sampled independently instead.
        // The redraw's arguments travel as a value tuple to a static lambda (2026-12-07 perf pass): a lambda capturing this
        // method's parameters allocated a closure at the method's entry on every trial, though a sequential run never redraws.
        return HandedOutChildren.Claim(study, trial, child,
                   (strategy: _childGenerationStrategy, study, searchSpace, parentPopulation),
                   static s => s.strategy(s.study, s.searchSpace, s.parentPopulation))
               ?? new OrderedDict<string, object?>();
    }

    /// <inheritdoc />
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        // Randomly sampled here: (1) a parameter in the initial/first generation, (2) a parameter to
        // mutate, (3) a parameter excluded from the intersection search space.
        return _randomSampler.SampleIndependent(study, trial, paramName, paramDistribution);
    }

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
    {
        _randomSampler.BeforeTrial(study, trial);
    }

    /// <inheritdoc />
    /// <exception cref="System.Exception">A configured after-trial or constraint callback fails; its exception propagates.</exception>
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        System.Diagnostics.Debug.Assert(
            state is TrialState.Complete or TrialState.Fail or TrialState.Pruned);
        HandedOutChildren.Forget(study, trial.Number);
        _afterTrialStrategy(study, trial, state, values);
        _randomSampler.AfterTrial(study, trial, state, values);
    }
}
