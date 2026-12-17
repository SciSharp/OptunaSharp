using System;
using System.Collections.Generic;
using System.Globalization;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.AgeMoea;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers;

/// <summary>
///     Multi-objective sampler using AGE-MOEA-2 (Layer 2 of the AGE-MOEA-2 port). The Optuna-idiomatic
///     face of the algorithm — an ask/tell <see cref="BaseGASampler" /> that reconstructs the
///     population from completed trials exactly like <see cref="NSGAIISampler" />, but replaces
///     NSGA-II's rank + crowding-distance elite selection with AGE-MOEA-2's geometry-based
///     environmental selection (<see cref="AgeMoea2ElitePopulationSelectionStrategy" /> over
///     <see cref="AgeMoea.AgeMoea2Survival" />). Children are generated with SBX + polynomial mutation
///     over Optuna's transformed search space, so the sampler works across Optuna's full parameter
///     space (float / int / categorical); their parents come from Optuna's binary tournament on
///     domination alone, not from the paper's tournament on front rank and survival score, so the
///     score decides who survives but not who mates. For <i>conditional</i> (branch-defined) parameters
///     use <see cref="AgeMoea2CptSampler" /> (AGE-MOEA-2-CPT, this survival with NSGA-III-CPT's
///     conditional child generation) or <see cref="NSGAIIICptSampler" />; this sampler has no such
///     extension.
///
///     AGE-MOEA-2 (Panichella, GECCO 2022, doi:10.1145/3512290.3528732) is absent from Optuna core, so
///     — like LM-CMA and JANUS — this is a beyond-core sampler. <b>Scope of the parity guarantee:</b>
///     the byte-perfect, pymoo-faithful AGE-MOEA-2 lives in Layer 1
///     (<see cref="AgeMoea.AgeMoea2Optimizer" />, generation-by-generation bit-exact vs
///     <c>pymoo.minimize</c>). This Layer-2 sampler is validated <b>behaviorally</b>: it uses Optuna's
///     operators (a different RNG stream than pymoo's), so it is not pymoo-bit-exact — it brings
///     AGE-MOEA-2's survival to Optuna's define-by-run workflow. Unconstrained multi-objective.
/// </summary>
public class AgeMoea2Sampler : BaseGASampler
{
    private readonly RandomSampler _randomSampler;
    private readonly LazyRandomState _rng;
    private readonly IntersectionSearchSpace _searchSpace;

    private readonly AgeMoea2ElitePopulationSelectionStrategy _eliteStrategy;
    private readonly Func<Study, OrderedDict<string, BaseDistribution>, List<FrozenTrial>, OrderedDict<string, object?>>
        _childGenerationStrategy;
    private readonly Action<Study, FrozenTrial, TrialState, IReadOnlyList<double>?> _afterTrialStrategy;

    /// <param name="populationSize">Number of individuals (trials) per generation. Must be &gt;= 2.</param>
    /// <param name="mutation">
    ///     Mutation applied when creating children. Null selects <see cref="Nsgaii.PolynomialMutation" />
    ///     with <c>eta = 20</c>, AGE-MOEA-2's default mutation.
    /// </param>
    /// <param name="mutationProb">Per-parameter mutation probability. <c>null</c> ⇒ <c>1 / len(params)</c>.</param>
    /// <param name="crossover">Crossover applied when creating children. Defaults to <see cref="SBXCrossover" /> (<c>eta = 15</c>).</param>
    /// <param name="crossoverProb">Probability that a crossover occurs.</param>
    /// <param name="swappingProb">Probability of swapping each parameter during crossover.</param>
    /// <param name="seed">Seed for the random number generator.</param>
    /// <summary>Configures AGE-MOEA-2 survival and the genetic operators used to produce each generation.</summary>
    /// <exception cref="NumSharp.ValueError">Population size is below two or the crossover parent count, or a configured reproduction probability is invalid.</exception>
    public AgeMoea2Sampler(
        int populationSize = 50,
        BaseMutation? mutation = null,
        double? mutationProb = null,
        BaseCrossover? crossover = null,
        double crossoverProb = 0.9,
        double swappingProb = 0.5,
        int? seed = null)
        : base(populationSize)
    {
        if (populationSize < 2)
            throw new NumSharp.ValueError("`population_size` must be greater than or equal to 2.");

        mutation ??= new Nsgaii.PolynomialMutation(eta: 20.0);
        crossover ??= new SBXCrossover(eta: 15.0);

        if (populationSize < crossover.NParents)
            throw new NumSharp.ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Using {crossover}," +
                $" the population size should be greater than or equal to {crossover.NParents}." +
                $" The specified `population_size` is {populationSize}."));

        _randomSampler = new RandomSampler(seed);
        _rng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();

        _eliteStrategy = new AgeMoea2ElitePopulationSelectionStrategy(populationSize);
        _childGenerationStrategy = new NSGAIIChildGenerationStrategy(
            mutation, mutationProb, crossover, crossoverProb, swappingProb, null, _rng).Generate;
        _afterTrialStrategy = new NSGAIIAfterTrialStrategy(null).Call;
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
        // (the usual case) it already is the result, entry for entry, and is handed out instead of copied, as NSGA-II does
        // (2026-12-08 perf pass; nothing else holds it, see RelativeSearchSpaceFilter). Otherwise the copy is sized for the
        // whole calculated space instead of growing from empty on every trial.
        if (RelativeSearchSpaceFilter.HasNoSingleValue(calculated))
            return calculated;

        var searchSpace = new OrderedDict<string, BaseDistribution>(calculated.Count);
        foreach (var (name, distribution) in calculated)
        {
            if (distribution.Single())
                continue;
            searchSpace[name] = distribution;
        }
        return searchSpace;
    }

    /// <inheritdoc />
    public override List<FrozenTrial> SelectParent(Study study, int generation)
    {
        var combined = GetPopulation(study, generation - 1);
        combined.AddRange(GetParentPopulation(study, generation - 1));
        return _eliteStrategy.Select(study, combined);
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
        // generate again while a running trial holds it. Never redraws sequentially, so seeded runs (and the pymoo
        // parity) are unchanged. When every redraw is held, the trial is sampled independently instead.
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
        => _randomSampler.SampleIndependent(study, trial, paramName, paramDistribution);

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _randomSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    /// <exception cref="System.Exception">A configured after-trial or constraint callback fails; its exception propagates.</exception>
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        HandedOutChildren.Forget(study, trial.Number);
        _afterTrialStrategy(study, trial, state, values);
        _randomSampler.AfterTrial(study, trial, state, values);
    }
}
