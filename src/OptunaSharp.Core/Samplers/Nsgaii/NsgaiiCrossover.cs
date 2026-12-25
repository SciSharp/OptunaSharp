using System;
using System.Collections.Generic;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers.Nsgaii;

/// <summary>
///     Port of <c>optuna/samplers/nsgaii/_crossover.py</c> — the crossover dispatcher that splits
///     the search space into numerical (fed to the <see cref="BaseCrossover" />) and categorical
///     (uniform crossover) parts, selects parents by binary tournament, and re-draws until the child
///     lands inside the search space. RNG draw order matches Optuna exactly.
/// </summary>
internal static class NsgaiiCrossover
{
    /// <summary>Selects parent trials and retries reproduction until the child is inside its distributions.</summary>
    /// <param name="crossover">Operator combining the selected numerical parent vectors.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="parentPopulation">Eligible parent trials from the current generation.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="swappingProb">Probability of taking a coordinate from the alternate parent.</param>
    /// <param name="dominates">Direction-aware dominance predicate used by parent selection.</param>
    /// <returns>External child parameter values inside the declared distributions.</returns>
    internal static OrderedDict<string, object?> PerformCrossover(
        BaseCrossover crossover,
        Study study,
        IReadOnlyList<FrozenTrial> parentPopulation,
        OrderedDict<string, BaseDistribution> searchSpace,
        NumPyRandom rng,
        double swappingProb,
        Func<FrozenTrial, FrozenTrial, IReadOnlyList<StudyDirection>, bool> dominates)
    {
        var (numericalSearchSpace, categoricalKeys) = SplitSearchSpace(searchSpace);

        SearchSpaceTransform? numericalTransform = null;
        // Uniform crossover only selects coordinates. The numerical bounds
        // matrix is unused on its short-row path.
        if (numericalSearchSpace.Count != 0 &&
            (crossover.GetType() != typeof(UniformCrossover) || numericalSearchSpace.Count > 128))
            numericalTransform = new SearchSpaceTransform(numericalSearchSpace);

        while (true)  // Repeat while parameters lie outside search space boundaries.
        {
            var parents = SelectParents(crossover, study, parentPopulation, rng, dominates);
            var childParams = TryCrossover(
                parents, crossover, study, rng, swappingProb,
                categoricalKeys, numericalSearchSpace, numericalTransform);

            if (IsContained(childParams, searchSpace))
                return childParams;
        }
    }

    /// <summary>Combines numerical and categorical parent coordinates into one candidate trial.</summary>
    /// <param name="parents">Selected parent individuals in crossover order.</param>
    /// <param name="crossover">Operator combining the selected numerical parent vectors.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="swappingProb">Probability of taking a coordinate from the alternate parent.</param>
    /// <param name="categoricalKeys">Categorical coordinates handled by uniform parent-value inheritance.</param>
    /// <param name="numericalSearchSpace">Numerical coordinates handled by the configured crossover.</param>
    /// <param name="numericalTransform">Transform for numerical parent vectors, or null when no numerical coordinates exist.</param>
    /// <returns>One candidate child in external parameter representation.</returns>
    private static OrderedDict<string, object?> TryCrossover(
        List<FrozenTrial> parents,
        BaseCrossover crossover,
        Study study,
        NumPyRandom rng,
        double swappingProb,
        string[] categoricalKeys,
        OrderedDict<string, BaseDistribution> numericalSearchSpace,
        SearchSpaceTransform? numericalTransform)
    {
        var childParams = new OrderedDict<string, object?>(categoricalKeys.Length + numericalSearchSpace.Count);
        InheritCategoricals(parents, categoricalKeys, rng, swappingProb, childParams);

        int n = numericalSearchSpace.Count;
        if (n == 0)
            return childParams;

        if (numericalTransform is null)
        {
            Span<double> first = stackalloc double[n];
            Span<double> second = stackalloc double[n];
            Span<double> child = stackalloc double[n];
            // Both parents must be read in order before consuming the mask.
            ReadNumericalRow(parents[0].Params, numericalSearchSpace, first);
            ReadNumericalRow(parents[1].Params, numericalSearchSpace, second);
            ((UniformCrossover)crossover).Combine(first, second, rng, child);
            int column = 0;
            foreach (var (name, distribution) in numericalSearchSpace)
                childParams[name] = SearchSpaceTransform.UntransformNumericalParam(
                    child[column++], distribution, transformLog: true);
            return childParams;
        }
        // The following is applied only for numerical parameters.
        // Optuna transforms each parent's numerical params ({p: parent.params[p] for p in numerical_search_space}). The
        // transform reads exactly those names from the parent's own params, so it is given them directly: no per-parent
        // dictionary copy and no NumSharp array per parent (plan 14), the same values in the same column order.
        var parentsNumerical = new double[parents.Count][];
        for (int i = 0; i < parents.Count; i++)
            parentsNumerical[i] = numericalTransform.TransformValues(parents[i].Params);

        var childNumericalArray = crossover.Crossover(
            parentsNumerical, rng, study, numericalTransform.RawBounds);
        // Read the crossover child as it is: the untransform Optuna applies, without wrapping the managed child in a
        // NumSharp array first.
        numericalTransform.UntransformInto(childNumericalArray, childParams);

        return childParams;
    }

    /// <summary>
    ///     Encodes one parent's numerical coordinates, applying the log transform where requested by the
    ///     distribution.
    /// </summary>
    /// <param name="parameters">Parent's parameter values in external representation.</param>
    /// <param name="space">Numerical distributions in crossover order.</param>
    /// <param name="row">Destination with one coordinate per numerical parameter.</param>
    /// <exception cref="System.ArgumentException">
    ///     The parent lacks a parameter required by the numerical search space.
    /// </exception>
    private static void ReadNumericalRow(IReadOnlyDictionary<string, object?> parameters,
        OrderedDict<string, BaseDistribution> space, Span<double> row)
    {
        int column = 0;
        foreach (var (name, distribution) in space)
        {
            if (!parameters.TryGetValue(name, out var value))
                throw new ArgumentException("Parameter configuration must contain all distributions.");
            row[column++] = SearchSpaceTransform.TransformNumericalParam(
                SearchSpaceTransform.PyFloatValue(value), distribution, transformLog: true);
        }
    }

    /// <summary>Chooses the distinct parents required by the crossover using dominance tournaments.</summary>
    /// <param name="crossover">Operator combining the selected numerical parent vectors.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="parentPopulation">Eligible parent trials from the current generation.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="dominates">Direction-aware dominance predicate used by parent selection.</param>
    /// <returns>The distinct trial parents required by the configured crossover.</returns>
    private static List<FrozenTrial> SelectParents(
        BaseCrossover crossover,
        Study study,
        IReadOnlyList<FrozenTrial> parentPopulation,
        NumPyRandom rng,
        Func<FrozenTrial, FrozenTrial, IReadOnlyList<StudyDirection>, bool> dominates)
    {
        var parents = new List<FrozenTrial>(crossover.NParents);
        int count = parentPopulation.Count;
        Span<int> indices = count <= 256 ? stackalloc int[count] : new int[count];
        for (int i = 0; i < crossover.NParents; i++)
        {
            // The first tournament indexes the population itself. Later ones index its
            // surviving positions in the same order as Optuna's filtered list.
            int first = (int)NumPyDraws.RandInt(rng, 0, count);
            int second = (int)NumPyDraws.RandInt(rng, 0, count);
            var a = parentPopulation[i == 0 ? first : indices[first]];
            var b = parentPopulation[i == 0 ? second : indices[second]];
            var parent = dominates(a, b, study.Directions) ? a : b;
            parents.Add(parent);

            if (i + 1 < crossover.NParents)
            {
                int kept = 0;
                for (int j = 0; j < count; j++)
                {
                    int position = i == 0 ? j : indices[j];
                    if (parentPopulation[position].TrialId != parent.TrialId)
                        indices[kept++] = position;
                }
                count = kept;
            }
        }
        return parents;
    }

    /// <summary>Checks whether every proposed external value belongs to its declared distribution.</summary>
    /// <param name="params">External parameter values recorded along the objective path.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <returns>True if every proposed value belongs to its distribution.</returns>
    private static bool IsContained(OrderedDict<string, object?> @params, OrderedDict<string, BaseDistribution> searchSpace)
    {
        foreach (var (paramName, param) in @params)
        {
            var distribution = searchSpace[paramName];
            if (!distribution.Contains(distribution.ToInternalRepr(param)))
                return false;
        }
        return true;
    }

    /// <summary>Keep numerical coordinates and categorical names in their respective search-space orders.</summary>
    /// <param name="searchSpace">Full search space in parameter insertion order.</param>
    /// <returns>An ordered numerical search space and the names of the categorical parameters.</returns>
    internal static (OrderedDict<string, BaseDistribution> Numerical, string[] Categorical) SplitSearchSpace(
        OrderedDict<string, BaseDistribution> searchSpace)
    {
        int n = 0;
        foreach (var (_, dist) in searchSpace)
            if (dist is FloatDistribution or IntDistribution)
                n++;

        // The transform only reads the space. An all-numerical study needs no second dictionary.
        if (n == searchSpace.Count)
            return (searchSpace, Array.Empty<string>());

        var numerical = new OrderedDict<string, BaseDistribution>(n);
        var categorical = new string[searchSpace.Count - n];
        int i = 0;
        foreach (var (key, dist) in searchSpace)
        {
            if (dist is FloatDistribution or IntDistribution)
                numerical[key] = dist;
            else
                categorical[i++] = key;
        }
        return (numerical, categorical);
    }

    /// <summary>Optuna's uniform categorical crossover between the first and last parents.</summary>
    /// <param name="parents">Ordered parents supplying the two source rows.</param>
    /// <param name="keys">Categorical names in draw order.</param>
    /// <param name="rng">Generator advanced once per key after both parents have been read.</param>
    /// <param name="swappingProb">
    ///     Draws below this threshold keep the first parent's value. Other draws select the last parent's value.
    /// </param>
    /// <param name="child">Destination for inherited categorical values.</param>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">
    ///     A selected parent lacks a required key. The generator has not yet advanced.
    /// </exception>
    internal static void InheritCategoricals(List<FrozenTrial> parents, string[] keys, NumPyRandom rng,
        double swappingProb, OrderedDict<string, object?> child)
    {
        if (keys.Length == 0)
            return;

        // Read both parent rows before drawing, including the values the mask will discard.
        // A missing value must still fail before the generator advances.
        var first = parents[0].Params;
        var last = parents[^1].Params;
        foreach (string key in keys)
            child[key] = first[key];
        var alternate = new object?[keys.Length];
        for (int i = 0; i < keys.Length; i++)
            alternate[i] = last[keys[i]];
        for (int i = 0; i < keys.Length; i++)
            if (NumPyDraws.Rand(rng) >= swappingProb)
                child[keys[i]] = alternate[i];
    }
}
