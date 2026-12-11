// MOEA/D offspring generation — mate a pair of parents drawn from a subproblem's mating pool
// (neighborhood or whole population) into one child using the shared NSGA operators.
//
// Reference: Zhang & Li 2007; the operator plumbing mirrors pymoo's genetic mating (SBX + polynomial
// mutation, `pymoo/algorithms/moo/moead.py` uses SBX(prob=1, eta=20) + PM(eta=20)). MOEA/D is
// beyond-core; the operators are the same ones the NSGA-II family uses, so nothing is re-implemented.

using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.Nsgaii;

namespace OptunaSharp.Samplers.Moead;

/// <summary>
///     Produces one MOEA/D child from a mating pool: it draws <c>crossover.NParents</c> distinct parents
///     uniformly at random from the pool, applies the (numerical) <see cref="BaseCrossover" /> in the
///     transformed space and uniform crossover to categorical parameters, then mutates each numerical
///     parameter with probability <c>mutationProb</c> via the <see cref="BaseMutation" />. This reuses the
///     exact operator classes and transform the NSGA-II family uses; only the parent selection differs
///     (random from the neighborhood, as MOEA/D specifies, rather than binary tournament).
/// </summary>
internal static class MoeadOffspring
{
    /// <summary>Creates a bounded offspring from neighborhood parents using crossover and mutation.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <param name="matingPool">Trial population from which reproduction may select parents.</param>
    /// <param name="crossover">Operator combining the selected numerical parent vectors.</param>
    /// <param name="mutation">Numerical mutation operator used when an offspring coordinate is selected for mutation.</param>
    /// <param name="mutationProb">Per-parameter mutation probability; null selects the operator default.</param>
    /// <param name="swappingProb">Probability of taking a coordinate from the alternate parent.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <returns>External offspring parameter values produced by the configured reproduction strategy.</returns>
    internal static OrderedDict<string, object?> Generate(
        Study study,
        OrderedDict<string, BaseDistribution> searchSpace,
        IReadOnlyList<FrozenTrial> matingPool,
        BaseCrossover crossover,
        BaseMutation mutation,
        double? mutationProb,
        double swappingProb,
        NumPyRandom rng)
    {
        var parents = SelectParents(matingPool, crossover.NParents, rng);

        // Each part sized for its entries, and the child for every parameter (2026-12-07 perf pass: all three grew from
        // empty on every trial). Same entries, same order.
        int numericalCount = 0;
        foreach (var (_, value) in searchSpace)
        {
            if (value is FloatDistribution or IntDistribution)
                numericalCount++;
        }
        var numericalSearchSpace = new OrderedDict<string, BaseDistribution>(numericalCount);
        var categoricalSearchSpace = new OrderedDict<string, BaseDistribution>(searchSpace.Count - numericalCount);
        foreach (var (key, value) in searchSpace)
        {
            if (value is FloatDistribution or IntDistribution)
                numericalSearchSpace[key] = value;
            else
                categoricalSearchSpace[key] = value;
        }

        var childParams = new OrderedDict<string, object?>(searchSpace.Count);

        // Categorical: uniform crossover between the first and last selected parent (same rule the
        // NSGA-II crossover dispatcher uses for categorical parameters).
        if (categoricalSearchSpace.Count > 0)
        {
            var catKeys = categoricalSearchSpace.Keys.ToList();
            var parent0Cat = catKeys.Select(p => parents[0].Params[p]).ToArray();
            var parentLastCat = catKeys.Select(p => parents[^1].Params[p]).ToArray();
            var r = rng.rand(catKeys.Count).ToArray<double>();
            for (int j = 0; j < catKeys.Count; j++)
                childParams[catKeys[j]] = r[j] >= swappingProb ? parentLastCat[j] : parent0Cat[j];
        }

        // Numerical: transform each parent into the numerical search space, run the crossover operator
        // (bounded SBX by default → child stays in range), and untransform.
        if (numericalSearchSpace.Count > 0)
        {
            var transform = new SearchSpaceTransform(numericalSearchSpace);
            var parentsNumerical = new double[parents.Count][];
            // The transform reads exactly the numerical names from each parent's own params, the row this built for it
            // (2026-12-07 perf pass, as NSGA-II's crossover since plan 14): no per-parent dictionary and no NumSharp array,
            // the same values in the same column order (Transform is np.array(TransformValues(...))).
            for (int i = 0; i < parents.Count; i++)
            {
                parentsNumerical[i] = transform.TransformValues(parents[i].Params);
                // An enqueued (or added) out-of-range trial can be a parent; the operators need parents inside the box.
                ClampIntoBounds(parentsNumerical[i], transform.RawBounds);
            }

            var childNumericalArray = crossover.Crossover(parentsNumerical, rng, study, transform.RawBounds);
            // The crossover child read as it is: Untransform(NDArray) copies its float64 values out and untransforms
            // them with UntransformValues, so the values go there directly, without a NumSharp array around them.
            var childNumericalParams = transform.UntransformValues(childNumericalArray);
            foreach (var (k, v) in childNumericalParams)
                childParams[k] = v;
        }

        // Mutation: polynomial mutation on the numerical parameters (categoricals were set by uniform
        // crossover). Default per-parameter probability is 1 / len(params), as in the NSGA-II family.
        int nParams = childParams.Count;
        double prob = mutationProb ?? 1.0 / Math.Max(1.0, nParams);
        foreach (var key in numericalSearchSpace.Keys)
        {
            if (NumPyDraws.Rand(rng) >= prob)
                continue;
            var mutated = NsgaiiMutation.PerformMutation(
                mutation, rng, study, searchSpace[key], childParams[key]);
            if (mutated is not null)
                childParams[key] = mutated;
        }

        return childParams;
    }

    /// <summary>
    ///     Moves every transformed parent coordinate that lies outside its column's bounds onto the nearer bound, in
    ///     place, so the crossover and mutation operators only ever see parents inside the search box.
    /// </summary>
    /// <param name="row">One parent's transformed numerical coordinates, in the transform's column order; modified in place.</param>
    /// <param name="rawBounds">The transform's per-column <c>[low, high]</c> bounds, as handed to the crossover.</param>
    /// <remarks>
    ///     <para>
    ///         A parent lies outside the search space only when the user enqueued (or added) a trial whose values are out
    ///         of range, which Optuna allows with a "Fixed parameter ... is out of range" warning; such a trial completes
    ///         and joins MOEA/D's population. SBX assumes parents inside the box: for an outside parent its β turns
    ///         negative, a fractional power of a negative number is NaN, and the NaN child ended the study with
    ///         <c>ValueError: `nan` is invalid value.</c> (QA-93 of <c>docs/qa/QA_RUN_2026-12-11.md</c>: 12 of 30 seeds). The
    ///         NSGA-II family survives the same parent only because Optuna's <c>perform_crossover</c> redraws parents
    ///         until the child lies in the search space; MOEA/D mates once per child from its neighborhood, which keeps the
    ///         outside member, so it clamps the parent instead of redrawing.
    ///     </para>
    ///     <para>
    ///         A coordinate inside its bounds is left untouched, so a run whose parents are all in range (every run
    ///         without out-of-range enqueued trials) is bit-identical to one without this step. NaN, which only the log of
    ///         a non-positive value below a log distribution's positive <c>low</c> can produce, goes to the lower bound,
    ///         like <c>−inf</c> (the log of 0).
    ///     </para>
    /// </remarks>
    private static void ClampIntoBounds(double[] row, double[,] rawBounds)
    {
        for (int j = 0; j < row.Length; j++)
        {
            double low = rawBounds[j, 0], high = rawBounds[j, 1];
            double v = row[j];
            // Written as two comparisons rather than Math.Clamp so that NaN (which fails both) is caught explicitly.
            if (double.IsNaN(v) || v < low) row[j] = low;
            else if (v > high) row[j] = high;
        }
    }

    /// <summary>Draw <paramref name="nParents" /> distinct members of <paramref name="pool" /> uniformly at
    ///     random (repeats only if the pool is smaller than the requested count).</summary>
    /// <param name="pool">Eligible mating population.</param>
    /// <param name="nParents">Number of parents required for each mating.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <returns>The distinct trial parents required by the configured crossover.</returns>
    private static List<FrozenTrial> SelectParents(IReadOnlyList<FrozenTrial> pool, int nParents, NumPyRandom rng)
    {
        int n = pool.Count;
        var parents = new List<FrozenTrial>(nParents);
        var used = new HashSet<int>();
        for (int i = 0; i < nParents; i++)
        {
            int idx;
            if (used.Count >= n)
            {
                idx = (int)NumPyDraws.RandInt(rng, 0, n);   // pool exhausted: allow a repeat rather than loop forever
            }
            else
            {
                do { idx = (int)NumPyDraws.RandInt(rng, 0, n); } while (!used.Add(idx));
            }
            parents.Add(pool[idx]);
        }
        return parents;
    }
}
