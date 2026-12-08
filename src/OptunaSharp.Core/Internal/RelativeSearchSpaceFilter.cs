using OptunaSharp.Collections;
using OptunaSharp.Distributions;

namespace OptunaSharp.Internal;

/// <summary>
///     Tests a relative sampler uses to hand out its calculated intersection search space as its relative search space
///     when the filter it applies would keep every entry (2026-12-08 perf pass), instead of copying it into a new
///     dictionary on every trial.
/// </summary>
/// <remarks>
///     <para>
///         <b>When the shortcut is sound.</b> <see cref="SearchSpace.IntersectionSearchSpace.Calculate" /> returns a new
///         sorted dictionary on every call that nothing else holds, so a sampler whose filter keeps every entry may return
///         that dictionary itself: the same entries, in the same order, the same distribution objects, so every seeded
///         result is unchanged. A search-space type whose <c>Calculate</c> hands out a cached or shared dictionary must
///         not use it (the result could then be changed by its caller, or change under it).
///     </para>
///     <para>
///         <b>Why it matters.</b> <see cref="Samplers.BaseSampler.InferRelativeSearchSpace" /> runs once per trial, and
///         the copy, grown entry by entry from an empty dictionary, reallocated its entry array several times for a few
///         dozen parameters: in a 3,000-trial, 40-parameter NSGA-III study that copy was the largest single allocation
///         site (about a tenth of the study's bytes). NSGA-II and MOEA/D took the same shortcut on 2026-12-07.
///     </para>
/// </remarks>
internal static class RelativeSearchSpaceFilter
{
    /// <summary>
    ///     Whether no distribution of <paramref name="searchSpace" /> is a single value, so a filter that skips single
    ///     values keeps every entry.
    /// </summary>
    /// <param name="searchSpace">The calculated intersection search space.</param>
    /// <returns><c>true</c> when the calculated space already is the relative search space.</returns>
    internal static bool HasNoSingleValue(OrderedDict<string, BaseDistribution> searchSpace)
    {
        foreach (var entry in searchSpace)
        {
            if (entry.Value.Single())
                return false;
        }
        return true;
    }

    /// <summary>
    ///     Whether every distribution of <paramref name="searchSpace" /> is a <see cref="FloatDistribution" /> or an
    ///     <see cref="IntDistribution" /> with more than one value, so a filter that skips single values and every other
    ///     distribution type keeps every entry.
    /// </summary>
    /// <param name="searchSpace">The calculated intersection search space.</param>
    /// <returns><c>true</c> when the calculated space already is the relative search space.</returns>
    internal static bool IsAllNumericMultiValued(OrderedDict<string, BaseDistribution> searchSpace)
    {
        foreach (var entry in searchSpace)
        {
            BaseDistribution distribution = entry.Value;
            // The same two tests, in the same order, as the samplers' own filters: Single() first, then the type.
            if (distribution.Single())
                return false;
            if (distribution is not FloatDistribution && distribution is not IntDistribution)
                return false;
        }
        return true;
    }
}
