using System;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.Nsgaii;

/// <summary>
///     Port of <c>optuna/samplers/nsgaii/_mutation.py: perform_mutation</c>. Applies a mutation to a
///     single numerical parameter in the transformed space and clips it back into range; returns
///     <c>null</c> for categorical parameters (which are then resampled independently).
/// </summary>
internal static class NsgaiiMutation
{
    /// <summary>Mutate a private child in parameter order, dropping coordinates that require independent sampling.</summary>
    /// <param name="child">Private parameter map that may be modified in place.</param>
    /// <param name="searchSpace">Distributions supplied to the mutation operator.</param>
    /// <param name="mutation">Optional mutation operator. Without one, a selected coordinate is dropped.</param>
    /// <param name="probability">Per-coordinate probability of attempting mutation.</param>
    /// <param name="rng">Generator shared by the selection draws and any custom mutation calls.</param>
    /// <param name="study">Study supplied to the mutation operator.</param>
    /// <returns>The updated child or a replacement map containing only the retained coordinates.</returns>
    /// <exception cref="System.Exception">
    ///     Exceptions from a custom mutation operator propagate to the caller.
    /// </exception>
    internal static OrderedDict<string, object?> Apply(OrderedDict<string, object?> child,
        OrderedDict<string, BaseDistribution> searchSpace, BaseMutation? mutation, double probability,
        NumPyRandom rng, Study study)
    {
        int count = child.Count;
        if (count == 0)
            return child;

        if (mutation is null)
        {
            // No mutation draws can intervene, so these uniforms form one contiguous
            // block. Keep the existing child for the common zero or one deletion.
            Span<double> draws = count <= 256 ? stackalloc double[count] : new double[count];
            NumPyDraws.RandomSample(rng, draws);
            int dropped = 0, last = -1;
            for (int i = 0; i < count; i++)
                if (draws[i] < probability)
                {
                    dropped++;
                    last = i;
                }
            if (dropped <= 1)
            {
                if (dropped == 1)
                    child.RemoveAt(last);
                return child;
            }

            // Avoid repeated shifting when many entries are dropped.
            var kept = new OrderedDict<string, object?>(count - dropped);
            for (int i = 0; i < count; i++)
                if (draws[i] >= probability)
                {
                    var entry = child.GetAt(i);
                    kept.Add(entry.Key, entry.Value);
                }
            return kept;
        }

        // A custom operator can draw from the same generator. Keep its call
        // between the two mask draws that originally surrounded it.
        OrderedDict<string, object?>? keptAfterDrop = null;
        for (int i = 0; i < count; i++)
        {
            var (name, value) = child.GetAt(i);
            if (!(NumPyDraws.Rand(rng) >= probability))
            {
                value = PerformMutation(mutation, rng, study, searchSpace[name], value);
                if (value is null)
                {
                    // Categorical mutation drops the coordinate. Copy the prefix
                    // only on the first drop, keeping subsequent appends linear.
                    if (keptAfterDrop is null)
                    {
                        keptAfterDrop = new OrderedDict<string, object?>(count - 1);
                        for (int j = 0; j < i; j++)
                        {
                            var entry = child.GetAt(j);
                            keptAfterDrop.Add(entry.Key, entry.Value);
                        }
                    }
                    continue;
                }
                if (keptAfterDrop is null)
                    child.SetAt(i, value);
            }
            keptAfterDrop?.Add(name, value);
        }
        return keptAfterDrop ?? child;
    }

    /// <summary>Transforms one parameter, applies numerical mutation, and restores its external representation.</summary>
    /// <param name="mutation">Numerical mutation operator used when an offspring coordinate is selected for mutation.</param>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="distribution">Distribution defining the coordinate being transformed or mutated.</param>
    /// <param name="value">External parameter value before mutation.</param>
    /// <returns>The mutated external parameter value.</returns>
    internal static object? PerformMutation(
        BaseMutation mutation, NumPyRandom rng, Study study, BaseDistribution distribution, object? value)
    {
        if (distribution is not (FloatDistribution or IntDistribution))
            return null;

        // A numerical mutation has exactly one column. Use the transform's scalar operations
        // and keep the original bounds for clipping even if a custom mutation edits its array.
        var (low, high) = SearchSpaceTransform.NumericalBounds(distribution, transformLog: true, transformStep: true);
        double x = SearchSpaceTransform.TransformNumericalParam(
            SearchSpaceTransform.PyFloatValue(value), distribution, transformLog: true);
        double mutated = mutation.Mutation(x, rng, study, new[] { low, high });
        return SearchSpaceTransform.UntransformNumericalParam(MathUtil.Clip(mutated, low, high), distribution, transformLog: true);
    }
}
