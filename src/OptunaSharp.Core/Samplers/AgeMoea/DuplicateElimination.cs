using System;

namespace OptunaSharp.Samplers.AgeMoea;

/// <summary>
///     Default duplicate elimination — port of
///     <c>pymoo.core.duplicate.DefaultDuplicateElimination</c> (<c>@0.6.1.3</c>). Two decision
///     vectors are duplicates when their Euclidean distance is <c>≤ epsilon</c> (<c>1e-16</c>). It
///     consumes <b>no</b> randomness itself; its effect on the RNG stream is indirect — removing
///     offspring makes the mating retry loop (<see cref="Mating" />) re-mate, consuming further draws.
/// </summary>
internal sealed class DuplicateElimination
{
    private const double Epsilon = 1e-16;

    /// <summary>
    ///     <c>do(pop, *others)</c>: drop within-<paramref name="pop" /> duplicates (keeping the first
    ///     occurrence), then drop any individual duplicating a row of one of the <paramref name="others" />.
    /// </summary>
    /// <param name="pop">Population whose decision and evaluation columns are consumed or updated.</param>
    /// <param name="others">Additional populations against which duplicate candidates are removed.</param>
    /// <returns>The input population with duplicate individuals removed.</returns>
    public Population Do(Population pop, params Population[] others)
    {
        if (pop.Count == 0) return pop;

        // to_itself: cdist(X, X), upper triangle (i <= j) masked to inf -> mark i duplicate if any j < i near.
        var keep = new bool[pop.Count];
        for (int i = 0; i < pop.Count; i++)
        {
            bool dup = false;
            for (int j = 0; j < i; j++)
                if (AreDuplicates(pop.X[i], pop.X[j])) { dup = true; break; }
            keep[i] = !dup;
        }
        pop = pop.Subset(keep);

        foreach (Population other in others)
        {
            if (pop.Count == 0) break;
            if (other.Count == 0) continue;
            var keep2 = new bool[pop.Count];
            for (int i = 0; i < pop.Count; i++)
            {
                bool dup = false;
                for (int j = 0; j < other.Count; j++)
                    if (AreDuplicates(pop.X[i], other.X[j])) { dup = true; break; }
                keep2[i] = !dup;
            }
            pop = pop.Subset(keep2);
        }

        return pop;
    }

    /// <summary>Applies the population's Euclidean duplicate test to a pair of candidates.</summary>
    /// <param name="a">First candidate's coordinates.</param>
    /// <param name="b">Second candidate in the same coordinate order.</param>
    /// <returns>True if their Euclidean distance is at most the duplicate tolerance.</returns>
    private static bool AreDuplicates(double[] a, double[] b)
    {
        // One well-separated coordinate rules out a duplicate. Leave a factor
        // of two for rounding near epsilon and keep the original sum and sqrt
        // for every close pair. A later NaN also makes the pair distinct.
        const double separated = 2 * Epsilon;
        if (a.Length != 0 && Math.Abs(a[0] - b[0]) > separated)
            return false;

        double s = 0.0;
        for (int k = 0; k < a.Length; k++)
        {
            double d = a[k] - b[k];
            s += d * d;
        }
        return Math.Sqrt(s) <= Epsilon;
    }
}
