using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.AgeMoea;

/// <summary>
///     Thin adapters over NumSharp's legacy MT19937 <see cref="NumPyRandom" /> that return plain
///     managed arrays in NumPy's exact draw order and shape. Verified 0-ULP against numpy 2.0.2 for
///     <c>permutation</c>, <c>choice</c> (== <c>randint(0, n)</c>-index), <c>random((r, c))</c>
///     C-order, and scalar <c>randint</c> — the operations the AGE-MOEA operators consume.
///
///     Keeping the draw shape identical to pymoo's (<c>np.random.random((n_matings, n_var))</c>,
///     row-major) is load-bearing: a transposed or per-element loop would consume the MT19937 stream
///     in a different order and silently break byte-exactness.
/// </summary>
internal static class NpRandom
{
    /// <summary><c>np.random.random(n)</c> — a 1-D uniform draw.</summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="n">Number of vector entries to produce.</param>
    /// <returns>Uniform samples from the half-open unit interval in row-major draw order.</returns>
    public static double[] Random(NumPyRandom rng, int n) => NumPyDraws.Rand(rng, n);

    /// <summary>
    ///     <c>np.random.random((rows, cols))</c> as a jagged array, filled C-order (row-major) — the
    ///     same element order NumPy assigns, so the MT19937 stream is consumed identically.
    /// </summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="rows">Observation rows to copy into the result.</param>
    /// <param name="cols">Number of matrix columns.</param>
    /// <returns>Uniform samples from the half-open unit interval in row-major draw order.</returns>
    public static double[][] Random(NumPyRandom rng, int rows, int cols)
    {
        double[] flat = NumPyDraws.Rand(rng, checked(rows * cols));
        var result = new double[rows][];
        for (int i = 0; i < rows; i++)
        {
            var row = new double[cols];
            System.Array.Copy(flat, i * cols, row, 0, cols);
            result[i] = row;
        }
        return result;
    }

    /// <summary><c>np.random.permutation(n)</c> — a random permutation of <c>0..n-1</c>.</summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="n">Number of vector entries to produce.</param>
    /// <returns>A random permutation of zero-based indices.</returns>
    public static int[] Permutation(NumPyRandom rng, int n)
    {
        using var permutation = rng.permutation(n);
        long[] p = permutation.ToArray<long>();
        var result = new int[p.Length];
        for (int i = 0; i < p.Length; i++)
            result[i] = (int)p[i];
        return result;
    }

    /// <summary><c>np.random.randint(low, high)</c> — a single integer in <c>[low, high)</c>.</summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <returns>A uniformly sampled integer in the half-open requested range.</returns>
    public static int RandInt(NumPyRandom rng, int low, int high) =>
        (int)NumPyDraws.RandInt(rng, low, high);
}
