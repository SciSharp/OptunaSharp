using System;
using NumSharp;

namespace OptunaSharp.Internal;

/// <summary>
///     NumPy random draws read into managed values without leaving a NumSharp array to the finalizer (plan 14). Use these
///     on per-trial and per-parameter paths instead of casting a draw (<c>(double)rng.rand()</c>): the draws, their order,
///     their bits and the generator's next state are exactly the cast's.
/// </summary>
/// <remarks>
///     <para><b>Why it matters.</b> Every NumSharp <see cref="NDArray" /> carries a finalizer. One that is never disposed
///     survives its first garbage collection on the finalization queue and is promoted, so a hot path that drops arrays
///     turns almost every gen-0 collection into a gen-1 collection. Measured before plan 14 on 40-parameter studies: GC
///     pauses were 47 % of random search's time and 41 % of NSGA-II's, from exactly such per-parameter draws.</para>
///     <para><b>Two ways, one stream.</b> The uniform draws (<see cref="Rand(NumPyRandom)" />, <see cref="Rand(NumPyRandom, int)" />,
///     <see cref="RandomSample(NumPyRandom, long)" />, <see cref="Uniform" />) read the generator's bit generator directly, as NumSharp's own
///     scalar and fill paths do: one <see cref="BitGenerator.NextDouble" /> per value (NumPy's <c>next_double</c>, for
///     MT19937 the 27 + 26 bits of two consecutive words), under the bit generator's <see cref="BitGenerator.@lock" />, so
///     no array is created at all. The draws whose algorithm carries more state (<see cref="RandInt" />'s masked rejection,
///     <see cref="Normal(NumPyRandom, double, double)" />'s cached polar Gaussian) call NumSharp and dispose the array it
///     returns. <c>NumPyDrawsTests</c> pins each helper against the NumSharp call it replaces, value and next
///     state, on generators seeded alike.</para>
///     <para><b>Concurrency.</b> Each call takes the bit generator's lock for its own draws, as a NumSharp call does; a
///     helper never caches the bit generator, so a reseed (<c>rng.seed(...)</c>) is seen by the next call.</para>
/// </remarks>
internal static class NumPyDraws
{
    /// <summary>NumPy <c>rng.rand()</c> (<c>random_sample()</c>): one uniform draw in [0, 1) as a <see cref="double" />.</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.rand()</c> advances it.</param>
    /// <returns>The drawn value.</returns>
    internal static double Rand(NumPyRandom rng)
    {
        BitGenerator bitGenerator = rng.get_bit_generator();
        lock (bitGenerator.@lock)
            return bitGenerator.NextDouble();
    }

    /// <summary>NumPy <c>rng.rand(n)</c>: <paramref name="n" /> uniform draws in [0, 1), in draw order.</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.rand(n)</c> advances it.</param>
    /// <param name="n">The number of draws; zero draws nothing and returns an empty array.</param>
    /// <returns>A new array holding the draws in the order NumPy fills them.</returns>
    /// <exception cref="ValueError"><paramref name="n" /> is negative (NumPy's negative-dimension error); nothing is drawn.</exception>
    internal static double[] Rand(NumPyRandom rng, int n) => RandomSample(rng, n);

    /// <summary>NumPy <c>rng.random_sample(n)</c>: <paramref name="n" /> uniform draws in [0, 1), in draw order.</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.random_sample(n)</c> advances it.</param>
    /// <param name="n">The number of draws; zero draws nothing and returns an empty array.</param>
    /// <returns>A new array holding the draws in the order NumPy fills them.</returns>
    /// <exception cref="ValueError"><paramref name="n" /> is negative (NumPy's negative-dimension error); nothing is drawn.</exception>
    internal static double[] RandomSample(NumPyRandom rng, long n)
    {
        if (n < 0)
            throw new ValueError("negative dimensions are not allowed");
        var draws = new double[n];
        BitGenerator bitGenerator = rng.get_bit_generator();
        // One lock for the whole fill, as NumSharp's random_sample(n) holds it: the n values are consecutive in the stream
        // even when another thread shares the generator.
        lock (bitGenerator.@lock)
        {
            for (long i = 0; i < n; i++)
                draws[i] = bitGenerator.NextDouble();
        }
        return draws;
    }

    /// <summary>
    ///     NumPy <c>rng.random_sample(n)</c> into a caller's buffer, <c>n</c> being <paramref name="destination" />'s
    ///     length: the same draws in the same order as <see cref="RandomSample(NumPyRandom, long)" /> (2026-12-07 perf
    ///     pass: TPE's candidate sampling draws into rented buffers).
    /// </summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.random_sample(n)</c> advances it.</param>
    /// <param name="destination">Receives the draws, one per element, in draw order; an empty span draws nothing.</param>
    internal static void RandomSample(NumPyRandom rng, Span<double> destination)
    {
        BitGenerator bitGenerator = rng.get_bit_generator();
        // One lock for the whole fill, as the array version holds it: the values are consecutive in the stream.
        lock (bitGenerator.@lock)
        {
            for (int i = 0; i < destination.Length; i++)
                destination[i] = bitGenerator.NextDouble();
        }
    }

    /// <summary>NumPy <c>rng.randint(low, high)</c>: one integer draw in [<paramref name="low" />, <paramref name="high" />).</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.randint(low, high)</c> advances it.</param>
    /// <param name="low">The smallest value that can be drawn.</param>
    /// <param name="high">One past the largest value that can be drawn.</param>
    /// <returns>The drawn value, as the 64-bit integer NumPy's default <c>randint</c> dtype holds.</returns>
    /// <remarks>
    ///     <para>
    ///         NumPy's legacy <c>_rand_int64</c> scalar path, the masked rejection NumSharp's <c>randint</c> runs, drawn here in
    ///         registers (2026-12-07 perf pass: NumSharp returns a 0-d array, five objects and an unmanaged block per draw,
    ///         and NSGA-II's parent tournament alone draws four per trial). The closed range is <c>high - 1 - low</c> and the
    ///         offset <c>low</c>, both as unsigned 64-bit patterns; a range that fits 32 bits draws 32-bit words, a wider one
    ///         64-bit words, each masked to the range's bit length and redrawn while above it; a zero range draws nothing.
    ///     </para>
    ///     <para>
    ///         An empty interval is still handed to NumSharp, which raises NumPy's error before drawing: the exception and the
    ///         untouched stream are NumSharp's own. <c>NumPyDrawsTests</c> pins the draws and the stream position against
    ///         <c>randint</c> for 32-bit, 64-bit, full-width and single-value ranges.
    ///     </para>
    /// </remarks>
    /// <exception cref="ValueError"><paramref name="high" /> is not greater than <paramref name="low" /> (NumPy's <c>low &gt;= high</c> error).</exception>
    internal static long RandInt(NumPyRandom rng, long low, long high)
    {
        if (high <= low)
        {
            // NumSharp raises here, before any draw; the return is never reached.
            using NDArray invalid = rng.randint(low, high);
            return (long)invalid;
        }

        // high > low, so the true range lies in [0, 2^64 - 2] and the unsigned arithmetic below is exact.
        ulong range = unchecked((ulong)high - 1UL - (ulong)low);
        ulong offset = unchecked((ulong)low);
        BitGenerator bitGenerator = rng.get_bit_generator();
        ulong drawn;
        // One lock for the whole rejection loop, as NumSharp's fill holds it.
        lock (bitGenerator.@lock)
            drawn = BoundedMasked(bitGenerator, range);
        return unchecked((long)(offset + drawn));
    }

    /// <summary>
    ///     NumPy's <c>random_bounded_uint64_fill</c> for one value with <c>use_masked</c>: a uniform integer in
    ///     <c>[0, <paramref name="range" />]</c> by masked rejection, the way NumSharp's <c>BoundedIntegers</c> draws it.
    /// </summary>
    /// <param name="bitGenerator">The generator's bit generator; the caller holds its lock.</param>
    /// <param name="range">The closed range.</param>
    /// <returns>The draw, before the offset is added.</returns>
    private static ulong BoundedMasked(BitGenerator bitGenerator, ulong range)
    {
        if (range == 0)
            return 0;  // one possible value: NumPy draws nothing
        if (range <= uint.MaxValue)
        {
            // A range that fits 32 bits draws 32-bit words, even when the bounds need 64.
            if (range == uint.MaxValue)
                return bitGenerator.NextUInt32();
            uint mask32 = (uint)GenMask(range);
            uint value32;
            while ((value32 = bitGenerator.NextUInt32() & mask32) > range) { }
            return value32;
        }

        if (range == ulong.MaxValue)
            return bitGenerator.NextUInt64();  // NumPy's full-range case; a long interval never reaches it
        ulong mask = GenMask(range);
        ulong value;
        while ((value = bitGenerator.NextUInt64() & mask) > range) { }
        return value;
    }

    /// <summary>NumPy's <c>gen_mask</c>: the smallest all-ones bit mask covering <paramref name="max" />.</summary>
    /// <param name="max">The value to cover.</param>
    /// <returns>The mask.</returns>
    private static ulong GenMask(ulong max)
    {
        ulong mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        return mask;
    }

    /// <summary>NumPy <c>rng.uniform(low, high)</c> with scalar bounds: <c>low + (high - low) * U</c> for one uniform <c>U</c>.</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.uniform(low, high)</c> advances it.</param>
    /// <param name="low">The lower bound of the draw.</param>
    /// <param name="high">The upper bound of the draw.</param>
    /// <returns>The drawn value.</returns>
    /// <remarks>
    ///     NumPy's <c>random_uniform</c>, <c>lower + range * next_double</c>, with the range computed first and checked for
    ///     finiteness before anything is drawn, as both NumPy and NumSharp do. With one-element bound arrays NumPy computes the
    ///     same expression from the same uniform, so drawing a bounds column one row at a time with this helper reproduces
    ///     <c>rng.uniform(bounds[:, 0], bounds[:, 1])</c> bit for bit, as long as no range is infinite (the array form raises
    ///     before its first draw, a row-by-row loop only when it reaches the bad row).
    /// </remarks>
    /// <exception cref="OverflowError">
    ///     <c>high - low</c> is infinite or NaN: NumPy's <c>OverflowError('Range exceeds valid bounds')</c>, the class
    ///     NumSharp's <c>uniform</c> raises since 0.81.0; nothing is drawn. Footgun: it is not .NET's
    ///     <see cref="OverflowException" />, so a <c>catch (OverflowException)</c> misses it; catch <see cref="OverflowError" />
    ///     or <see cref="ArithmeticException" />.
    /// </exception>
    internal static double Uniform(NumPyRandom rng, double low, double high)
    {
        double range = high - low;
        // NumPy (and NumSharp) check the range before drawing, so a bad range leaves the stream where it was.
        if (!double.IsFinite(range))
            throw new OverflowError("Range exceeds valid bounds");
        return low + range * Rand(rng);
    }

    /// <summary>NumPy <c>rng.normal(loc, scale)</c>: one Gaussian draw as a <see cref="double" />.</summary>
    /// <param name="rng">The generator to draw from; its state, including the cached second Gaussian of the polar method, advances exactly as <c>rng.normal(loc, scale)</c> advances it.</param>
    /// <param name="loc">The mean of the distribution.</param>
    /// <param name="scale">The standard deviation of the distribution.</param>
    /// <returns>The drawn value.</returns>
    /// <exception cref="ValueError"><paramref name="scale" /> is negative (NumPy's <c>scale &lt; 0</c> error).</exception>
    internal static double Normal(NumPyRandom rng, double loc, double scale)
    {
        using NDArray draw = rng.normal(loc, scale);
        return (double)draw;
    }

    /// <summary>NumPy <c>rng.normal(loc, scale, size=n)</c>: <paramref name="n" /> Gaussian draws, in draw order.</summary>
    /// <param name="rng">The generator to draw from; its state advances exactly as <c>rng.normal(loc, scale, n)</c> advances it.</param>
    /// <param name="loc">The mean of the distribution.</param>
    /// <param name="scale">The standard deviation of the distribution.</param>
    /// <param name="n">The number of draws.</param>
    /// <returns>A new array holding the draws in the order NumPy fills them.</returns>
    /// <exception cref="ValueError"><paramref name="scale" /> is negative, or <paramref name="n" /> is negative.</exception>
    internal static double[] Normal(NumPyRandom rng, double loc, double scale, int n)
    {
        using NDArray draws = rng.normal(loc, scale, new Shape(n));
        return draws.ToArray<double>();
    }

    /// <summary>NumPy <c>rng.randn(n)</c>: <paramref name="n" /> standard normal draws, in draw order (plan 15).</summary>
    /// <param name="rng">The generator to draw from; its state, including the cached second Gaussian of the polar method, advances exactly as <c>rng.randn(n)</c> advances it.</param>
    /// <param name="n">The number of draws.</param>
    /// <returns>A new array holding the draws in the order NumPy fills them.</returns>
    /// <remarks>
    ///     Small proposals use NumSharp's scalar polar generator, including the cached second value.
    ///     Hold the generator lock across the vector to keep draws contiguous. Large vectors
    ///     use the bulk generator, which also handles invalid and empty sizes.
    /// </remarks>
    internal static double[] Randn(NumPyRandom rng, int n)
    {
        if (n is > 0 and <= 16)
        {
            var result = new double[n];
            lock (rng.get_bit_generator().@lock)
                for (int i = 0; i < n; i++)
                    result[i] = rng.randn<double>();
            return result;
        }

        using NDArray draws = rng.randn(n);
        return draws.ToArray<double>();
    }
}
