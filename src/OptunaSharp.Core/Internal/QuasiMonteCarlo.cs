using System;
using System.Numerics;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using NumSharp;

namespace OptunaSharp.Internal;

/// <summary>
///     The non-scrambled quasi-Monte-Carlo engines behind <see cref="Samplers.QMCSampler" /> — the
///     Sobol' sequence (Gray-code evaluation of the Joe-Kuo direction numbers) and the Halton
///     sequence (per-dimension van der Corput radical inverse in the first primes). Both reproduce
///     <c>scipy.stats.qmc</c> bit-for-bit for <c>scramble=False</c> (verified over many dimensions and
///     indices).
///
///     <para><b>Scrambling lives in the sibling engines.</b> scipy applies scrambling with its internal
///     <c>numpy.random.default_rng</c> (PCG64); both randomizations are now ported bit-for-bit —
///     <see cref="ScrambledSobol" /> (the linear-matrix-scramble + digital shift, scipy's <c>_cscramble</c>)
///     and <see cref="ScrambledHalton" /> (the Owen digit permutations, scipy's
///     <c>_van_der_corput_permutations</c> + <c>_cy_van_der_corput_scrambled</c>). Both reuse this class's
///     shared tables (<see cref="SobolSv" />, <see cref="SobolBits" />, <see cref="HaltonPrimes" />), so
///     <see cref="Samplers.QMCSampler" /> now supports every <c>(qmc_type, scramble)</c> combination
///     (PORTING_PLAN Phase 2.12 complete).</para>
/// </summary>
internal static class QuasiMonteCarlo
{
    // Number of fixed-point bits behind each Sobol' coordinate, matching scipy.stats.qmc.Sobol.
    private const int Bits = 30;
    private const ulong Capacity = 1UL << Bits;

    /// <summary>The Sobol' fixed-point bit count (<c>scipy.stats.qmc.Sobol</c>'s default <c>bits=30</c>).</summary>
    internal const int SobolBits = Bits;

    /// <summary>
    ///     A fresh copy of the first <paramref name="dim" /> rows of the (unscrambled) Sobol' direction
    ///     numbers — scipy's <c>_sv</c> after <c>_initialize_v</c>. Returned as a copy so the scrambled
    ///     engine (<see cref="ScrambledSobol" />) can apply the LMS in place without touching the cache.
    /// </summary>
    /// <param name="dim">The number of coordinates in each point.</param>
    /// <returns>The direction-number vector for each requested Sobol dimension.</returns>
    /// <exception cref="NumSharp.ValueError">The dimension is outside the supported direction-number table.</exception>
    internal static uint[][] SobolSv(int dim)
    {
        if (dim < 1 || dim > SobolDirectionNumbers.MaxDim)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Sobol' dimension must be in 1..={SobolDirectionNumbers.MaxDim}, got {dim}."));
        uint[][] sv = DirectionNumbers();
        var copy = new uint[dim][];
        for (int d = 0; d < dim; d++)
        {
            copy[d] = new uint[Bits];
            for (int bit = 0; bit < Bits; bit++)
                copy[d][bit] = sv[bit][d];
        }
        return copy;
    }

    private static uint[][]? _sv;      // Sobol' direction numbers [Bits][MaxDim], left-aligned.
    private static int[]? _primes;     // The first MaxDim primes (Halton bases).

    // ===========================================================================================
    // Sobol'
    // ===========================================================================================

    /// <summary>The Sobol' point at sequence index <paramref name="n" /> (index 0 is the origin).</summary>
    /// <param name="dim">The number of coordinates in each point.</param>
    /// <param name="n">The zero-based Sobol sequence index, smaller than 2 raised to SobolBits; zero selects the origin.</param>
    /// <returns>The requested Sobol point, with one coordinate per dimension.</returns>
    /// <exception cref="NumSharp.ValueError">The dimension is outside the supported table or the point index exceeds the fixed-bit sequence capacity.</exception>
    internal static double[] SobolPoint(int dim, ulong n)
    {
        ValidateSobol(dim, n);
        var point = new double[dim];
        FillSobolPoint(point, n);
        return point;
    }

    /// <summary>Checks that the direction table and the configured bit depth cover a requested Sobol point.</summary>
    /// <param name="dim">Number of coordinates requested.</param>
    /// <param name="n">Zero-based point index.</param>
    /// <exception cref="NumSharp.ValueError">
    ///     The dimension is unsupported or the index is past the last available point.
    /// </exception>
    private static void ValidateSobol(int dim, ulong n)
    {
        if (dim < 1 || dim > SobolDirectionNumbers.MaxDim)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Sobol' dimension must be in 1..={SobolDirectionNumbers.MaxDim}, got {dim}."));
        if (n >= Capacity)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Sobol' point index must be below 2**{Bits}={Capacity}, got {n}."));
    }

    /// <summary>Writes an unscrambled Sobol point directly at the requested index.</summary>
    /// <param name="point">Destination whose length sets the dimension.</param>
    /// <param name="n">Zero-based sequence index, with zero selecting the origin.</param>
    /// <exception cref="NumSharp.ValueError">
    ///     The dimension or index is outside the supported Sobol sequence.
    /// </exception>
    internal static void FillSobolPoint(Span<double> point, ulong n)
    {
        int dim = point.Length;
        ValidateSobol(dim, n);
        FillFromDirections(point, n, DirectionNumbers(), default, 1.0 / Capacity);
    }

    // A set Gray-code bit selects a contiguous row of unsigned directions.
    // XOR is exact. Widen before conversion so no coordinate goes through float.
    /// <summary>Combines direction numbers selected by the Gray code of the point index.</summary>
    /// <param name="point">Destination for the coordinates in dimension order.</param>
    /// <param name="index">Zero-based index within the direction table's bit capacity.</param>
    /// <param name="byBit">Direction numbers grouped by bit position, then by dimension.</param>
    /// <param name="shift">Digital shift for each dimension, or an empty span for no shift.</param>
    /// <param name="scale">Factor converting the unsigned coordinates to fractions of the unit interval.</param>
    internal static void FillFromDirections(Span<double> point, ulong index, uint[][] byBit,
        ReadOnlySpan<uint> shift, double scale)
    {
        ulong gray = index ^ (index >> 1);
        // The first point has no direction rows to XOR. On a two-lane
        // runtime, converting the shift directly is cheaper than widening it.
        if (gray == 0 && (shift.IsEmpty || Vector<uint>.Count == 4))
        {
            if (shift.IsEmpty)
                point.Fill(0.0 * scale);
            else
                for (int k = 0; k < point.Length; k++) point[k] = shift[k] * scale;
            return;
        }
        int j = 0;
        if (Vector.IsHardwareAccelerated && point.Length >= Vector<uint>.Count)
        {
            for (; j <= point.Length - Vector<uint>.Count; j += Vector<uint>.Count)
            {
                var bits = shift.IsEmpty ? Vector<uint>.Zero : new Vector<uint>(shift[j..]);
                for (ulong g = gray; g != 0; g &= g - 1)
                    bits ^= new Vector<uint>(byBit[BitOperations.TrailingZeroCount(g)], j);

                StoreCoordinates(bits, scale, point[j..]);
            }
        }
        for (; j < point.Length; j++)
        {
            uint bits = shift.IsEmpty ? 0 : shift[j];
            for (ulong g = gray; g != 0; g &= g - 1)
                bits ^= byBit[BitOperations.TrailingZeroCount(g)][j];
            point[j] = bits * scale;
        }
    }

    /// <summary>Widens and scales one vector of Sobol coordinates without reordering its lanes.</summary>
    /// <param name="bits">Unsigned direction bits for consecutive dimensions.</param>
    /// <param name="scale">Unit-interval scale for the configured bit depth.</param>
    /// <param name="coordinates">Destination for both halves of the widened vector.</param>
    internal static void StoreCoordinates(Vector<uint> bits, double scale, Span<double> coordinates)
    {
        Vector.Widen(bits, out var low, out var high);
        (Vector.ConvertToDouble(low) * scale).CopyTo(coordinates);
        (Vector.ConvertToDouble(high) * scale).CopyTo(coordinates[Vector<double>.Count..]);
    }

    /// <summary>
    ///     scipy's <c>_initialize_v</c>: build the left-aligned direction numbers from the Joe-Kuo
    ///     polynomials + initial m-values. Computed once for all <see cref="SobolDirectionNumbers.MaxDim" />
    ///     dimensions (row d depends only on dimension d).
    /// </summary>
    /// <returns>The cached Sobol direction-number table.</returns>
    private static uint[][] DirectionNumbers()
    {
        if (_sv is not null)
            return _sv;

        int dim = SobolDirectionNumbers.MaxDim;
        ushort[] vinit = SobolDirectionNumbers.Vinit();
        var sv = new uint[Bits][];
        for (int j = 0; j < Bits; j++)
            sv[j] = new uint[dim];

        // Dimension 0 is the van der Corput sequence: m_i = 1 for every i (unshifted).
        for (int j = 0; j < Bits; j++)
            sv[j][0] = 1;

        int vpos = 0;  // Dimension 0 has degree 0 → consumes no m-values.
        for (int i = 1; i < dim; i++)
        {
            int p = SobolDirectionNumbers.Poly(i);
            int degree = BitLength(p) - 1;
            for (int j = 0; j < degree; j++)
                sv[j][i] = vinit[vpos++];
            for (int j = degree; j < Bits; j++)
            {
                uint newv = sv[j - degree][i];
                uint pow2 = 1;
                for (int k = 0; k < degree; k++)
                {
                    pow2 <<= 1;
                    if (((p >> (degree - 1 - k)) & 1) == 1)
                        newv ^= pow2 * sv[j - k - 1][i];
                }
                sv[j][i] = newv;
            }
        }

        // Left-align every m_j so the stored integer is the direction number times 2^Bits.
        for (int j = 0; j < Bits; j++)
            for (int i = 0; i < dim; i++)
                sv[j][i] <<= Bits - 1 - j;

        _sv = sv;
        return sv;
    }

    // ===========================================================================================
    // Halton
    // ===========================================================================================

    /// <summary>The Halton point at sequence index <paramref name="n" /> (index 0 is the origin).</summary>
    /// <param name="dim">The number of coordinates in each point.</param>
    /// <param name="n">The zero-based Halton sequence index; zero selects the origin.</param>
    /// <returns>The requested Halton point, with one radical-inverse coordinate per dimension.</returns>
    /// <exception cref="NumSharp.ValueError">The dimension is outside the supported prime-base table.</exception>
    internal static double[] HaltonPoint(int dim, ulong n)
    {
        ValidateHalton(dim);
        var point = new double[dim];
        FillHaltonPoint(point, n);
        return point;
    }

    /// <summary>Checks that the prime table supplies a base for each Halton coordinate.</summary>
    /// <param name="dim">Requested number of coordinates.</param>
    /// <exception cref="NumSharp.ValueError">
    ///     The dimension is zero, negative or above the supported maximum.
    /// </exception>
    private static void ValidateHalton(int dim)
    {
        if (dim < 1 || dim > SobolDirectionNumbers.MaxDim)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Halton dimension must be in 1..={SobolDirectionNumbers.MaxDim}, got {dim}."));
    }

    /// <summary>Writes the radical inverse of the point index in each successive prime base.</summary>
    /// <param name="point">Destination whose length sets the dimension.</param>
    /// <param name="n">Zero-based Halton sequence index.</param>
    /// <exception cref="NumSharp.ValueError">
    ///     The destination length is outside the supported range of dimensions.
    /// </exception>
    internal static void FillHaltonPoint(Span<double> point, ulong n)
    {
        int dim = point.Length;
        ValidateHalton(dim);
        int[] primes = Primes();
        for (int d = 0; d < dim; d++)
        {
            ulong b = (ulong)primes[d];
            // van der Corput radical inverse, accumulated low digit to high (scipy's order).
            double r = 0.0;
            double f = 1.0 / b;
            ulong ii = n;
            while (ii > 0)
            {
                r += (double)(ii % b) * f;
                ii /= b;
                f /= b;
            }
            point[d] = r;
        }
    }

    /// <summary>
    ///     A fresh copy of the first <paramref name="dim" /> Halton bases (primes 2, 3, 5, …) — the
    ///     shared prime table behind the unscrambled <see cref="HaltonPoint" /> and the scrambled
    ///     <see cref="ScrambledHalton" /> (the analogue of <see cref="SobolSv" /> for the Halton engine).
    /// </summary>
    /// <param name="dim">The number of coordinates in each point.</param>
    /// <returns>The first requested prime bases used by the Halton dimensions.</returns>
    /// <exception cref="NumSharp.ValueError">The requested dimension is outside the supported prime-base table.</exception>
    internal static int[] HaltonPrimes(int dim)
    {
        if (dim < 1 || dim > SobolDirectionNumbers.MaxDim)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Halton dimension must be in 1..={SobolDirectionNumbers.MaxDim}, got {dim}."));
        return Primes()[..dim];
    }

    /// <summary>The first <see cref="SobolDirectionNumbers.MaxDim" /> primes (Halton bases 2, 3, 5, …).</summary>
    /// <returns>The cached sequence of prime bases.</returns>
    private static int[] Primes()
    {
        if (_primes is not null)
            return _primes;

        var primes = new List<int>(SobolDirectionNumbers.MaxDim);
        int candidate = 2;
        while (primes.Count < SobolDirectionNumbers.MaxDim)
        {
            bool isPrime = true;
            for (int i = 0; i < primes.Count && (long)primes[i] * primes[i] <= candidate; i++)
            {
                if (candidate % primes[i] == 0)
                {
                    isPrime = false;
                    break;
                }
            }
            if (isPrime)
                primes.Add(candidate);
            candidate++;
        }
        _primes = primes.ToArray();
        return _primes;
    }

    /// <summary>Returns the number of bits needed to represent the nonnegative integer.</summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>The number of bits needed to represent the nonnegative integer.</returns>
    private static int BitLength(int value) => value == 0 ? 0 : BitOperations.Log2((uint)value) + 1;
}
