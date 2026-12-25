using System;
using System.Globalization;
using System.Linq;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;

namespace OptunaSharp.Samplers.Tpe;

/// <summary>Python <c>_ParzenEstimatorParameters</c> (a <c>NamedTuple</c>).</summary>
internal sealed class ParzenEstimatorParameters
{
    /// <summary>Weight assigned to the broad prior kernel.</summary>
    internal double PriorWeight { get; }
    /// <summary>Whether the minimum-bandwidth heuristic is enabled.</summary>
    internal bool ConsiderMagicClip { get; }
    /// <summary>Whether domain endpoints contribute to bandwidth selection.</summary>
    internal bool ConsiderEndpoints { get; }
    /// <summary>Callback computing one nonnegative weight per historical observation.</summary>
    internal Func<int, double[]> Weights { get; }

    /// <summary>Historical / unused field (Optuna keeps it "for historical reasons").</summary>
    internal bool Multivariate { get; }

    /// <summary>Stores kernel-prior, bandwidth, and observation-weight settings used by TPE estimators.</summary>
    /// <param name="priorWeight">Nonnegative weight assigned to the broad prior kernel.</param>
    /// <param name="considerMagicClip">Whether kernel widths receive the minimum-bandwidth heuristic.</param>
    /// <param name="considerEndpoints">Whether domain endpoints participate in bandwidth estimation.</param>
    /// <param name="weights">Callback returning one observation weight per historical sample.</param>
    /// <param name="multivariate">Whether joint-estimation settings are enabled; retained for upstream compatibility where unused.</param>
    internal ParzenEstimatorParameters(
        double priorWeight, bool considerMagicClip, bool considerEndpoints,
        Func<int, double[]> weights, bool multivariate)
    {
        PriorWeight = priorWeight;
        ConsiderMagicClip = considerMagicClip;
        ConsiderEndpoints = considerEndpoints;
        Weights = weights;
        Multivariate = multivariate;
    }
}

/// <summary>
///     Port of <c>optuna/samplers/_tpe/parzen_estimator.py: _ParzenEstimator</c> — one Gaussian
///     Mixture Model per parameter, fit to a set of trial observations, wrapped in a
///     <see cref="MixtureOfProductDistribution" />.
///
///     <para><b>[Misaligned] argsort tie order.</b> <c>compute_sigmas</c> calls <c>np.argsort(mus)</c>.
///     NumPy 2.x sorts float64 with x86-simd-sort, whose tie order is a SIMD-network permutation that
///     is not portably reproducible (it isn't stable, isn't classic quicksort/heapsort, and varies by
///     CPU ISA). OptunaSharp uses a <em>stable</em> sort. This is exact whenever the observation values
///     are <em>distinct</em> — so <b>every all-continuous-float study matches Optuna</b> (bounded only
///     by the <see cref="Erf" /> tolerance), as do categorical params (no argsort) and, in the
///     independent (<c>multivariate=false</c>) path, discrete params while the "above" set has &lt;25
///     observations (there the kernel weights are uniform, so the 1-D tie order cancels). The residual
///     divergence — <b>repeated discrete/int observations in a multivariate study</b> (where each
///     dimension's bandwidth is paired with a joint kernel, so the tie order does not cancel), or a
///     ≥25-observation independent study with ties — matches Optuna's algorithm exactly but can pick a
///     different sigma→kernel pairing, and is documented as an accepted divergence like the erf one.</para>
/// </summary>
internal sealed class ParzenEstimator
{
    private const double Eps = 1e-12;

    /// <summary>The mixture in the same coordinate order as the observation columns.</summary>
    internal MixtureOfProductDistribution MixtureDistribution { get; }

    /// <summary>Builds a weighted mixture of product kernels from encoded historical observations.</summary>
    /// <param name="observations">
    ///     One owned column per parameter, each with a final slot reserved for the prior. Numerical
    ///     columns become the kernel centers, so the caller must not reuse these arrays.
    /// </param>
    /// <param name="searchSpace">Distributions in column order.</param>
    /// <param name="parameters">Kernel construction and observation-weight configuration.</param>
    /// <param name="predeterminedWeights">Optional precomputed observation weights replacing the configured callback.</param>
    /// <param name="observationCount">Valid prefix before the prior when the columns have spare capacity.</param>
    /// <param name="widths">Optional numerical bandwidth buffers with the same lifetime as the centers.</param>
    /// <exception cref="NumSharp.ValueError">The prior weight is negative, or the configured weight callback returns negative, non-finite, or all-zero weights.</exception>
    internal ParzenEstimator(
        double[][] observations, BaseDistribution[] searchSpace,
        ParzenEstimatorParameters parameters,
        double[]? predeterminedWeights = null, int? observationCount = null, double[][]? widths = null)
    {
        if (parameters.PriorWeight < 0)
            throw new ValueError(
                "A non-negative value must be specified for prior_weight, " +
                $"but got {PythonRepr.FloatRepr(parameters.PriorWeight)}.");

        int nObs = observations.Length == 0 ? 0 : observationCount ?? (observations[0].Length - 1);
        System.Diagnostics.Debug.Assert(predeterminedWeights is null || nObs == predeterminedWeights.Length);
        double[] weights = predeterminedWeights ?? CallWeightsFunc(parameters.Weights, nObs);

        if (nObs == 0)
        {
            weights = new[] { 1.0 };
        }
        else
        {
            var extended = new double[weights.Length + 1];
            Array.Copy(weights, extended, weights.Length);
            extended[^1] = parameters.PriorWeight;
            weights = extended;
        }
        double sum = MathUtil.PairwiseSum(weights);
        for (int i = 0; i < weights.Length; i++)
            weights[i] /= sum;

        var dists = new BatchedDistributions[searchSpace.Length];
        for (int i = 0; i < dists.Length; i++)
        {
            System.Diagnostics.Debug.Assert(observations[i].Length >= nObs + 1);
            dists[i] = searchSpace[i] is CategoricalDistribution cat
                ? CalculateCategoricalDistributions(observations[i].AsSpan(0, nObs), cat, parameters)
                : CalculateNumericalDistributions(observations[i], searchSpace[i], parameters, nObs, widths?[i]);
        }
        MixtureDistribution = new MixtureOfProductDistribution(weights, dists, nObs + 1);
    }

    /// <summary>Python <c>_calculate_categorical_distributions</c>.</summary>
    /// <param name="observations">Historical zero-based choice indices for this parameter.</param>
    /// <param name="searchSpace">Categorical distribution fixing the choice count and order.</param>
    /// <param name="parameters">Kernel construction and observation-weight configuration.</param>
    /// <returns>Categorical kernel probability rows for observed choices plus the prior.</returns>
    private static BatchedDistributions CalculateCategoricalDistributions(
        ReadOnlySpan<double> observations, CategoricalDistribution searchSpace, ParzenEstimatorParameters parameters)
    {
        int nChoices = searchSpace.Choices.Count;
        if (observations.Length == 0)
        {
            var uniform = new double[1, nChoices];
            for (int c = 0; c < nChoices; c++)
                uniform[0, c] = 1.0 / nChoices;
            return new BatchedCategoricalDistributions(uniform);
        }

        int nKernels = observations.Length + 1;  // +1 for prior.
        var weights = new double[nKernels, nChoices];
        // Identical choices yield identical rows. The location of the +1
        // matters for pairwise rounding, so normalize once per choice, not
        // once for the entire matrix. The final prior has no increment.
        Span<int> first = nChoices <= 256 ? stackalloc int[nChoices] : new int[nChoices];
        first.Fill(-1);
        Span<double> row = nChoices <= 128 ? stackalloc double[nChoices] : new double[nChoices];
        double prior = parameters.PriorWeight / nKernels;
        for (int k = 0; k < nKernels; k++)
        {
            if (k < observations.Length)
            {
                int choice = (int)observations[k];
                int source = first[choice];
                if (source >= 0)
                {
                    Array.Copy(weights, source * nChoices, weights, k * nChoices, nChoices);
                    continue;
                }
                first[choice] = k;
                row.Fill(prior);
                row[choice] += 1;
            }
            else
                row.Fill(prior);
            double rowSum = MathUtil.PairwiseSum(row);
            double denom = rowSum == 0 ? 1 : rowSum;
            for (int c = 0; c < nChoices; c++)
                weights[k, c] = row[c] / denom;
        }
        return new BatchedCategoricalDistributions(weights);
    }

    /// <summary>Python <c>_calculate_numerical_distributions</c> (with the inner <c>compute_sigmas</c>).</summary>
    /// <param name="observations">Historical numeric values before any logarithmic transformation.</param>
    /// <param name="searchSpace">Float or integer distribution defining bounds, logarithmic scale, and quantization.</param>
    /// <param name="parameters">Kernel construction and observation-weight configuration.</param>
    /// <param name="n">Number of observations excluding the prior.</param>
    /// <param name="widths">Optional bandwidth buffer with room for the prior.</param>
    /// <returns>Numerical kernels with centers, bandwidths, and truncation bounds.</returns>
    /// <exception cref="System.ArgumentException">The supplied distribution is not a supported float or integer distribution.</exception>
    private static BatchedDistributions CalculateNumericalDistributions(
        double[] observations, BaseDistribution searchSpace, ParzenEstimatorParameters parameters, int n, double[]? widths)
    {
        double low, high;
        bool log;
        double? step;
        switch (searchSpace)
        {
            case FloatDistribution f:
                low = f.Low;
                high = f.High;
                log = f.Log;
                step = f.Step;
                break;
            case IntDistribution i:
                low = i.Low;
                high = i.High;
                log = i.Log;
                step = i.Step;  // IntDistribution always has an integer step (never continuous).
                break;
            default:
                throw new ArgumentException($"Unexpected distribution type {searchSpace.GetType()}.");
        }

        if (step is not null)
        {
            low -= step.Value / 2.0;
            high += step.Value / 2.0;
        }

        // The observation cache already has its own copy of each untransformed value. Use
        // the estimator's column in place, excluding the reserved prior from the width fit.
        var musWithPrior = observations;
        if (log)
        {
            for (int i = 0; i < n; i++)
                musWithPrior[i] = Math.Log(musWithPrior[i]);
            low = Math.Log(low);
            high = Math.Log(high);
        }
        ReadOnlySpan<double> mus = musWithPrior.AsSpan(0, n);

        var sigmasWithPrior = widths ?? new double[n + 1];
        ComputeSigmas(mus, low, high, n, parameters, sigmasWithPrior.AsSpan(0, n));

        musWithPrior[n] = 0.5 * (low + high);
        sigmasWithPrior[n] = high - low;

        // The original (pre-log, pre-step-widen) low/high/step drive the batched kind.
        double origLow = searchSpace is IntDistribution il ? il.Low : ((FloatDistribution)searchSpace).Low;
        double origHigh = searchSpace is IntDistribution ih ? ih.High : ((FloatDistribution)searchSpace).High;

        if (step is null)
        {
            return log
                ? new BatchedTruncLogNormDistributions(musWithPrior, sigmasWithPrior, origLow, origHigh)
                : new BatchedTruncNormDistributions(musWithPrior, sigmasWithPrior, origLow, origHigh);
        }
        return log
            ? new BatchedDiscreteTruncLogNormDistributions(musWithPrior, sigmasWithPrior, origLow, origHigh, step.Value)
            : new BatchedDiscreteTruncNormDistributions(musWithPrior, sigmasWithPrior, origLow, origHigh, step.Value);
    }

    /// <summary>Python <c>compute_sigmas()</c> nested in <c>_calculate_numerical_distributions</c>.</summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="nObservations">Number of historical observations represented by the kernels.</param>
    /// <param name="parameters">Kernel construction and observation-weight configuration.</param>
    /// <returns>Per-observation kernel widths after endpoint and clipping heuristics.</returns>
    /// <remarks>
    ///     The unclipped widths come from <see cref="BinnedRawSigmas(double[], double, double, double, int, bool)" /> when it can prove they clip to exactly what Optuna's
    ///     sort gives (plan 14: the sort was a quarter of a 1,000-trial, 40-parameter TPE run), otherwise from
    ///     <see cref="SortedRawSigmas(double[], double, double, bool)" />, Optuna's sort-based computation. Both then go through the same clip.
    /// </remarks>
    internal static double[] ComputeSigmas(
        double[] mus, double low, double high, int nObservations, ParzenEstimatorParameters parameters)
    {
        var sigmas = new double[mus.Length];
        ComputeSigmas(mus, low, high, nObservations, parameters, sigmas);
        return sigmas;
    }

    /// <summary>
    ///     <see cref="ComputeSigmas(double[], double, double, int, ParzenEstimatorParameters)" /> into a caller's buffer:
    ///     the same widths, written to <paramref name="sigmas" /> (plan 15: the estimator passes the slots of its
    ///     prior-extended array, so no width array is copied over afterwards).
    /// </summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="nObservations">Number of historical observations represented by the kernels.</param>
    /// <param name="parameters">Kernel construction and observation-weight configuration.</param>
    /// <param name="sigmas">Receives one width per center; at least as long as <paramref name="mus" />, and not overlapping it.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="sigmas" /> is shorter than <paramref name="mus" />.</exception>
    internal static void ComputeSigmas(
        ReadOnlySpan<double> mus, double low, double high, int nObservations, ParzenEstimatorParameters parameters,
        Span<double> sigmas)
    {
        int n = mus.Length;
        double maxsigma = high - low;
        double minsigma;
        int nBins = 0;
        if (parameters.ConsiderMagicClip)
        {
            int nKernels = nObservations + 1;  // +1 for prior.
            double divisor = Math.Min(100.0, 1.0 + nKernels);
            minsigma = (high - low) / divisor;
            // One bin per minsigma of the domain: (high - low) / minsigma is the divisor, a whole number from 3 to 100.
            nBins = (int)divisor;
        }
        else
        {
            minsigma = Eps;
        }

        // A successful binning starts every width at minsigma and only raises
        // it to a gap between two values in [low, high]. Those widths are already
        // clipped, so only the sort fallback needs a separate clipping pass.
        if (parameters.ConsiderMagicClip
            && BinnedRawSigmas(mus, low, high, minsigma, nBins, parameters.ConsiderEndpoints, sigmas))
            return;
        SortedRawSigmas(mus, low, high, parameters.ConsiderEndpoints, sigmas);
        for (int t = 0; t < n; t++)
            sigmas[t] = MathUtil.Clip(sigmas[t], minsigma, maxsigma);
    }

    /// <summary>
    ///     Optuna's unclipped kernel widths, computed as <c>compute_sigmas</c> does: sort the centers, take each one's larger
    ///     distance to its sorted neighbors (the domain endpoints at both ends), and with <c>consider_endpoints=False</c> and
    ///     at least two centers drop the endpoint distance of the smallest and the largest.
    /// </summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates; not modified.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="considerEndpoints">Whether the domain endpoints count as neighbors of the smallest and largest center.</param>
    /// <returns>One unclipped width per center, in the centers' order.</returns>
    internal static double[] SortedRawSigmas(double[] mus, double low, double high, bool considerEndpoints)
    {
        var sigmas = new double[mus.Length];
        SortedRawSigmas(mus, low, high, considerEndpoints, sigmas);
        return sigmas;
    }

    /// <summary>
    ///     <see cref="SortedRawSigmas(double[], double, double, bool)" /> into a caller's buffer: the same widths, in the
    ///     centers' order.
    /// </summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates; not modified.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="considerEndpoints">Whether the domain endpoints count as neighbors of the smallest and largest center.</param>
    /// <param name="sigmas">Receives one unclipped width per center; at least as long as <paramref name="mus" />.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="sigmas" /> is shorter than <paramref name="mus" />.</exception>
    internal static void SortedRawSigmas(
        ReadOnlySpan<double> mus, double low, double high, bool considerEndpoints, Span<double> sigmas)
    {
        int n = mus.Length;

        // sorted_indices = np.argsort(mus). Stable — exact for distinct mus. NumPy 2.x sorts float64
        // with x86-simd-sort, whose tie order is not portably reproducible; see the class remark for
        // the (documented) divergence this leaves on repeated numerical observations.
        var sortedIndices = StableArgsort(mus);

        // sorted_mus_with_endpoints = [low, *sorted_mus, high].
        Span<double> swe = n <= 128 ? stackalloc double[n + 2] : new double[n + 2];
        swe[0] = low;
        for (int t = 0; t < n; t++)
            swe[t + 1] = mus[sortedIndices[t]];
        swe[^1] = high;

        // sorted_sigmas = maximum(swe[1:-1] - swe[0:-2], swe[2:] - swe[1:-1]).
        // All centers are in swe, so write directly into the inverse
        // permutation without allocating another vector of widths.
        for (int t = 0; t < n; t++)
        {
            double left = swe[t + 1] - swe[t];
            double right = swe[t + 2] - swe[t + 1];
            sigmas[sortedIndices[t]] = !considerEndpoints && n > 1 && t == 0 ? right
                : !considerEndpoints && n > 1 && t == n - 1 ? left
                : Math.Max(left, right);
        }
    }

    /// <summary>
    ///     Unclipped kernel widths that clip to exactly what <see cref="SortedRawSigmas(double[], double, double, bool)" /> clips to, found in O(n) without
    ///     sorting, or <see langword="null" /> when that cannot be proven for these centers (the caller then sorts).
    /// </summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates; not modified.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="minsigma">The magic-clip floor every width is clipped up to; the bin width.</param>
    /// <param name="nBins">How many bins of width <paramref name="minsigma" /> cover the domain.</param>
    /// <param name="considerEndpoints">Whether the domain endpoints count as neighbors of the smallest and largest center.</param>
    /// <returns>One width per center, in the centers' order, or <see langword="null" />.</returns>
    /// <remarks>
    ///     <para>The idea is Rustuna's <c>binned_sigmas</c> (rustuna_core/src/parzen_estimator/model.rs): a width is the
    ///     larger distance to the two sorted neighbors, floored at <c>minsigma</c> by the clip, so a neighbor nearer than
    ///     <c>minsigma</c> cannot change it. Bin the centers at that width. A center that is neither the smallest nor the
    ///     largest of its bin has both sorted neighbors inside the bin, so its width clips to <c>minsigma</c>; only each
    ///     bin's extremes can have a farther neighbor, and that neighbor is the adjacent non-empty bin's extreme (or the
    ///     domain endpoint). Rustuna's version can differ from the sort in the last bits where rounding puts a center in
    ///     a neighboring bin; this one checks instead of trusting the binning.</para>
    ///     <para><b>Why the result is exact.</b> Bin assignment <c>floor((v - low) / minsigma)</c> is monotone in
    ///     <c>v</c> (IEEE subtraction, division by a positive constant and floor all are), so the bins are contiguous runs
    ///     of the sorted order, and equal centers share a bin. A bin's smallest center is taken at its first index and its
    ///     largest at its last index, which are the positions a stable sort puts first and last among equal values; the
    ///     neighbor distances are the same subtractions of the same operands the sort makes. Every bin is verified to span
    ///     at most <c>minsigma</c> (<c>max - min &lt;= minsigma</c>, computed); since IEEE subtraction is monotone in its
    ///     operands, every in-bin neighbor distance is then at most <c>minsigma</c> too, so leaving those distances out
    ///     changes no clipped width. Any bin wider than that, a center outside the domain or NaN, fewer than two
    ///     centers, or a degenerate domain returns <see langword="null" />. <c>TpeBinnedSigmasTests</c> compares the two
    ///     paths bit for bit over random, tied, clustered and bin-edge inputs.</para>
    /// </remarks>
    internal static double[]? BinnedRawSigmas(
        double[] mus, double low, double high, double minsigma, int nBins, bool considerEndpoints)
    {
        var sigmas = new double[mus.Length];
        return BinnedRawSigmas(mus, low, high, minsigma, nBins, considerEndpoints, sigmas) ? sigmas : null;
    }

    /// <summary>
    ///     <see cref="BinnedRawSigmas(double[], double, double, double, int, bool)" /> into a caller's buffer: true with
    ///     the widths written to <paramref name="sigmas" />, or false with <paramref name="sigmas" /> untouched when the
    ///     binned widths cannot be proven exact (the caller then sorts).
    /// </summary>
    /// <param name="mus">Kernel centers in transformed numerical coordinates; not modified.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="minsigma">The magic-clip floor every width is clipped up to; the bin width.</param>
    /// <param name="nBins">How many bins of width <paramref name="minsigma" /> cover the domain.</param>
    /// <param name="considerEndpoints">Whether the domain endpoints count as neighbors of the smallest and largest center.</param>
    /// <param name="sigmas">Receives one width per center on success; at least as long as <paramref name="mus" />.</param>
    /// <returns>Whether the widths were written.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="sigmas" /> is shorter than <paramref name="mus" />.</exception>
    /// <remarks>
    ///     <para>Every check that can refuse runs before the first write, so a refusal leaves the buffer as it was.</para>
    ///     <para>
    ///         Whole blocks classify centers together. Short inputs and remaining centers use
    ///         scalar classification. Both update extrema in input order with <see cref="AddToBin" />.
    ///     </para>
    /// </remarks>
    internal static bool BinnedRawSigmas(
        ReadOnlySpan<double> mus, double low, double high, double minsigma, int nBins, bool considerEndpoints,
        Span<double> sigmas)
    {
        int n = mus.Length;
        if (n < 2 || nBins < 1 || nBins > 100 || !(high > low) || !(minsigma > 0) || !double.IsFinite(minsigma))
            return false;

        // Keep each pair of extrema beside its two stable-sort positions.
        Span<Bin> extrema = stackalloc Bin[nBins];
        extrema.Fill(new Bin
        {
            Bounds = Vector128.Create(double.PositiveInfinity, double.NegativeInfinity),
            Positions = Vector128.Create(-1L)
        });
        int center = 0;
        // Two-wide classification needs a longer row on .NET 8. AVX
        // without AVX2 can also process four centers per instruction.
#if NET10_0_OR_GREATER
        const int minCenters = 8;
        const int minAvxCenters = 16;
#else
        int minCenters = System.Numerics.Vector<double>.Count == 2 ? 32 : 8;
        const int minAvxCenters = 1024;
#endif
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= minCenters)
        {
            // Vector path: the domain test and the bins of a whole vector of centers at once. Each lane's bin is the
            // scalar expression's: one IEEE subtraction, one division by the positive bin width, floor, the same minimum
            // with nBins - 1 (every operand is finite and the quotient non-negative, so the vector minimum and Math.Min
            // agree) and an exact conversion of a whole number below 100. A vector holding any center outside the domain
            // (or NaN) refuses, as the scalar test refuses at that center: a refusal discards everything and nothing has
            // been written, so where it is noticed does not matter. The lanes then update their bins in index order.
            int width = System.Numerics.Vector<double>.Count;
            var lowVector = new System.Numerics.Vector<double>(low);
            var highVector = new System.Numerics.Vector<double>(high);
            var binWidth = new System.Numerics.Vector<double>(minsigma);
            var highestBin = new System.Numerics.Vector<double>(nBins - 1);
            ref double source = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(mus);
            if (width == 2 && Avx.IsSupported && n >= minAvxCenters && double.IsFinite(low) && double.IsFinite(high))
            {
                var lo = Vector256.Create(low);
                var hi = Vector256.Create(high);
                var step = Vector256.Create(minsigma);
                var last = Vector256.Create((double)(nBins - 1));
                for (; center <= n - 4; center += 4)
                {
                    var values = Vector256.LoadUnsafe(ref source, (nuint)center);
                    var inRange = Avx.And(Avx.CompareGreaterThanOrEqual(values, lo), Avx.CompareLessThanOrEqual(values, hi));
                    if (Avx.MoveMask(inRange) != 0b1111)
                        return false;
                    var bins = Avx.Min(Avx.Divide(Avx.Subtract(values, lo), step), last);
                    var indices = Avx.ConvertToVector128Int32WithTruncation(bins);
                    AddToBin(values.GetElement(0), indices.GetElement(0), center, extrema);
                    AddToBin(values.GetElement(1), indices.GetElement(1), center + 1, extrema);
                    AddToBin(values.GetElement(2), indices.GetElement(2), center + 2, extrema);
                    AddToBin(values.GetElement(3), indices.GetElement(3), center + 3, extrema);
                }
            }
            for (; center <= n - width; center += width)
            {
                System.Numerics.Vector<double> v = System.Numerics.Vector.LoadUnsafe(ref source, (nuint)center);
                if (!(System.Numerics.Vector.GreaterThanOrEqualAll(v, lowVector)
                      && System.Numerics.Vector.LessThanOrEqualAll(v, highVector)))
                    return false;
                // Quotients are nonnegative and bin indices fit in int32.
                // Truncation is floor here. Avoid emulated int64 conversions
                // and update the extrema in input order, including tied centers.
                var bounded = System.Numerics.Vector.Min((v - lowVector) / binWidth, highestBin);
                if ((width == 4 && Avx.IsSupported) || (width == 2 && Sse2.IsSupported))
                {
                    var indices = width == 4
                        ? Avx.ConvertToVector128Int32WithTruncation(bounded.AsVector256())
                        : Sse2.ConvertToVector128Int32WithTruncation(bounded.AsVector128());
                    AddToBin(v[0], indices.GetElement(0), center, extrema);
                    AddToBin(v[1], indices.GetElement(1), center + 1, extrema);
                    if (width == 4)
                    {
                        AddToBin(v[2], indices.GetElement(2), center + 2, extrema);
                        AddToBin(v[3], indices.GetElement(3), center + 3, extrema);
                    }
                    continue;
                }
                System.Numerics.Vector<long> bins = System.Numerics.Vector.ConvertToInt64(System.Numerics.Vector.Floor(bounded));
                for (int lane = 0; lane < width; lane++)
                    AddToBin(v[lane], (int)bins[lane], center + lane, extrema);
            }
        }
        // Scalar path: the centers after the last whole vector, or every center.
        for (; center < n; center++)
        {
            double v = mus[center];
            // Outside the domain (or NaN): the sort handles it; the bins assume every center lies in [low, high].
            if (!(v >= low && v <= high))
                return false;
            int bin = (int)Math.Min(Math.Floor((v - low) / minsigma), nBins - 1);
            AddToBin(v, bin, center, extrema);
        }

        // The proof's condition: every in-bin neighbor distance is at most minsigma, which holds when each bin's span is.
        // Empty bins have span -infinity from their sentinel bounds. They pass
        // this check without a separate, hard-to-predict occupancy branch.
        bool dense = n > 3 * nBins;
        if (n >= 16 && n < 2 * nBins)
        {
            // With few centers per bin the occupancy branch is unpredictable.
            // Pack occupied bins in order as we check them. The destination
            // never overtakes the source, and stable center indices stay intact.
            int occupied = 0;
            for (int b = 0; b < nBins; b++)
            {
                var bin = extrema[b];
                if (!(bin.Max - bin.Min <= minsigma))
                    return false;
                extrema[occupied] = bin;
                occupied += bin.First >= 0 ? 1 : 0;
            }
            nBins = occupied;
        }
        else
        {
            for (int b = 0; b < nBins; b++)
                if (!(extrema[b].Max - extrema[b].Min <= minsigma))
                    return false;
        }

        // Every center not at its bin's extremes clips to minsigma; start everyone there and raise the extremes.
        sigmas.Slice(0, n).Fill(minsigma);

        // A gap between consecutive nonempty bins is shared by the previous
        // bin's last maximum and this bin's first minimum. Apply it to both ends
        // in one pass, keeping the same stable indices for duplicate centers.
        int previousIndex = -1;
        double previousMax = low;
        for (int b = 0; b < nBins; b++)
        {
            int i = extrema[b].First;
            if (i < 0)
                continue;
            double gap = extrema[b].Min - previousMax;
            // In dense histories most gaps cannot raise either width. Both
            // destinations already hold at least minsigma after the fill.
            if (!dense || !(gap <= minsigma))
            {
                if (previousIndex >= 0)
                    sigmas[previousIndex] = Math.Max(sigmas[previousIndex], gap);
                if (previousIndex >= 0 || considerEndpoints)
                    sigmas[i] = Math.Max(sigmas[i], gap);
            }
            previousIndex = extrema[b].Last;
            previousMax = extrema[b].Max;
        }
        if (considerEndpoints && previousIndex >= 0)
            sigmas[previousIndex] = Math.Max(sigmas[previousIndex], high - previousMax);
        return true;
    }

    private struct Bin
    {
        /// <summary>Smallest and largest observation in the bin, stored in lanes zero and one.</summary>
        internal Vector128<double> Bounds;
        /// <summary>Original observation indices associated with the minimum and maximum lanes.</summary>
        internal Vector128<long> Positions;
        /// <summary>Smallest value accumulated in this bin.</summary>
        internal readonly double Min => Bounds.GetElement(0);
        /// <summary>Largest value accumulated in this bin.</summary>
        internal readonly double Max => Bounds.GetElement(1);
        /// <summary>Index of the first occurrence of the minimum in observation order.</summary>
        internal readonly int First => (int)Positions.GetElement(0);
        /// <summary>Index of the last occurrence of the maximum in observation order.</summary>
        internal readonly int Last => (int)Positions.GetElement(1);
    }

    // The minimum keeps the first equal center and the maximum takes the last.
    // The input range check has excluded NaNs, so !(v < max) equals v >= max.
    // Apply the same mask to values and positions, preserving signed zeros.
    /// <summary>Updates a bin's extrema, retaining the first minimum and the last maximum when values tie.</summary>
    /// <param name="v">Observation to insert.</param>
    /// <param name="bin">Index of the bin receiving the observation.</param>
    /// <param name="index">Position in the original observation sequence.</param>
    /// <param name="extrema">Per-bin bounds and positions to update in place.</param>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void AddToBin(double v, int bin, int index, Span<Bin> extrema)
    {
        ref Bin slot = ref extrema[bin];
        if (Vector128.IsHardwareAccelerated)
        {
            var values = Vector128.Create(v);
            var take = Vector128.LessThan(values, slot.Bounds).AsInt64() ^ Vector128.Create(0L, -1L);
            slot.Bounds = Vector128.ConditionalSelect(take.AsDouble(), values, slot.Bounds);
            slot.Positions = Vector128.ConditionalSelect(take, Vector128.Create((long)index), slot.Positions);
            return;
        }

        if (v < slot.Min)
        {
            slot.Bounds = slot.Bounds.WithElement(0, v);
            slot.Positions = slot.Positions.WithElement(0, index);
        }
        if (v >= slot.Max)
        {
            slot.Bounds = slot.Bounds.WithElement(1, v);
            slot.Positions = slot.Positions.WithElement(1, index);
        }
    }

    /// <summary>
    ///     The stable argsort <see cref="ComputeSigmas(double[], double, double, int, ParzenEstimatorParameters)" /> uses: the permutation
    ///     <c>Enumerable.Range(0, n).OrderBy(i => values[i])</c> returns, with ties in index order, computed by
    ///     <see cref="Array.Sort{TKey, TValue}(TKey[], TValue[])" /> and an index sort of each run of equal keys.
    /// </summary>
    /// <param name="values">The values to order; not modified.</param>
    /// <returns>The indices of <paramref name="values" /> in ascending order of value, equal values by index.</returns>
    /// <remarks>
    ///     Why not the LINQ sort it replaces (Rustuna plan 13, item S6): it compares through a delegate and allocated
    ///     its key buffers per call, about 0.8 s of a 1,000-trial, 40-parameter TPE run. The result is the same
    ///     permutation: <see cref="Array.Sort{TKey, TValue}(TKey[], TValue[])" /> orders doubles as
    ///     <see cref="double.CompareTo(double)" /> does (NaN first, -0.0 equal to 0.0), which is what the LINQ sort's
    ///     default comparer used, and its only freedom, the order inside a run of equal keys, is undone by sorting each
    ///     run's indices.
    /// </remarks>
    internal static int[] StableArgsort(double[] values) => StableArgsort(values.AsSpan());

    /// <summary>
    ///     <see cref="StableArgsort(double[])" /> over a span (plan 15: the estimator's centers are a slice of its
    ///     prior-extended array): the same permutation, sorting a copy of the values as the array form sorted its clone.
    /// </summary>
    /// <param name="values">The values to order; not modified.</param>
    /// <returns>The indices of <paramref name="values" /> in ascending order of value, equal values by index.</returns>
    internal static int[] StableArgsort(ReadOnlySpan<double> values)
    {
        int n = values.Length;
        var keys = values.ToArray();
        var indices = new int[n];
        for (int i = 0; i < n; i++)
            indices[i] = i;
        Array.Sort(keys, indices);

        int runStart = 0;
        for (int i = 1; i <= n; i++)
        {
            // A run ends where the key changes by CompareTo, which groups NaNs together and -0.0 with 0.0.
            if (i == n || keys[i].CompareTo(keys[runStart]) != 0)
            {
                if (i - runStart > 1)
                    Array.Sort(indices, runStart, i - runStart);
                runStart = i;
            }
        }
        return indices;
    }

    /// <summary>The method behind the default weights delegate, which <see cref="CallWeightsFunc" /> recognizes by it.</summary>
    private static readonly System.Reflection.MethodInfo DefaultWeightsMethod =
        ((Func<int, double[]>)TpeTrialSplit.DefaultWeights).Method;

    /// <summary>
    ///     A <see cref="TpeTrialSplit.DefaultWeights" /> result and its argument; immutable once published, so any thread
    ///     may read an entry another thread wrote.
    /// </summary>
    private sealed class DefaultWeightsEntry
    {
        /// <summary>The argument the weights were computed for.</summary>
        internal readonly int N;

        /// <summary>The weights; never written after construction.</summary>
        internal readonly double[] Weights;

        /// <summary>Records one result.</summary>
        /// <param name="n">The argument.</param>
        /// <param name="weights">The weights computed for it.</param>
        internal DefaultWeightsEntry(int n, double[] weights)
        {
            N = n;
            Weights = weights;
        }
    }

    /// <summary>
    ///     The two most recent default-weight results (the below and above estimators of a trial ask for two sizes); a slot
    ///     is replaced as a whole, so a race between threads can only cost a recomputation.
    /// </summary>
    private static readonly DefaultWeightsEntry?[] RecentDefaultWeights = new DefaultWeightsEntry?[2];

    /// <summary>The slot the next new default-weight result replaces, alternating between the two.</summary>
    private static int _nextDefaultWeightsSlot;

    /// <summary>
    ///     <see cref="TpeTrialSplit.DefaultWeights" />(<paramref name="n" />), from <see cref="RecentDefaultWeights" />
    ///     when one of the two recent results is for <paramref name="n" />.
    /// </summary>
    /// <param name="n">The number of observations.</param>
    /// <returns>The default weights for <paramref name="n" /> observations; the caller must not write the array.</returns>
    private static double[] CachedDefaultWeights(int n)
    {
        for (int slot = 0; slot < RecentDefaultWeights.Length; slot++)
        {
            DefaultWeightsEntry? entry = System.Threading.Volatile.Read(ref RecentDefaultWeights[slot]);
            if (entry is not null && entry.N == n)
                return entry.Weights;
        }
        double[] weights = TpeTrialSplit.DefaultWeights(n);
        // The replaced slot alternates, so the other recent size stays; the index needs no lock (a lost update only
        // replaces the same slot twice).
        int replace = _nextDefaultWeightsSlot;
        _nextDefaultWeightsSlot = 1 - replace;
        System.Threading.Volatile.Write(ref RecentDefaultWeights[replace], new DefaultWeightsEntry(n, weights));
        return weights;
    }

    /// <summary>Python <c>_ParzenEstimator._call_weights_func</c>.</summary>
    /// <param name="weightsFunc">Callback returning one nonnegative finite weight per observation.</param>
    /// <param name="n">Number of vector entries to produce.</param>
    /// <returns>Validated nonnegative finite weights aligned with observations.</returns>
    /// <exception cref="NumSharp.ValueError">Returned weights contain negative or non-finite values, or are all zero.</exception>
    /// <exception cref="System.Exception">The configured observation-weight callback fails; its exception propagates.</exception>
    /// <remarks>
    ///     <b>The default weights are reused (2026-12-07 perf pass).</b> <see cref="TpeTrialSplit.DefaultWeights" />
    ///     depends on <paramref name="n" /> alone and never trips the guards below (every value is 1 or a positive
    ///     linspace point), so its recent results are kept and handed out again without the three validation passes: an
    ///     independent or multi-objective study builds two estimators per parameter per trial, nearly all with the sizes of
    ///     the previous call. The array handed out is only read: the constructor copies it into the extended, normalized
    ///     weights. Any other weights function is called and validated every time, as Optuna does.
    /// </remarks>
    private static double[] CallWeightsFunc(Func<int, double[]> weightsFunc, int n)
    {
        if (weightsFunc.Target is null && weightsFunc.Method == DefaultWeightsMethod)
            return CachedDefaultWeights(n);

        var wFull = weightsFunc(n);
        var w = wFull.Length > n ? wFull[..n] : wFull;

        // NOTE: the deprecated custom `weights` function is the only way to reach these guards
        // (the default `default_weights` never does). Optuna's f-string prints the array with NumPy's str(ndarray):
        // a common field width, a sign column when any element is negative, `0.` rather than `0.0`, scientific
        // notation past NumPy's thresholds and line wrapping at 75 characters. NumSharp's NDArray.ToString() is that
        // printer (np.array_str), so `[ 0.5  -0.25]` and `[0.]` come out as in Optuna (QA-48 a; a join of Python
        // float reprs gave `[0.5 -0.25]` and `[0.0]`).
        static string ArrRepr(double[] a)
        {
            using NDArray array = np.array(a);
            return array.ToString();
        }

        if (w.Any(x => x < 0))
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"The `weights` function is not allowed to return negative values {ArrRepr(w)}. " +
                $"The argument of the `weights` function is {n}."));
        if (w.Length > 0 && MathUtil.PairwiseSum(w) <= 0)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"The `weight` function is not allowed to return all-zero values {ArrRepr(w)}." +
                $" The argument of the `weights` function is {n}."));
        if (!w.All(double.IsFinite))
            throw new ValueError(
                "The `weights`function is not allowed to return infinite or NaN values " +
                string.Create(CultureInfo.InvariantCulture,
                    $"{ArrRepr(w)}. The argument of the `weights` function is {n}."));
        return w;
    }
}
