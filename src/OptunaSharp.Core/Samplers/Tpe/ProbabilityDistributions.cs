using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.Tpe;

/// <summary>
///     Port of <c>optuna/samplers/_tpe/probability_distributions.py</c>: the batched distribution
///     kinds and the <c>_MixtureOfProductDistribution</c> that back both the TPE sampler (Phase 2.8)
///     and <c>PedAnovaImportanceEvaluator</c> (Phase 2.7).
///
///     <para><b>[Misaligned] erf/ucrt tolerance.</b> The numerical kinds route their density through
///     <see cref="TruncNorm" /> → <see cref="Erf" />, whose scalar path is FreeBSD <c>s_erf</c> — ~1-3
///     ULP from Python's platform <c>math.erf</c> (ucrt on Windows). So sampled numerical values and
///     their log-densities agree with Optuna to a few ULP, not bit-for-bit (the same class of
///     divergence documented on <see cref="TruncNorm" />). RNG draw counts and order are identical, so
///     the study trajectory stays in lock-step regardless.</para>
/// </summary>
internal abstract class BatchedDistributions
{
}

/// <summary>Python <c>_BatchedCategoricalDistributions</c>.</summary>
internal sealed class BatchedCategoricalDistributions : BatchedDistributions
{
    /// <summary>Per-kernel categorical weights, shape <c>(n_kernels, n_choices)</c>.</summary>
    internal double[,] Weights { get; }

    /// <summary>Retains the per-kernel probabilities for each categorical choice.</summary>
    /// <param name="weights">Per-kernel categorical probabilities, with kernels as rows and choices as columns.</param>
    internal BatchedCategoricalDistributions(double[,] weights) => Weights = weights;
}

/// <summary>
///     Common base of the four numerical batched kinds (truncated normal / log-normal, continuous /
///     discrete). Mirrors the shared <c>mu</c>/<c>sigma</c>/<c>low</c>/<c>high</c> fields and the
///     <c>adapted_low</c>/<c>adapted_high</c>/<c>is_log</c>/<c>step</c> properties in Optuna.
/// </summary>
internal abstract class BatchedNumericalDistributions : BatchedDistributions
{
    /// <summary>Kernel centers in transformed numerical coordinates.</summary>
    internal double[] Mu { get; }
    /// <summary>Per-kernel standard deviations in transformed numerical coordinates.</summary>
    internal double[] Sigma { get; }
    /// <summary>Lower endpoint of the represented numerical domain.</summary>
    internal double Low { get; }
    /// <summary>Upper endpoint of the represented numerical domain.</summary>
    internal double High { get; }

    /// <summary>Retains numerical kernel centers, bandwidths, and external truncation bounds.</summary>
    /// <param name="mu">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="sigma">Kernel standard deviations in transformed coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    protected BatchedNumericalDistributions(double[] mu, double[] sigma, double low, double high)
    {
        Mu = mu;
        Sigma = sigma;
        Low = low;
        High = high;
    }

    /// <summary>Lower truncation bound in kernel coordinates, expanded by half a bin for discrete domains.</summary>
    internal abstract double AdaptedLow { get; }
    /// <summary>Upper truncation bound in kernel coordinates, expanded by half a bin for discrete domains.</summary>
    internal abstract double AdaptedHigh { get; }
    /// <summary>Whether numerical kernels are represented in logarithmic coordinates.</summary>
    internal abstract bool IsLog { get; }

    /// <summary>Discretization step; <c>0.0</c> for the continuous kinds (Python's <c>step</c> property).</summary>
    internal abstract double Step { get; }
}

/// <summary>Python <c>_BatchedTruncNormDistributions</c>.</summary>
internal sealed class BatchedTruncNormDistributions : BatchedNumericalDistributions
{
    /// <summary>Creates continuous Gaussian kernels truncated directly in parameter space.</summary>
    /// <param name="mu">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="sigma">Kernel standard deviations in transformed coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    internal BatchedTruncNormDistributions(double[] mu, double[] sigma, double low, double high)
        : base(mu, sigma, low, high) { }

    /// <inheritdoc />
    internal override double AdaptedLow => Low;
    /// <inheritdoc />
    internal override double AdaptedHigh => High;
    /// <inheritdoc />
    internal override bool IsLog => false;
    /// <inheritdoc />
    internal override double Step => 0.0;
}

/// <summary>Python <c>_BatchedTruncLogNormDistributions</c>.</summary>
internal sealed class BatchedTruncLogNormDistributions : BatchedNumericalDistributions
{
    /// <summary>Creates continuous Gaussian kernels truncated in logarithmic parameter space.</summary>
    /// <param name="mu">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="sigma">Kernel standard deviations in transformed coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    internal BatchedTruncLogNormDistributions(double[] mu, double[] sigma, double low, double high)
        : base(mu, sigma, low, high) { }

    /// <inheritdoc />
    internal override double AdaptedLow => Math.Log(Low);
    /// <inheritdoc />
    internal override double AdaptedHigh => Math.Log(High);
    /// <inheritdoc />
    internal override bool IsLog => true;
    /// <inheritdoc />
    internal override double Step => 0.0;
}

/// <summary>Python <c>_BatchedDiscreteTruncNormDistributions</c>.</summary>
internal sealed class BatchedDiscreteTruncNormDistributions : BatchedNumericalDistributions
{
    private readonly double _step;

    /// <summary>Creates Gaussian kernels whose bins represent quantized numerical choices.</summary>
    /// <param name="mu">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="sigma">Kernel standard deviations in transformed coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="step">Positive spacing between adjacent quantized numerical values.</param>
    internal BatchedDiscreteTruncNormDistributions(double[] mu, double[] sigma, double low, double high, double step)
        : base(mu, sigma, low, high) => _step = step;

    /// <inheritdoc />
    internal override double AdaptedLow => Low - _step / 2.0;
    /// <inheritdoc />
    internal override double AdaptedHigh => High + _step / 2.0;
    /// <inheritdoc />
    internal override bool IsLog => false;
    /// <inheritdoc />
    internal override double Step => _step;
}

/// <summary>Python <c>_BatchedDiscreteTruncLogNormDistributions</c>.</summary>
internal sealed class BatchedDiscreteTruncLogNormDistributions : BatchedNumericalDistributions
{
    private readonly double _step;

    /// <summary>Creates logarithmic Gaussian kernels whose bins represent quantized numerical choices.</summary>
    /// <param name="mu">Kernel centers in transformed numerical coordinates.</param>
    /// <param name="sigma">Kernel standard deviations in transformed coordinates.</param>
    /// <param name="low">Lower endpoint of the numerical domain.</param>
    /// <param name="high">Upper endpoint of the numerical domain.</param>
    /// <param name="step">Positive spacing between adjacent quantized numerical values.</param>
    internal BatchedDiscreteTruncLogNormDistributions(double[] mu, double[] sigma, double low, double high, double step)
        : base(mu, sigma, low, high) => _step = step;

    /// <inheritdoc />
    internal override double AdaptedLow => Math.Log(Low - _step / 2.0);
    /// <inheritdoc />
    internal override double AdaptedHigh => Math.Log(High + _step / 2.0);
    /// <inheritdoc />
    internal override bool IsLog => true;
    /// <inheritdoc />
    internal override double Step => _step;
}

/// <summary>Python <c>_MixtureOfProductDistribution</c>.</summary>
internal sealed class MixtureOfProductDistribution
{
    /// <summary>
    ///     A bound below which <c>exp</c> is exactly <c>+0.0</c>: <c>exp(-746)</c> is about 0.42 of half the smallest
    ///     subnormal (2^-1075, about 2.5e-324), so a correctly rounded result is zero, and NumPy's and .NET's <c>exp</c>
    ///     return zero for every input below the underflow point (about -745.1332; glibc, ucrt and Apple's libm alike).
    ///     <see cref="LogPdf" /> stores <c>0.0</c> for such terms instead of calling <see cref="Math.Exp" />, whose underflow
    ///     path costs about three normal calls; <c>TpeExpUnderflowTests</c> pins that <see cref="Math.Exp" /> returns
    ///     <c>+0.0</c> below it on the platform that runs the tests.
    /// </summary>
    internal const double ExpIsZeroBelow = VectorMath.ExpIsZeroBelow;

    /// <summary>Nonnegative mixture-component probabilities, in shared kernel order.</summary>
    internal double[] Weights { get; }
    /// <summary>Coordinate distributions sharing the same mixture-component index.</summary>
    internal IReadOnlyList<BatchedDistributions> Distributions { get; }

    /// <summary>Retains mixture weights and the coordinate distributions sharing each kernel index.</summary>
    /// <param name="weights">Nonnegative weights aligned with mixture components.</param>
    /// <param name="distributions">Coordinate distributions sharing the same mixture component ordering.</param>
    /// <param name="kernelCount">Logical length of fitted columns, including the prior, independent of custom weight length.</param>
    internal MixtureOfProductDistribution(double[] weights, IReadOnlyList<BatchedDistributions> distributions,
        int? kernelCount = null)
    {
        Weights = weights;
        Distributions = distributions;
        _kernelCount = kernelCount;
    }

    private readonly int? _kernelCount;

    /// <summary>
    ///     Python <c>_MixtureOfProductDistribution.sample(rng, batch_size)</c> — returns a
    ///     <c>(batch_size, n_dim)</c> array of samples in the original internal repr (log undone,
    ///     discrete grids snapped). The RNG draws are, in order: one <c>choice</c> over the mixture
    ///     weights (<c>batch_size</c> uniforms), one <c>rand(batch_size)</c> per categorical dim in
    ///     dim order, then a single <c>uniform(0, 1, (n_numerical, batch_size))</c> for all numerical
    ///     dims — matching Optuna byte-for-byte so the whole study stays RNG-aligned.
    /// </summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="batchSize">Number of candidate vectors to draw from the mixture.</param>
    /// <param name="buffer">Optional private matrix. Every entry is overwritten before use.</param>
    /// <returns>A sample-by-parameter matrix in internal distribution representation, with logarithms undone and discrete bins snapped.</returns>
    internal double[,] Sample(LazyRandomState rng, int batchSize, double[,]? buffer = null)
    {
        int nDim = Distributions.Count;
        if (batchSize < 0)
            throw new NumSharp.ValueError("negative dimensions are not allowed");
        Span<int> activeIndices = batchSize <= 128 ? stackalloc int[batchSize] : new int[batchSize];
        Choice(rng, Weights, activeIndices);
        var ret = buffer is not null && buffer.GetLength(0) == batchSize && buffer.GetLength(1) == nDim
            ? buffer : new double[batchSize, nDim];

        // Store column numbers only. The distributions already own the
        // ordered numerical bounds, log flags and step sizes.
        Span<int> numericalInds = nDim <= 128 ? stackalloc int[nDim] : new int[nDim];
        int nNum = 0, nDiscrete = 0;
        bool hasLog = false;
        for (int i = 0; i < nDim; i++)
        {
            if (Distributions[i] is BatchedCategoricalDistributions cat)
            {
                SampleCategorical(cat, rng, activeIndices, ret, i);
            }
            else
            {
                var num = (BatchedNumericalDistributions)Distributions[i];
                numericalInds[nNum++] = i;
                if (num.Step != 0.0) nDiscrete++;
                hasLog |= num.IsLog;
            }
        }

        if (nNum > 0)
        {
            int total = nNum * batchSize;
            // The quantiles, the standardized bounds, loc, scale and the ppf results: six grids of `total` in one rented
            // buffer, each used through a span of exactly that length (2026-12-07 perf pass: six arrays per ask before).
            // Every grid is fully written before it is read, and the ppf sees the same `total` elements as before.
            double[] grids = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(6 * total, 1));
            try
            {
                var quantiles = new Span<double>(grids, 0, total);
                var aFlat = new Span<double>(grids, total, total);
                var bFlat = new Span<double>(grids, 2 * total, total);
                var loc = new Span<double>(grids, 3 * total, total);
                var scale = new Span<double>(grids, 4 * total, total);
                var ppf = new Span<double>(grids, 5 * total, total);

                // _truncnorm.rvs draws random_state.uniform(0, 1, size=(n_num, batch)) in C order.
                NumPyDraws.RandomSample(rng.Rng, quantiles);

                for (int d = 0; d < nNum; d++)
                {
                    var nd = (BatchedNumericalDistributions)Distributions[numericalInds[d]];
                    double adaptedLow = nd.AdaptedLow;
                    double adaptedHigh = nd.AdaptedHigh;
                    for (int s = 0; s < batchSize; s++)
                    {
                        int idx = d * batchSize + s;
                        double mu = nd.Mu[activeIndices[s]];
                        double sigma = nd.Sigma[activeIndices[s]];
                        aFlat[idx] = (adaptedLow - mu) / sigma;
                        bFlat[idx] = (adaptedHigh - mu) / sigma;
                        loc[idx] = mu;
                        scale[idx] = sigma;
                    }
                }

                TruncNorm.Ppf(quantiles, aFlat, bFlat, ppf, activeIndices);
                for (int d = 0; d < nNum; d++)
                {
                    int col = numericalInds[d];
                    for (int s = 0; s < batchSize; s++)
                    {
                        int idx = d * batchSize + s;
                        ret[s, col] = ppf[idx] * scale[idx] + loc[idx];
                    }
                }
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(grids);
            }

            // ret[:, log_inds] = np.exp(ret[:, log_inds]) — undo the log transform.
            if (hasLog)
                foreach (int col in numericalInds[..nNum])
                    if (((BatchedNumericalDistributions)Distributions[col]).IsLog)
                        for (int s = 0; s < batchSize; s++)
                            ret[s, col] = Math.Exp(ret[s, col]);
            // ret[:, disc_inds] = clip(low + round((v - low) / step) * step, low, high). NumPy clips the (n, k) block
            // against per-column bounds: with one discrete column (k == 1) the bounds broadcast with stride 0 and NumPy
            // runs its const loop (a tie keeps the value); with two or more the inner loop walks the columns and runs
            // the general loop (a tie takes the bound). The two differ only at a zero tie (QA-30).
            if (nDiscrete == 0) return ret;
            bool constLoop = nDiscrete == 1;
            foreach (int col in numericalInds[..nNum])
            {
                var nd = (BatchedNumericalDistributions)Distributions[col];
                if (nd.Step == 0.0) continue;
                double low = nd.Low, high = nd.High, step = nd.Step;
                for (int s = 0; s < batchSize; s++)
                {
                    double v = ret[s, col];
                    double rounded = low + Math.Round((v - low) / step, MidpointRounding.ToEven) * step;
                    ret[s, col] = constLoop ? MathUtil.Clip(rounded, low, high) : MathUtil.ClipGeneral(rounded, low, high);
                }
            }
        }

        return ret;
    }

    /// <summary>Samples one categorical column using the selected kernels and a uniform draw per candidate.</summary>
    /// <param name="cat">Choice probabilities by kernel and category.</param>
    /// <param name="rng">Generator used for the batch of uniform quantiles.</param>
    /// <param name="activeIndices">Kernel index for each candidate row.</param>
    /// <param name="result">Candidate matrix receiving the zero-based choice indices.</param>
    /// <param name="column">Parameter column to populate.</param>
    private static void SampleCategorical(BatchedCategoricalDistributions cat, LazyRandomState rng,
        ReadOnlySpan<int> activeIndices, double[,] result, int column)
    {
        int size = activeIndices.Length;
        Span<double> quantiles = size <= 128 ? stackalloc double[size] : new double[size];
        NumPyDraws.RandomSample(rng.Rng, quantiles);
        int nChoices = cat.Weights.GetLength(1);
        for (int s = 0; s < size; s++)
        {
            double acc = 0.0;
            int count = 0;
            for (int c = 0; c < nChoices; c++)
            {
                acc += cat.Weights[activeIndices[s], c];
                // NumPy overrides the final cumulative probability with 1.
                if ((c == nChoices - 1 ? 1.0 : acc) < quantiles[s])
                    count++;
            }
            result[s, column] = count;
        }
    }

    /// <summary>
    ///     NumPy <c>rng.choice(len(weights), p=weights, size=size)</c>: cdf = cumsum(weights) (sequential),
    ///     cdf /= cdf[-1], then <c>cdf.searchsorted(random_sample(size), side='right')</c>. Replicated
    ///     directly because NumSharp's <c>choice</c> uses <c>side='left'</c> (see the BruteForce ledger).
    /// </summary>
    /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
    /// <param name="weights">Nonnegative weights aligned with mixture components.</param>
    /// <param name="result">Receives one index per candidate.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="weights" /> is empty.</exception>
    private static void Choice(LazyRandomState rng, double[] weights, Span<int> result)
    {
        int size = result.Length;
        int n = weights.Length;
        // The cdf and the uniforms in one rented buffer, each used through a span of its exact length (2026-12-07 perf
        // pass: two arrays per ask, the cdf as long as the history); the values and the draws are the same.
        double[] buffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n + size, 1));
        try
        {
            var cdf = new Span<double>(buffer, 0, n);
            double acc = 0.0;
            for (int i = 0; i < n; i++)
            {
                acc += weights[i];  // np.cumsum: sequential prefix sum.
                cdf[i] = acc;
            }
            // weights is never empty here (the prior kernel is always present); an empty one throws as cdf[n - 1] did.
            double last = cdf[n - 1];
            for (int i = 0; i < n; i++)
                cdf[i] /= last;

            var u = new Span<double>(buffer, n, size);
            NumPyDraws.RandomSample(rng.Rng, u);
            for (int j = 0; j < size; j++)
                result[j] = BisectRight(cdf, u[j]);
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(buffer);
        }
    }

    /// <summary>Python <c>_MixtureOfProductDistribution.log_pdf(x)</c>, with <c>x</c> shape <c>(n_samples, dim)</c>.</summary>
    /// <param name="x">Input numerical coordinates or observation rows.</param>
    /// <returns>One mixture log probability density per sample row.</returns>
    /// <exception cref="System.InvalidOperationException">A coordinate uses an unknown batched-distribution implementation.</exception>
    internal double[] LogPdf(double[,] x)
    {
        var result = new double[x.GetLength(0)];
        Evaluate(x, result, select: false);
        return result;
    }

    /// <summary>First maximum of logBelow - LogPdf(x), including NumPy's first-NaN rule.</summary>
    /// <param name="x">Candidate rows in the mixture's internal coordinate order.</param>
    /// <param name="logBelow">Log density of each candidate under the below mixture.</param>
    /// <returns>Index of the first maximum, or the first NaN score if any occur.</returns>
    /// <exception cref="NumSharp.ValueError">There are no candidates or the density count differs from the row count.</exception>
    internal int BestCandidate(double[,] x, Span<double> logBelow)
    {
        if (x.Length == 0)
            throw new ValueError("The size of `samples` must be positive, but got 0.");
        if (x.GetLength(0) != logBelow.Length)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"The sizes of `samples` and `acquisition_func_vals` must be same, but got " +
                $"(samples.size, acquisition_func_vals.size) = ({x.GetLength(0)}, {logBelow.Length})."));

        return Evaluate(x, logBelow, select: true);
    }

    /// <summary>Keep the below densities local to the two evaluations that select the winning row.</summary>
    /// <param name="samples">Candidate matrix with one parameter per column.</param>
    /// <param name="below">
    ///     Mixture fitted to the preferred trials, supplying the numerator of the density ratio.
    /// </param>
    /// <returns>Index of the row selected by the below-to-above log density ratio.</returns>
    /// <exception cref="NumSharp.ValueError">The candidate matrix has no elements.</exception>
    internal int SelectCandidate(double[,] samples, MixtureOfProductDistribution below)
    {
        int count = samples.GetLength(0);
        Span<double> logBelow = count <= 128 ? stackalloc double[count] : new double[count];
        below.Evaluate(samples, logBelow, select: false);
        return BestCandidate(samples, logBelow);
    }

    // In density mode, fill every row of values. In selection mode, values holds
    // the exact below log densities and the caller only needs the winning index.
    /// <summary>Evaluates mixture log densities or selects the best density ratio against this mixture.</summary>
    /// <param name="x">Candidate coordinates with one row per sample.</param>
    /// <param name="values">
    ///     Destination for log densities in evaluation mode, or the below log densities in selection mode.
    /// </param>
    /// <param name="select">True to select a winner while allowing bounds to rule out losing candidates.</param>
    /// <returns>The winning row index in selection mode, otherwise zero.</returns>
    /// <exception cref="System.InvalidOperationException">
    ///     A column has an unknown batched distribution type.
    /// </exception>
    /// <exception cref="System.IndexOutOfRangeException">A categorical index is outside its choice table.</exception>
    /// <exception cref="System.OverflowException">
    ///     The candidate and kernel counts overflow the workspace size.
    /// </exception>
    private int Evaluate(double[,] x, Span<double> values, bool select)
    {
        int nSamples = x.GetLength(0);
        int dim = x.GetLength(1);
        int nKernels = Weights.Length;
        // weighted_log_pdf, (n_samples, n_kernels) row-major in a rented buffer (plan 13, item S6): at TPE's 24 candidates
        // and a thousand kernels it is 192 KB, a large-object-heap allocation per call, which kept background GCs busy
        // and made the sampler wait for them. Clear immediately before the first
        // accumulation. Continuous screening overwrites one row and needs no clear.
        double[] weightedLogPdf = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(checked(nSamples * nKernels), 1));
        try
        {
            if (dim == 0)
                Array.Clear(weightedLogPdf, 0, nSamples * nKernels);

            Span<int> contCols = dim <= 128 ? stackalloc int[dim] : new int[dim];
            int continuous = 0;

            for (int i = 0; i < dim; i++)
            {
                switch (Distributions[i])
                {
                    case BatchedCategoricalDistributions cat:
                        if (continuous == i)
                            Array.Clear(weightedLogPdf, 0, nSamples * nKernels);
                        AddCategoricalLogPdf(x, i, cat.Weights, weightedLogPdf, nKernels);
                        break;

                    case BatchedNumericalDistributions num when num.Step == 0.0:
                        contCols[continuous++] = i;
                        break;
                    case BatchedNumericalDistributions dtn:
                        // Discrete kind (truncated normal or log-normal).
                        if (continuous == i)
                            Array.Clear(weightedLogPdf, 0, nSamples * nKernels);
                        AddDiscreteLogPdf(x, i, dtn, weightedLogPdf, _kernelCount ?? dtn.Mu.Length);
                        break;

                    default:
                        throw new InvalidOperationException("Unknown batched distribution kind.");
                }
            }


            // The kernels' log weights (first n_kernels) and one candidate's exp terms (next n_kernels) share one rented
            // buffer (2026-12-07 perf pass: two history-sized arrays per call before). Both are fully written before they
            // are read, and the pairwise sum reads exactly the candidate's n_kernels terms, as it read the whole array.
            double[] kernelRows = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(2 * nKernels, 1));
            try
            {
                // weighted_log_pdf += np.log(self.weights[np.newaxis]). Each kernel's log weight is the same for every
                // sample, so it is taken once per kernel (plan 13, item S6); Math.Log is deterministic, so the sums keep
                // their bits.
                var logWeights = new Span<double>(kernelRows, 0, nKernels);
                for (int k = 0; k < nKernels; k++)
                    logWeights[k] = Math.Log(Weights[k]);

                if (continuous > 0)
                {
                    int winner = AddContinuousLogPdf(x, weightedLogPdf, contCols[..continuous],
                        select && continuous == dim ? values : default, kernelRows);
                    if (winner >= 0)
                        return winner;
                }

                // np.log(np.exp(weighted_log_pdf - max_[:, None]).sum(axis=1)) + max_, with -inf max_ -> 0.
                int best = 0;
                double bestScore = double.NegativeInfinity;
                for (int s = 0; s < nSamples; s++)
                {
                    var row = weightedLogPdf.AsSpan(s * nKernels, nKernels);
                    AccumulateLogRow(row, logWeights);
                    double max = MathUtil.MaxFromNegativeInfinity(row);
                    if (select && double.IsFinite(max) && double.IsFinite(values[s]))
                    {
                        // The largest term contributes exp(0) = 1. Every other
                        // contribution is nonnegative. Tighten this bound only if needed.
                        if (values[s] - max < bestScore)
                            continue;
                        if (s != 0 && nKernels >= 32 && values[s] - VectorMath.LowerLogDensity(row, max) < bestScore)
                            continue;
                    }

                    double logPdf = VectorMath.LogSumExp(row, max, kernelRows);
                    if (!select)
                    {
                        values[s] = logPdf;
                        continue;
                    }
                    double score = values[s] - logPdf;
                    // A collapsed discrete interval can give -inf in both mixtures (QA-29).
                    // NumPy takes the first NaN and keeps the first maximum even for signed-zero ties.
                    if (double.IsNaN(score))
                        return s;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        best = s;
                    }
                }
                return best;
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(kernelRows);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(weightedLogPdf);
        }
    }

    // Group candidates with the same choice and apply one column of log
    // weights to all of them. A row still receives exactly one addition
    // per dimension in the original order, including zero weights.
    /// <summary>Groups candidates by category so each selected log weight is computed once per kernel.</summary>
    /// <param name="x">Candidate coordinates in internal representation.</param>
    /// <param name="column">Column containing the category indices.</param>
    /// <param name="weights">Choice probabilities indexed by kernel and category.</param>
    /// <param name="weightedLogPdf">Row-major candidate-by-kernel log totals to update.</param>
    /// <param name="nKernels">Number of active kernels per row.</param>
    /// <exception cref="System.IndexOutOfRangeException">
    ///     A candidate's choice index is outside the weight table.
    /// </exception>
    private static void AddCategoricalLogPdf(double[,] x, int column, double[,] weights,
        double[] weightedLogPdf, int nKernels)
    {
        int choices = weights.GetLength(1), samples = x.GetLength(0);
        Span<int> head = choices <= 256 ? stackalloc int[choices] : new int[choices];
        Span<int> next = samples <= 128 ? stackalloc int[samples] : new int[samples];
        head.Fill(-1);
        for (int s = samples - 1; s >= 0; s--)
        {
            long choice = (long)x[s, column];
            if ((ulong)choice >= (ulong)choices)
                throw new IndexOutOfRangeException();
            next[s] = head[(int)choice];
            head[(int)choice] = s;
        }

        double[]? rented = null;
        Span<double> logs = nKernels <= 128 ? stackalloc double[nKernels]
            : (rented = System.Buffers.ArrayPool<double>.Shared.Rent(nKernels)).AsSpan(0, nKernels);
        try
        {
            for (int c = 0; c < choices; c++)
            {
                if (head[c] < 0) continue;
                for (int k = 0; k < nKernels; k++)
                    logs[k] = Math.Log(weights[k, c]);
                for (int s = head[c]; s >= 0; s = next[s])
                    AccumulateLogRow(weightedLogPdf.AsSpan(s * nKernels, nKernels), logs);
            }
        }
        finally
        {
            if (rented is not null)
                System.Buffers.ArrayPool<double>.Shared.Return(rented);
        }
    }

    // Each lane updates one kernel. Preserve the order across dimensions.
    /// <summary>Combines one row of log contributions with the running kernel totals.</summary>
    /// <param name="row">Log totals to update in kernel order.</param>
    /// <param name="terms">Contributions in the same order as the destination.</param>
    /// <param name="subtract">True to subtract each contribution, false to add it.</param>
    private static void AccumulateLogRow(Span<double> row, ReadOnlySpan<double> terms, bool subtract = false)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            // Cast covers whole vectors only. The scalar loop handles the suffix.
            var target = MemoryMarshal.Cast<double, Vector<double>>(row);
            var values = MemoryMarshal.Cast<double, Vector<double>>(terms);
            for (int v = 0; v < target.Length; v++)
                target[v] = subtract ? target[v] - values[v] : target[v] + values[v];
            i = target.Length * Vector<double>.Count;
        }
        for (; i < row.Length; i++)
            row[i] = subtract ? row[i] - terms[i] : row[i] + terms[i];
    }

    // Use two divisions per kernel. A reciprocal can round differently at a
    // bin boundary.
    /// <summary>Converts a shared interval to standardized bounds for every kernel.</summary>
    /// <param name="low">Lower endpoint in the kernel coordinate system.</param>
    /// <param name="high">Upper endpoint in the same coordinate system.</param>
    /// <param name="mu">Kernel centers.</param>
    /// <param name="sigma">Corresponding standard deviations.</param>
    /// <param name="a">Destination for standardized lower endpoints.</param>
    /// <param name="b">Destination for standardized upper endpoints.</param>
    /// <param name="checkInterior">Whether to verify positive scales and strictly ordered standardized bounds.</param>
    /// <returns>True if checks were disabled or every kernel passed both tests.</returns>
    private static bool StandardizeBounds(double low, double high, ReadOnlySpan<double> mu,
        ReadOnlySpan<double> sigma, Span<double> a, Span<double> b, bool checkInterior = false)
    {
        int i = 0;
        bool valid = true;
        if (Vector.IsHardwareAccelerated && mu.Length >= (Vector<double>.Count == 2 ? 16 : 8))
        {
            var lo = new Vector<double>(low);
            var hi = new Vector<double>(high);
            var centers = MemoryMarshal.Cast<double, Vector<double>>(mu);
            var scales = MemoryMarshal.Cast<double, Vector<double>>(sigma);
            var lows = MemoryMarshal.Cast<double, Vector<double>>(a);
            var highs = MemoryMarshal.Cast<double, Vector<double>>(b);
            for (int j = 0; j < centers.Length; j++)
            {
                var width = scales[j];
                var lower = (lo - centers[j]) / width;
                var upper = (hi - centers[j]) / width;
                lows[j] = lower;
                highs[j] = upper;
                if (checkInterior)
                    valid &= Vector.GreaterThanAll(width, Vector<double>.Zero) & Vector.LessThanAll(lower, upper);
            }
            i = centers.Length * Vector<double>.Count;
        }
        for (; i < mu.Length; i++)
        {
            a[i] = (low - mu[i]) / sigma[i];
            b[i] = (high - mu[i]) / sigma[i];
            if (checkInterior)
                valid &= sigma[i] > 0.0 && a[i] < b[i];
        }
        return valid;
    }

    /// <summary>
    ///     The continuous branch of <c>log_pdf</c>: <c>_truncnorm.logpdf</c> over all continuous dims,
    ///     summed over dims and added to <paramref name="weightedLogPdf" />. The Gaussian-mass grid is
    ///     computed once over the <c>n_kernels × n_cont</c> standardized bounds, as NumPy does, so the
    ///     <see cref="Erf" /> array-size threshold is exercised identically.
    /// </summary>
    /// <param name="x">Input numerical coordinates or observation rows.</param>
    /// <param name="weightedLogPdf">
    ///     Log densities including each mixture component weight, (n_samples, n_kernels) row-major; at least
    ///     n_samples × n_kernels long (a rented buffer may be longer).
    /// </param>
    /// <param name="contCols">Original coordinate indices of continuous numerical distributions.</param>
    /// <param name="below">Below log densities for purely continuous selection, otherwise empty.</param>
    /// <param name="kernelRows">The log weights followed by scratch for the exponential terms.</param>
    /// <returns>The winning candidate when selected here, or -1 after accumulating the full matrix.</returns>
    /// <remarks>
    ///     <para>
    ///         <b>Fused, same bits (Rustuna plan 13, item S6).</b> Everything that depends only on a (kernel, dim)
    ///         pair is computed once per call instead of once per candidate: the standardized bounds, their log
    ///         Gaussian mass and <c>log(sigma)</c>, which the per-candidate loop used to take 24 times per pair (more
    ///         than half of a 1,000-trial, 40-parameter TPE run). Each value is the same expression on the same
    ///         operands, and <c>Math.Log</c> is deterministic, so it has the same bits.
    ///     </para>
    ///     <para>
    ///         The grids are laid out by dimension (<c>[c * n_kernels + k]</c>) so the kernel loop is contiguous.
    ///         <see cref="TruncNorm.LogGaussMass(ReadOnlySpan{double}, ReadOnlySpan{double}, Span{double})" /> is elementwise, and the vectorized-<c>erf</c> switch depends only
    ///         on how many elements it gets (see <see cref="Erf.ComputeArray(ReadOnlySpan{double}, Span{double})" />), so evaluating the same elements in
    ///         another order changes no element.
    ///     </para>
    ///     <para>
    ///         <see cref="AddContinuousSums" /> then sums every candidate's per-dimension terms under every kernel in
    ///         NumPy's pairwise <c>np.sum(axis=-1)</c> order, in registers (QA-84, see there).
    ///     </para>
    /// </remarks>
    private int AddContinuousLogPdf(
        double[,] x, double[] weightedLogPdf,
        ReadOnlySpan<int> contCols, ReadOnlySpan<double> below, double[] kernelRows)
    {
        int nSamples = x.GetLength(0);
        int nKernels = Weights.Length;
        int nCont = contCols.Length;
        int gridSize = checked(nKernels * nCont);

        // Every buffer below is fully written before it is read, so none is zeroed first: zeroing the grids was a tenth
        // of a 1,000-trial, 40-parameter TPE run, and allocating them put four large-object-heap arrays per call on the
        // GC. The grids are rented, and every use goes through a span of the logical length: LogGaussMass and the
        // vectorized-erf switch depend on the length they are given, never on a rented buffer's size.
        int coordinates = checked(nSamples * nCont);
        bool interior = Vector.IsHardwareAccelerated && nKernels >= Vector<double>.Count;

        // Standardized bounds a, b, log(sigma), the log Gaussian mass, and the kernels' mu and sigma per (kernel, dim):
        // one rented buffer cut into six grids, each one row per dim over the kernels. mu and sigma are copied into rows
        // of their own so the accumulation reads every operand of a (kernel block, dim) at one offset.
        double[] gridBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(checked(6 * gridSize + coordinates));
        try
        {
            var aGrid = new Span<double>(gridBuffer, 0, gridSize);
            var bGrid = new Span<double>(gridBuffer, gridSize, gridSize);
            var logSigma = new Span<double>(gridBuffer, 2 * gridSize, gridSize);
            var logGaussMass = new Span<double>(gridBuffer, 3 * gridSize, gridSize);
            var muGrid = new Span<double>(gridBuffer, 4 * gridSize, gridSize);
            var sigmaGrid = new Span<double>(gridBuffer, 5 * gridSize, gridSize);
            var xCont = gridBuffer.AsSpan(6 * gridSize, coordinates);
            for (int c = 0; c < nCont; c++)
            {
                var nd = (BatchedNumericalDistributions)Distributions[contCols[c]];
                // AdaptedLow / AdaptedHigh recompute a logarithm per access on the log kinds: the same value every time.
                double adaptedLow = nd.AdaptedLow, adaptedHigh = nd.AdaptedHigh;
                bool isLog = nd.IsLog;
                int col = contCols[c];
                for (int s = 0; s < nSamples; s++)
                {
                    double value = isLog ? Math.Log(x[s, col]) : x[s, col];
                    xCont[s * nCont + c] = value;
                    interior &= adaptedLow <= value && value <= adaptedHigh;
                }
                double[] mu = nd.Mu, sigma = nd.Sigma;
                int row = c * nKernels;
                interior &= StandardizeBounds(adaptedLow, adaptedHigh, mu.AsSpan(0, nKernels), sigma.AsSpan(0, nKernels),
                    aGrid.Slice(row, nKernels), bGrid.Slice(row, nKernels), checkInterior: interior);
                // Most clipped kernels share a width. Seed both slots with
                // log(1) = +0 and compare bits so signed zeros and NaNs stay distinct.
                long recentBits = BitConverter.DoubleToInt64Bits(1.0), previousBits = recentBits;
                double recentLog = 0.0, previousLog = 0.0;
                for (int k = 0; k < nKernels; k++)
                {
                    double sg = sigma[k];
                    long bits = BitConverter.DoubleToInt64Bits(sg);
                    if (bits != recentBits)
                    {
                        double logOfSigma = bits == previousBits ? previousLog : Math.Log(sg);
                        previousBits = recentBits;
                        previousLog = recentLog;
                        recentBits = bits;
                        recentLog = logOfSigma;
                    }
                    logSigma[row + k] = recentLog;
                }
                mu.AsSpan(0, nKernels).CopyTo(muGrid.Slice(row, nKernels));
                sigma.AsSpan(0, nKernels).CopyTo(sigmaGrid.Slice(row, nKernels));
            }
            TruncNorm.LogGaussMass(aGrid, bGrid, logGaussMass);
            var source = new ContinuousTermSource(xCont, nCont, muGrid, sigmaGrid, aGrid, bGrid,
                logGaussMass, logSigma, nKernels, interior);

            // Interior requires positive sigma and a < b. An infinite sigma could only
            // produce signed zeros or NaNs for a and b, so sigma is also finite.
            // Every positive finite double has |log(sigma)| < 1024.
            if (interior && nCont >= 6 && nKernels >= 16 && below.Length is >= 4 and <= 128
                && FiniteLogs(kernelRows.AsSpan(0, nKernels)) && FiniteLogs(logGaussMass))
            {
                int winner = SelectContinuous(in source, nCont, below, weightedLogPdf.AsSpan(0, nKernels), kernelRows);
                if (winner >= 0)
                    return winner;
            }

            // If all columns are continuous there is no earlier categorical
            // or discrete accumulation. This also covers failed screening.
            bool initialize = interior && nCont == x.GetLength(1);
            if (!interior && nCont == x.GetLength(1))
                Array.Clear(weightedLogPdf, 0, nSamples * nKernels);
            if (interior && nCont < 8 && nSamples % 4 == 0)
            {
                // Subtraction and division by a positive width are monotone. Every candidate
                // lies in the original bounds and no standardized interval collapsed, so all
                // per-lane interval checks would pass. Below eight columns NumPy sums in order.
                int k = source.AddShortInteriorSums(nSamples, weightedLogPdf, initialize);
                AddContinuousSumsScalar(in source, nSamples, nCont, weightedLogPdf, nKernels, k);
            }
            else
            {
                AddContinuousSumsCore(in source, nSamples, nCont, weightedLogPdf, nKernels, initialize);
            }
            return -1;
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(gridBuffer);
        }
    }

    // The last kernel (the prior for TPE) gives a lower bound on the log density.
    // Every full row contains its term, the maximum is at least that term, and the
    // sum of exponentials includes exp(0) = 1. Subtracting this term from the below
    // log density therefore gives an upper bound on the acquisition score.
    /// <summary>Uses the prior kernel to bound candidate scores before evaluating potential winners in full.</summary>
    /// <param name="source">Continuous density terms for candidates known to be within bounds.</param>
    /// <param name="dimensions">Number of continuous coordinates per candidate.</param>
    /// <param name="below">Log densities under the preferred mixture in candidate order.</param>
    /// <param name="row">Scratch row for the current candidate's weighted kernel terms.</param>
    /// <param name="kernelRows">Two rows of storage holding log weights followed by space for exponentials.</param>
    /// <returns>
    ///     The winning input index with ties resolved in input order, or minus one to request a full evaluation
    ///     when a bound is nonfinite.
    /// </returns>
    private static int SelectContinuous(in ContinuousTermSource source, int dimensions, ReadOnlySpan<double> below,
        Span<double> row, double[] kernelRows)
    {
        int kernels = row.Length;
        var logWeights = kernelRows.AsSpan(0, kernels);
        Span<double> upper = stackalloc double[below.Length];
        for (int s = 0; s < below.Length; s++)
        {
            double prior = 0.0 + (0.0 + PairwiseTermSumScalar(in source, s, kernels - 1, 0, dimensions));
            upper[s] = below[s] - (prior + logWeights[^1]);
            if (!double.IsFinite(upper[s]))
                return -1;
        }

        int best = -1;
        double bestScore = double.NegativeInfinity;
        while (true)
        {
            int s = 0;
            for (int i = 1; i < upper.Length; i++)
                if (upper[i] > upper[s])
                    s = i;
            if (upper[s] < bestScore || double.IsNegativeInfinity(upper[s]))
                return best;
            upper[s] = double.NegativeInfinity;

            // Evaluate contenders with the same pairwise reduction and log-sum-exp
            // as the full matrix. Evaluation order changes, so break ties by index.
            if (!TryScoreRow(in source, s, dimensions, row, logWeights, below[s], bestScore, out double max))
                continue;
            double score = below[s] - VectorMath.LogSumExp(row, max, kernelRows);
            if (best < 0 || score > bestScore || (score == bestScore && s < best))
            {
                bestScore = score;
                best = s;
            }
        }
    }

    // Each weighted kernel alone bounds the acquisition score, just like the
    // prior. Reject a row as soon as any block rules it out. Keep the subtraction
    // in score order and let ties through. Only rows written in full reach exp.
    /// <summary>
    ///     Builds a weighted kernel row until a single kernel proves the candidate cannot match the incumbent.
    /// </summary>
    /// <param name="source">Validated continuous density operands.</param>
    /// <param name="sample">Candidate index to score.</param>
    /// <param name="dimensions">Number of coordinates in the reduction.</param>
    /// <param name="row">Destination for weighted log terms, complete only when the method succeeds.</param>
    /// <param name="logWeights">Logarithm of each mixture weight in kernel order.</param>
    /// <param name="below">Candidate's log density in the preferred mixture.</param>
    /// <param name="bestScore">Highest acquisition score already evaluated in full.</param>
    /// <param name="max">Maximum weighted log term on success. Ignore this output on rejection.</param>
    /// <returns>
    ///     True if every kernel was evaluated and the row is ready for log-sum-exp. Tied bounds remain eligible.
    /// </returns>
    private static bool TryScoreRow(in ContinuousTermSource source, int sample, int dimensions,
        Span<double> row, ReadOnlySpan<double> logWeights, double below, double bestScore, out double max)
    {
        var numerator = new Vector<double>(below);
        var incumbent = new Vector<double>(bestScore);
        var maxima = new Vector<double>(double.NegativeInfinity);
        max = double.NegativeInfinity;
        int width = Vector<double>.Count;
        for (int start = 0; start < row.Length; start += width)
        {
            // The last block may overlap its predecessor. Each lane overwrites
            // its own kernel from immutable inputs, including the log weight.
            int k = Math.Min(start, row.Length - width);
            var sum = dimensions < 8 ? source.ShortInteriorSum(sample, k)
                : PairwiseTermSum(in source, sample, k, 0, dimensions);
            var weighted = (Vector<double>.Zero + (Vector<double>.Zero + sum)) + new Vector<double>(logWeights[k..]);
            if (Vector.LessThanAny(numerator - weighted, incumbent))
                return false;
            weighted.CopyTo(row[k..]);
            maxima = Vector.Max(maxima, weighted);
        }

        // Screening excludes NaNs. Resolve a signed-zero tie in the same order
        // as a full density evaluation.
        for (int i = 0; i < width; i++)
            max = Math.Max(max, maxima[i]);
        if (max == 0.0)
            max = MathUtil.MaxFromNegativeInfinity(row);
        return true;
    }

    // Require ordinary finite normalization constants before reordering candidates.
    // With positive finite widths and noncollapsed intervals the centers are finite.
    // Squaring can still overflow, producing a valid -infinity term, never a NaN.
    /// <summary>Checks that normalization logs lie in the range allowed for candidate screening.</summary>
    /// <param name="values">Log values to test.</param>
    /// <returns>
    ///     True if every absolute value is strictly below 1024, which also excludes infinities and NaNs.
    /// </returns>
    private static bool FiniteLogs(ReadOnlySpan<double> values)
    {
        int i = 0;
        var limit = new Vector<double>(1024.0);
        for (; i <= values.Length - Vector<double>.Count; i += Vector<double>.Count)
            if (!Vector.LessThanAll(Vector.Abs(new Vector<double>(values[i..])), limit))
                return false;
        for (; i < values.Length; i++)
            if (!(Math.Abs(values[i]) < 1024.0))
                return false;
        return true;
    }

    /// <summary>
    ///     Adds each candidate's continuous log density under each kernel to <paramref name="weightedLogPdf" />, as Optuna's
    ///     <c>weighted_log_pdf += _truncnorm.logpdf(x_cont[:, None, :], a, b, loc=mu, scale=sigma).sum(axis=-1)</c>: each
    ///     (candidate, kernel) row of per-dimension terms (the terms <see cref="ContinuousLogPdfTerms" /> lays out as NumPy's
    ///     array) is summed in NumPy's own order, in registers, without materializing the term array.
    /// </summary>
    /// <param name="xCont">
    ///     The candidates' continuous coordinates, log-transformed already for the log kinds, one row of
    ///     <paramref name="nCont" /> per candidate (<c>[s * n_cont + c]</c>); at least n_samples × n_cont long.
    /// </param>
    /// <param name="nSamples">The number of candidates.</param>
    /// <param name="nCont">The number of continuous dimensions.</param>
    /// <param name="muGrid">
    ///     The kernels' centers, one row of n_kernels per dimension (<c>[c * n_kernels + k]</c>); at least
    ///     n_cont × n_kernels long, like every grid.
    /// </param>
    /// <param name="sigmaGrid">The kernels' standard deviations, laid out as <paramref name="muGrid" />.</param>
    /// <param name="aGrid">The kernels' standardized lower bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="bGrid">The kernels' standardized upper bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="logGaussMass">The log Gaussian mass between the bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="logSigma">The kernels' <c>log(sigma)</c>, laid out as <paramref name="muGrid" />.</param>
    /// <param name="weightedLogPdf">
    ///     (n_samples, n_kernels) row-major and at least that long; each candidate's sum per kernel is added in place.
    /// </param>
    /// <param name="nKernels">The number of kernels.</param>
    /// <param name="interior">
    ///     True when all coordinates are within their bounds and every kernel has a positive width and a
    ///     noncollapsed standardized interval.
    /// </param>
    /// <exception cref="ArgumentException">
    ///     A grid, <paramref name="xCont" /> or <paramref name="weightedLogPdf" /> is shorter than the sizes imply; nothing
    ///     is read or written then.
    /// </exception>
    /// <exception cref="OverflowException">n_samples × n_kernels exceeds <see cref="int.MaxValue" />.</exception>
    /// <remarks>
    ///     <para>
    ///         <b>NumPy's order, in registers (QA-84; the owner's choice of 2026-12-07, "In-register, bit-identical").</b>
    ///         NumPy reduces a C-contiguous last axis with one call of its pairwise kernel per output element, the output
    ///         first set to the add identity <c>0.0</c>: below eight terms a left-to-right sum from <c>+0.0</c>; from eight,
    ///         eight accumulators seeded with the first eight terms and stepped by eight, combined
    ///         <c>((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))</c>, then the remainder left to right; over 128 terms the
    ///         row is split at half its length rounded down to a multiple of eight and the halves' sums are added
    ///         (<see cref="PairwiseTermSum" />, the same recursion as <see cref="MathUtil.PairwiseSum(double[], int, int)" />).
    ///         Each term is computed where the recursion reads it. A vector lane is one kernel, so every lane performs
    ///         exactly the scalar additions of its own row, in the same order; the row's total enters as
    ///         <c>0.0 + sum</c> and is then added to <paramref name="weightedLogPdf" />, as NumPy's reduction into its
    ///         identity-initialized output and the following <c>+=</c> do. Live NumPy 2.4.2 matches this model in every
    ///         (candidate, kernel) entry of every shape measured on 2026-12-07 (rows of 7 to 300 terms, one to a thousand
    ///         kernels), and the tests pin it to NumSharp's <c>np.sum(axis=-1)</c> as the oracle.
    ///     </para>
    ///     <para>
    ///         From 2026-11-12 to 2026-12-07 the terms were stored as NumPy's <c>(n_samples, n_kernels, n_cont)</c> array
    ///         and summed by NumSharp's <c>np.sum(axis=-1, out=)</c>: the same bits, at 27–66 % of a TPE run (1.9 MB of
    ///         terms per call at 24 candidates, 1,000 kernels and 10 dimensions, NumSharp's N-d iterator, and the copy its
    ///         <c>out=</c> made). Below eight continuous dimensions the order is the left-to-right sum the port used before
    ///         QA-84.
    ///     </para>
    /// </remarks>
    internal static void AddContinuousSums(
        ReadOnlySpan<double> xCont, int nSamples, int nCont,
        ReadOnlySpan<double> muGrid, ReadOnlySpan<double> sigmaGrid,
        ReadOnlySpan<double> aGrid, ReadOnlySpan<double> bGrid, ReadOnlySpan<double> logGaussMass, ReadOnlySpan<double> logSigma,
        Span<double> weightedLogPdf, int nKernels, bool interior = false)
    {
        // The unchecked reads in ContinuousTermSource rely on these sizes: nothing may be computed or added for impossible
        // sizes, so they are checked before anything is touched.
        long gridSize = (long)nCont * nKernels;
        if (nSamples < 0 || nCont < 0 || nKernels < 0
            || xCont.Length < (long)nSamples * nCont || weightedLogPdf.Length < (long)nSamples * nKernels
            || muGrid.Length < gridSize || sigmaGrid.Length < gridSize || aGrid.Length < gridSize
            || bGrid.Length < gridSize || logGaussMass.Length < gridSize || logSigma.Length < gridSize)
            throw new ArgumentException("A continuous log-density buffer is shorter than its sizes imply.");

        int nRows = checked(nSamples * nKernels);
        if (nRows == 0)
            return;   // no (candidate, kernel) entry to add to

        var source = new ContinuousTermSource(xCont, nCont, muGrid, sigmaGrid, aGrid, bGrid, logGaussMass, logSigma, nKernels, interior);
        AddContinuousSumsCore(in source, nSamples, nCont, weightedLogPdf, nKernels, initialize: false);
    }

    // A pure interior mixture has at least one full vector of kernels and starts
    // from +0. Overwrite its rented rows directly, including an overlapping final
    // vector. Mixed rows have earlier contributions and must add each term once.
    /// <summary>Reduces continuous log density terms across dimensions in the scalar pairwise order.</summary>
    /// <param name="source">Operand views for the continuous coordinates and kernels.</param>
    /// <param name="nSamples">Number of candidate rows.</param>
    /// <param name="nCont">Number of continuous coordinates per candidate.</param>
    /// <param name="weightedLogPdf">Row-major candidate-by-kernel totals to write or update.</param>
    /// <param name="nKernels">Number of active kernels in each row.</param>
    /// <param name="initialize">
    ///     True to start each total at zero. False preserves earlier categorical or discrete contributions.
    /// </param>
    private static void AddContinuousSumsCore(in ContinuousTermSource source, int nSamples, int nCont,
        Span<double> weightedLogPdf, int nKernels, bool initialize)
    {
        if (System.Numerics.Vector.IsHardwareAccelerated && nKernels >= System.Numerics.Vector<double>.Count)
        {
            // Keep the block in cache across candidates.
            int width = System.Numerics.Vector<double>.Count;
            ref double w0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(weightedLogPdf);
            int limit = initialize ? nKernels : nKernels - nKernels % width;
            for (int start = 0; start < limit; start += width)
            {
                int k = Math.Min(start, nKernels - width);
                for (int s = 0; s < nSamples; s++)
                {
                    System.Numerics.Vector<double> rowSums = PairwiseTermSum(in source, s, k, 0, nCont);
                    StoreSums(ref w0, s * nKernels + k, rowSums, initialize);
                }
            }
            AddContinuousSumsScalar(in source, nSamples, nCont, weightedLogPdf, nKernels, limit);
        }
        else
        {
            // Scalar path: no vector hardware, or fewer kernels than one vector holds.
            AddContinuousSumsScalar(in source, nSamples, nCont, weightedLogPdf, nKernels, 0);
        }
    }

    /// <summary>Stores a block of continuous sums with the same zero additions as the scalar reduction.</summary>
    /// <param name="target">Reference to the first element of the destination buffer.</param>
    /// <param name="at">Element offset of the first kernel in the block.</param>
    /// <param name="sum">One reduced log contribution per lane.</param>
    /// <param name="initialize">True to start from positive zero, false to add to existing totals.</param>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void StoreSums(ref double target, int at, Vector<double> sum, bool initialize)
    {
        var previous = initialize ? Vector<double>.Zero : Vector.LoadUnsafe(ref target, (nuint)at);
        Vector.StoreUnsafe(previous + (Vector<double>.Zero + sum), ref target, (nuint)at);
    }

    /// <summary>
    ///     The scalar path of <see cref="AddContinuousSums" /> for the kernels from <paramref name="firstKernel" /> on: every
    ///     kernel when there is no vector path, and the kernels after the vector path's last whole block otherwise.
    /// </summary>
    /// <param name="source">The terms' operands, already checked against the sizes.</param>
    /// <param name="nSamples">The number of candidates.</param>
    /// <param name="nCont">The number of continuous dimensions.</param>
    /// <param name="weightedLogPdf">(n_samples, n_kernels) row-major; each row's sum is added in place.</param>
    /// <param name="nKernels">The number of kernels.</param>
    /// <param name="firstKernel">The first kernel this path handles; the kernels before it are left alone.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="weightedLogPdf" /> is shorter than the sizes imply (the caller checks this first).</exception>
    /// <remarks>The reference arithmetic the vector path reproduces lane by lane.</remarks>
    private static void AddContinuousSumsScalar(
        in ContinuousTermSource source, int nSamples, int nCont, Span<double> weightedLogPdf, int nKernels, int firstKernel)
    {
        for (int k = firstKernel; k < nKernels; k++)
        {
            for (int s = 0; s < nSamples; s++)
                weightedLogPdf[s * nKernels + k] += 0.0 + PairwiseTermSumScalar(in source, s, k, 0, nCont);
        }
    }

    /// <summary>
    ///     NumPy's pairwise sum (<c>DOUBLE_pairwise_sum</c>) of the terms of dimensions <c>[c0, c0 + n)</c> of candidate
    ///     <paramref name="s" /> under the vector-wide kernel block starting at <paramref name="k" />, one lane per kernel.
    /// </summary>
    /// <param name="source">The terms' operands.</param>
    /// <param name="s">The candidate.</param>
    /// <param name="k">The block's first kernel; the block holds <see cref="System.Numerics.Vector{T}.Count" /> kernels.</param>
    /// <param name="c0">The first dimension summed.</param>
    /// <param name="n">How many dimensions are summed.</param>
    /// <returns>Each lane's sum, in NumPy's order (see <see cref="AddContinuousSums" />).</returns>
    /// <remarks>
    ///     Every step is a lane-wise IEEE addition, so each lane's bits equal <see cref="PairwiseTermSumScalar" /> on its
    ///     kernel. The accumulators of the eight-way block are independent, so their update order inside a step does not
    ///     matter; the order between steps, the final combination and the remainder are NumPy's.
    /// </remarks>
    private static System.Numerics.Vector<double> PairwiseTermSum(in ContinuousTermSource source, int s, int k, int c0, int n)
    {
        if (n < 8)
        {
            var res = System.Numerics.Vector<double>.Zero;
            for (int i = 0; i < n; i++)
                res += source.TermVector(s, k, c0 + i);
            return res;
        }

        if (n <= 128)
        {
            var r0 = source.TermVector(s, k, c0);
            var r1 = source.TermVector(s, k, c0 + 1);
            var r2 = source.TermVector(s, k, c0 + 2);
            var r3 = source.TermVector(s, k, c0 + 3);
            var r4 = source.TermVector(s, k, c0 + 4);
            var r5 = source.TermVector(s, k, c0 + 5);
            var r6 = source.TermVector(s, k, c0 + 6);
            var r7 = source.TermVector(s, k, c0 + 7);
            int i;
            for (i = 8; i < n - n % 8; i += 8)
            {
                r0 += source.TermVector(s, k, c0 + i);
                r1 += source.TermVector(s, k, c0 + i + 1);
                r2 += source.TermVector(s, k, c0 + i + 2);
                r3 += source.TermVector(s, k, c0 + i + 3);
                r4 += source.TermVector(s, k, c0 + i + 4);
                r5 += source.TermVector(s, k, c0 + i + 5);
                r6 += source.TermVector(s, k, c0 + i + 6);
                r7 += source.TermVector(s, k, c0 + i + 7);
            }

            var res = (r0 + r1 + (r2 + r3)) + (r4 + r5 + (r6 + r7));
            for (; i < n; i++)
                res += source.TermVector(s, k, c0 + i);
            return res;
        }

        // Divide by two but avoid non-multiples of the unroll factor, as NumPy does.
        int n2 = n / 2;
        n2 -= n2 % 8;
        return PairwiseTermSum(in source, s, k, c0, n2) + PairwiseTermSum(in source, s, k, c0 + n2, n - n2);
    }

    /// <summary>
    ///     The scalar form of <see cref="PairwiseTermSum" />: NumPy's pairwise sum of the terms of dimensions
    ///     <c>[c0, c0 + n)</c> of candidate <paramref name="s" /> under kernel <paramref name="k" />.
    /// </summary>
    /// <param name="source">The terms' operands.</param>
    /// <param name="s">The candidate.</param>
    /// <param name="k">The kernel.</param>
    /// <param name="c0">The first dimension summed.</param>
    /// <param name="n">How many dimensions are summed.</param>
    /// <returns>The sum in NumPy's order, as <see cref="MathUtil.PairwiseSum(double[], int, int)" /> sums an array.</returns>
    private static double PairwiseTermSumScalar(in ContinuousTermSource source, int s, int k, int c0, int n)
    {
        if (n < 8)
        {
            double res = 0.0;
            for (int i = 0; i < n; i++)
                res += source.TermScalar(s, k, c0 + i);
            return res;
        }

        if (n <= 128)
        {
            double r0 = source.TermScalar(s, k, c0), r1 = source.TermScalar(s, k, c0 + 1);
            double r2 = source.TermScalar(s, k, c0 + 2), r3 = source.TermScalar(s, k, c0 + 3);
            double r4 = source.TermScalar(s, k, c0 + 4), r5 = source.TermScalar(s, k, c0 + 5);
            double r6 = source.TermScalar(s, k, c0 + 6), r7 = source.TermScalar(s, k, c0 + 7);
            int i;
            for (i = 8; i < n - n % 8; i += 8)
            {
                r0 += source.TermScalar(s, k, c0 + i);
                r1 += source.TermScalar(s, k, c0 + i + 1);
                r2 += source.TermScalar(s, k, c0 + i + 2);
                r3 += source.TermScalar(s, k, c0 + i + 3);
                r4 += source.TermScalar(s, k, c0 + i + 4);
                r5 += source.TermScalar(s, k, c0 + i + 5);
                r6 += source.TermScalar(s, k, c0 + i + 6);
                r7 += source.TermScalar(s, k, c0 + i + 7);
            }

            double res = (r0 + r1 + (r2 + r3)) + (r4 + r5 + (r6 + r7));
            for (; i < n; i++)
                res += source.TermScalar(s, k, c0 + i);
            return res;
        }

        // Divide by two but avoid non-multiples of the unroll factor, as NumPy does.
        int n2 = n / 2;
        n2 -= n2 % 8;
        return PairwiseTermSumScalar(in source, s, k, c0, n2) + PairwiseTermSumScalar(in source, s, k, c0 + n2, n - n2);
    }

    /// <summary>
    ///     Writes every candidate's continuous log-density term under every kernel and dimension,
    ///     <c>(norm_logpdf((x - mu) / sigma) - log_gauss_mass) - log(sigma)</c>, with NaN where the kernel's standardized
    ///     interval is empty (<c>a == b</c>) and <c>-inf</c> where <c>x</c> falls outside it: the array
    ///     <c>np.select([a == b, (x &lt; a) | (x &gt; b)], [nan, -inf], default=out)</c> of <c>_truncnorm.logpdf</c>, laid
    ///     out C-contiguous as <c>(n_samples, n_kernels, n_cont)</c> (<c>[(s * n_kernels + k) * n_cont + c]</c>).
    /// </summary>
    /// <param name="xCont">The candidates' continuous coordinates, laid out as for <see cref="AddContinuousSums" />.</param>
    /// <param name="nSamples">The number of candidates.</param>
    /// <param name="nCont">The number of continuous dimensions.</param>
    /// <param name="muGrid">The kernels' centers, one row of n_kernels per dimension.</param>
    /// <param name="sigmaGrid">The kernels' standard deviations, laid out as <paramref name="muGrid" />.</param>
    /// <param name="aGrid">The kernels' standardized lower bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="bGrid">The kernels' standardized upper bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="logGaussMass">The log Gaussian mass between the bounds, laid out as <paramref name="muGrid" />.</param>
    /// <param name="logSigma">The kernels' <c>log(sigma)</c>, laid out as <paramref name="muGrid" />.</param>
    /// <param name="terms">Receives the terms; at least n_samples × n_kernels × n_cont long.</param>
    /// <param name="nKernels">The number of kernels.</param>
    /// <exception cref="ArgumentException">A buffer is shorter than the sizes imply; nothing is written then.</exception>
    /// <remarks>
    ///     <para>
    ///         Not on the sampling path since 2026-12-07: <see cref="AddContinuousSums" /> computes the same terms in
    ///         registers (<see cref="ContinuousTermSource" />) and never stores them. This method writes NumPy's term array
    ///         from the same two term functions, so the tests that pin it to the term formula pin the fused path's terms too,
    ///         and the sum tests compare the fused sums with NumSharp's <c>np.sum(axis=-1)</c> over this array.
    ///     </para>
    ///     <para>
    ///         Every term gets exactly the scalar path's operations in the same order: the same division by sigma (never a
    ///         multiplication by its reciprocal), the same subtraction order, the NaN and <c>-inf</c> overrides applied last.
    ///         The vector path's only freedom is the sign of zero in <c>-(z * z)</c>, which the subtraction of the normal's
    ///         log constant right after removes; .NET never contracts a multiply and an add into a fused multiply-add on its
    ///         own. A lane holds one kernel, so lanes never mix; the kernels after the last whole vector take the scalar path.
    ///         The halving in <c>-(z * z) / 2</c> is a multiplication by 0.5 on the vector path, the correctly rounded value of
    ///         the same real number, so the bits are equal.
    ///     </para>
    /// </remarks>
    internal static void ContinuousLogPdfTerms(
        ReadOnlySpan<double> xCont, int nSamples, int nCont,
        ReadOnlySpan<double> muGrid, ReadOnlySpan<double> sigmaGrid,
        ReadOnlySpan<double> aGrid, ReadOnlySpan<double> bGrid, ReadOnlySpan<double> logGaussMass, ReadOnlySpan<double> logSigma,
        Span<double> terms, int nKernels)
    {
        // The unchecked accesses below rely on these sizes; checking them here keeps every access inside its buffer.
        long gridSize = (long)nCont * nKernels;
        if (nSamples < 0 || nCont < 0 || nKernels < 0
            || xCont.Length < (long)nSamples * nCont || terms.Length < (long)nSamples * nKernels * nCont
            || muGrid.Length < gridSize || sigmaGrid.Length < gridSize || aGrid.Length < gridSize
            || bGrid.Length < gridSize || logGaussMass.Length < gridSize || logSigma.Length < gridSize)
            throw new ArgumentException("A continuous log-density buffer is shorter than its sizes imply.");

        var source = new ContinuousTermSource(xCont, nCont, muGrid, sigmaGrid, aGrid, bGrid, logGaussMass, logSigma, nKernels);
        int firstScalarKernel = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && nKernels >= System.Numerics.Vector<double>.Count)
        {
            // Vector path: whole vector-wide kernel blocks here, then the kernels after the last whole block on the scalar
            // path. A kernel's terms are contiguous over the dimensions, so a vector's lanes are stored at a stride of n_cont.
            int width = System.Numerics.Vector<double>.Count;
            ref double t0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(terms);
            int k = 0;
            for (; k <= nKernels - width; k += width)
            {
                for (int s = 0; s < nSamples; s++)
                {
                    // Candidate s's first term under this block's first kernel; lane j's kernel starts j * n_cont later.
                    nuint tBase = ((nuint)s * (nuint)nKernels + (nuint)k) * (nuint)nCont;
                    for (int c = 0; c < nCont; c++)
                    {
                        var val = source.TermVector(s, k, c);
                        for (int lane = 0; lane < width; lane++)
                            System.Runtime.CompilerServices.Unsafe.Add(ref t0, tBase + (nuint)lane * (nuint)nCont + (nuint)c) = val[lane];
                    }
                }
            }
            firstScalarKernel = k;
        }

        // Scalar path: every kernel without vector hardware or with fewer kernels than one vector holds, otherwise the
        // kernels after the vector path's last whole block.
        for (int k = firstScalarKernel; k < nKernels; k++)
        {
            for (int s = 0; s < nSamples; s++)
            {
                int tBase = (s * nKernels + k) * nCont;
                for (int c = 0; c < nCont; c++)
                    terms[tBase + c] = source.TermScalar(s, k, c);
            }
        }
    }

    /// <summary>
    ///     The operands of the continuous log-density terms (the candidates and the six per-(kernel, dimension) grids) and the
    ///     term formula, in a scalar form and a one-lane-per-kernel vector form with the same bits.
    /// </summary>
    /// <remarks>
    ///     A <see langword="ref" /> struct over the callers' spans, so it allocates nothing and cannot outlive them. Its reads
    ///     skip bounds checks: every constructor caller checks first that each grid holds n_cont × n_kernels elements and
    ///     the candidates n_samples × n_cont, and the term functions are only called with <c>s &lt; n_samples</c>,
    ///     <c>c &lt; n_cont</c> and, for the vector form, <c>k + Vector&lt;double&gt;.Count &lt;= n_kernels</c>.
    /// </remarks>
    private readonly ref struct ContinuousTermSource
    {
        /// <summary>The candidates' coordinates, <c>[s * n_cont + c]</c>.</summary>
        private readonly ReadOnlySpan<double> _xCont;
        /// <summary>The kernels' centers, <c>[c * n_kernels + k]</c>.</summary>
        private readonly ReadOnlySpan<double> _mu;
        /// <summary>The kernels' standard deviations.</summary>
        private readonly ReadOnlySpan<double> _sigma;
        /// <summary>The standardized lower bounds.</summary>
        private readonly ReadOnlySpan<double> _a;
        /// <summary>The standardized upper bounds.</summary>
        private readonly ReadOnlySpan<double> _b;
        /// <summary>The log Gaussian masses.</summary>
        private readonly ReadOnlySpan<double> _logGaussMass;
        /// <summary>The kernels' <c>log(sigma)</c>.</summary>
        private readonly ReadOnlySpan<double> _logSigma;
        /// <summary>The number of continuous dimensions (the candidates' row length).</summary>
        private readonly int _nCont;
        /// <summary>The number of kernels (the grids' row length).</summary>
        private readonly int _nKernels;
        private readonly bool _interior;

        /// <summary>Wraps the operands; the caller has checked their lengths.</summary>
        /// <param name="xCont">The candidates' coordinates.</param>
        /// <param name="nCont">The number of continuous dimensions.</param>
        /// <param name="mu">The kernels' centers.</param>
        /// <param name="sigma">The kernels' standard deviations.</param>
        /// <param name="a">The standardized lower bounds.</param>
        /// <param name="b">The standardized upper bounds.</param>
        /// <param name="logGaussMass">The log Gaussian masses.</param>
        /// <param name="logSigma">The kernels' <c>log(sigma)</c>.</param>
        /// <param name="nKernels">The number of kernels.</param>
        /// <param name="interior">
        ///     True when the caller has verified the bounds and widths so individual interval checks can be
        ///     omitted.
        /// </param>
        internal ContinuousTermSource(
            ReadOnlySpan<double> xCont, int nCont, ReadOnlySpan<double> mu, ReadOnlySpan<double> sigma,
            ReadOnlySpan<double> a, ReadOnlySpan<double> b, ReadOnlySpan<double> logGaussMass, ReadOnlySpan<double> logSigma,
            int nKernels, bool interior = false)
        {
            _xCont = xCont;
            _interior = interior;
            _nCont = nCont;
            _mu = mu;
            _sigma = sigma;
            _a = a;
            _b = b;
            _logGaussMass = logGaussMass;
            _logSigma = logSigma;
            _nKernels = nKernels;
        }

        // Four independent candidates share the same kernel coefficients. The caller checks
        // nSamples is a multiple of four. Return the first kernel outside a complete vector.
        /// <summary>
        ///     Accumulates short continuous sums for groups of four interior candidates sharing kernel
        ///     coefficients.
        /// </summary>
        /// <param name="nSamples">Number of candidates, required to be a multiple of four.</param>
        /// <param name="destination">Row-major candidate-by-kernel totals.</param>
        /// <param name="initialize">True to start from zero and permit overlapping stores of the final block.</param>
        /// <returns>
        ///     Index of the first kernel needing scalar processing, or the kernel count when the row is complete.
        /// </returns>
        internal int AddShortInteriorSums(int nSamples, Span<double> destination, bool initialize)
        {
            int width = Vector<double>.Count;
            int limit = initialize ? _nKernels : _nKernels - _nKernels % width;
            ref double target = ref MemoryMarshal.GetReference(destination);
            for (int start = 0; start < limit; start += width)
            {
                int k = Math.Min(start, _nKernels - width);
                for (int s = 0; s < nSamples; s += 4)
                {
                    var r0 = Vector<double>.Zero;
                    var r1 = r0;
                    var r2 = r0;
                    var r3 = r0;
                    for (int c = 0; c < _nCont; c++)
                    {
                        nuint g = (nuint)(c * _nKernels + k);
                        var mu = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_mu), g);
                        var sigma = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_sigma), g);
                        var mass = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_logGaussMass), g);
                        var logSigma = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_logSigma), g);
                        int i = s * _nCont + c;
                        r0 += Term(_xCont[i], mu, sigma, mass, logSigma);
                        r1 += Term(_xCont[i + _nCont], mu, sigma, mass, logSigma);
                        r2 += Term(_xCont[i + 2 * _nCont], mu, sigma, mass, logSigma);
                        r3 += Term(_xCont[i + 3 * _nCont], mu, sigma, mass, logSigma);
                    }
                    StoreSums(ref target, s * _nKernels + k, r0, initialize);
                    StoreSums(ref target, (s + 1) * _nKernels + k, r1, initialize);
                    StoreSums(ref target, (s + 2) * _nKernels + k, r2, initialize);
                    StoreSums(ref target, (s + 3) * _nKernels + k, r3, initialize);
                }
            }
            return limit;
        }

        // Selection scores one candidate at a time. The short reduction is a
        // left-to-right sum from +0, with no interval checks for interior rows.
        /// <summary>Sums an interior candidate's short sequence of continuous log terms from left to right.</summary>
        /// <param name="sample">Candidate index.</param>
        /// <param name="kernel">Index of the first kernel in a complete vector block.</param>
        /// <returns>One sum per consecutive kernel in the block.</returns>
        internal Vector<double> ShortInteriorSum(int sample, int kernel)
        {
            var sum = Vector<double>.Zero;
            int x = sample * _nCont;
            nuint g = (nuint)kernel;
            for (int c = 0; c < _nCont; c++, g += (nuint)_nKernels)
            {
                sum += Term(_xCont[x + c],
                    Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_mu), g),
                    Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_sigma), g),
                    Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_logGaussMass), g),
                    Vector.LoadUnsafe(ref MemoryMarshal.GetReference(_logSigma), g));
            }
            return sum;
        }

        /// <summary>Evaluates one interior coordinate's normalized log density for a block of kernels.</summary>
        /// <param name="x">Candidate coordinate shared by all lanes.</param>
        /// <param name="mu">Kernel centers.</param>
        /// <param name="sigma">Kernel standard deviations.</param>
        /// <param name="mass">Log probability mass of each kernel's truncation interval.</param>
        /// <param name="logSigma">Natural logarithm of each standard deviation.</param>
        /// <returns>One truncated normal log density per kernel in lane order.</returns>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static Vector<double> Term(double x, Vector<double> mu, Vector<double> sigma,
            Vector<double> mass, Vector<double> logSigma)
        {
            var z = (new Vector<double>(x) - mu) / sigma;
            return -(z * z) * 0.5 - new Vector<double>(TruncNorm.NormPdfLogC) - mass - logSigma;
        }

        /// <summary>The term of candidate <paramref name="s" />, dimension <paramref name="c" />, under kernel <paramref name="k" />.</summary>
        /// <param name="s">The candidate.</param>
        /// <param name="k">The kernel.</param>
        /// <param name="c">The dimension.</param>
        /// <returns><c>(norm_logpdf(z) - log_gauss_mass) - log(sigma)</c>, NaN for an empty interval, <c>-inf</c> outside it.</returns>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        internal double TermScalar(int s, int k, int c)
        {
            int g = c * _nKernels + k;
            double xstd = (_xCont[s * _nCont + c] - _mu[g]) / _sigma[g];
            double val = TruncNorm.NormLogPdf(xstd) - _logGaussMass[g] - _logSigma[g];
            if (_interior)
                return val;
            if (_a[g] == _b[g])
                val = double.NaN;
            else if (xstd < _a[g] || xstd > _b[g])
                val = double.NegativeInfinity;
            return val;
        }

        /// <summary>
        ///     The terms of candidate <paramref name="s" />, dimension <paramref name="c" />, under the vector-wide kernel block
        ///     starting at <paramref name="k" />, one lane per kernel, each with <see cref="TermScalar" />'s bits.
        /// </summary>
        /// <param name="s">The candidate.</param>
        /// <param name="k">The block's first kernel.</param>
        /// <param name="c">The dimension.</param>
        /// <returns>The block's terms.</returns>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        internal System.Numerics.Vector<double> TermVector(int s, int k, int c)
        {
            // One offset per (kernel block, dimension) for all six grids: the grids share one layout.
            nuint g = (nuint)c * (nuint)_nKernels + (nuint)k;
            var xv = new System.Numerics.Vector<double>(
                System.Runtime.CompilerServices.Unsafe.Add(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_xCont), (nuint)s * (nuint)_nCont + (nuint)c));
            var xstd = (xv - System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_mu), g))
                       / System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_sigma), g);
            var normLogPdf = -(xstd * xstd) * new System.Numerics.Vector<double>(0.5)
                             - new System.Numerics.Vector<double>(TruncNorm.NormPdfLogC);
            var val = (normLogPdf - System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_logGaussMass), g))
                      - System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_logSigma), g);
            if (_interior)
                return val;
            var aV = System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_a), g);
            var bV = System.Numerics.Vector.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(_b), g);
            val = System.Numerics.Vector.ConditionalSelect(
                System.Numerics.Vector.LessThan(xstd, aV) | System.Numerics.Vector.GreaterThan(xstd, bV),
                new System.Numerics.Vector<double>(double.NegativeInfinity), val);
            return System.Numerics.Vector.ConditionalSelect(
                System.Numerics.Vector.Equals(aV, bV), new System.Numerics.Vector<double>(double.NaN), val);
        }
    }

    /// <summary>NumPy <c>searchsorted(cdf, v, side='right')</c> for an ascending array (bisect right).</summary>
    /// <param name="a">The ascending values, exactly the searched elements (a rented buffer is passed as a span of its logical length).</param>
    /// <param name="v">Scalar operand used in the comparison or numerical transformation.</param>
    /// <returns>The insertion position after all entries equal to the target.</returns>
    private static int BisectRight(ReadOnlySpan<double> a, double v)
    {
        int lo = 0, hi = a.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (v < a[mid])
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }

    /// <summary>
    ///     The discrete branch of Python <c>_MixtureOfProductDistribution.log_pdf</c> for one stepped coordinate (a
    ///     discrete truncated normal or log-normal): adds the log Gaussian mass of each candidate's cell
    ///     <c>[x - step / 2, x + step / 2]</c> under each kernel to <paramref name="weightedLogPdf" />, then subtracts
    ///     each kernel's log mass over the adapted domain.
    /// </summary>
    /// <param name="x">The candidates, one row per sample and one column per coordinate.</param>
    /// <param name="column">This coordinate's column in <paramref name="x" />.</param>
    /// <param name="dtn">This coordinate's batched distributions; their step is positive.</param>
    /// <param name="weightedLogPdf">
    ///     Log densities, (n_samples, n_kernels) row-major and at least that long (a rented buffer may be longer); this
    ///     coordinate's terms are added in place.
    /// </param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="weightedLogPdf" /> is shorter than n_samples × n_kernels.</exception>
    /// <remarks>
    ///     <para>
    ///         Python, for each stepped coordinate <c>i</c>:
    ///         <code>
    ///         xi_uniq, xi_inv = np.unique(x[:, i], return_inverse=True)
    ///         mu_uniq, sigma_uniq, mu_sigma_inv = _unique_inverse_2d(d.mu, d.sigma)
    ///         left = np.log(xi_uniq - step / 2) if is_log else (xi_uniq - step / 2)
    ///         right = np.log(xi_uniq + step / 2) if is_log else (xi_uniq + step / 2)
    ///         weighted_log_pdf += _log_gauss_mass_unique(
    ///             (left[:, np.newaxis] - mu_uniq) / sigma_uniq,
    ///             (right[:, np.newaxis] - mu_uniq) / sigma_uniq,
    ///         )[np.ix_(xi_inv, mu_sigma_inv)]
    ///         weighted_log_pdf -= _truncnorm._log_gauss_mass(
    ///             (d.adapted_low - mu_uniq) / sigma_uniq, (d.adapted_high - mu_uniq) / sigma_uniq
    ///         )[mu_sigma_inv]
    ///         </code>
    ///         The dedup inside <c>_log_gauss_mass_unique</c> is not merely an optimization: it fixes the array size
    ///         passed to <c>erf</c>, which switches between the exact and the vectorized approximation at 2000 elements
    ///         (see <see cref="Erf" />).
    ///     </para>
    ///     <para>
    ///         <b>Hashed dedups, same bits (plan 15).</b> The three dedups (the candidates' values, the kernels, and the
    ///         candidate-by-kernel grid of standardized cell bounds) used to sort with LINQ, the grid being up to
    ///         n_samples × n_kernels pairs: with ten integer parameters and a thousand kernels one call took 5 ms and
    ///         allocated 1.9 MB. <see cref="UniqueInverse" /> finds the same groups by hashing, in order of first
    ///         occurrence instead of sorted, and every buffer is rented. Nothing computed depends on that order: the
    ///         unique set and its size are the same,
    ///         <see cref="TruncNorm.LogGaussMass(ReadOnlySpan{double}, ReadOnlySpan{double}, Span{double})" /> is
    ///         elementwise and picks its <c>erf</c> path from the number of central elements alone, and each sum still
    ///         receives the same terms in the same order (the cell's log mass, then minus the domain's). The members of a
    ///         group differ at most in the sign of a zero, which no log mass depends on (<c>ndtr(±0)</c> is 0.5 either
    ///         way and both zeros take the same side of every comparison), so which member represents it does not
    ///         matter either.
    ///     </para>
    /// </remarks>
    internal static void AddDiscreteLogPdf(double[,] x, int column, BatchedNumericalDistributions dtn, double[] weightedLogPdf)
        => AddDiscreteLogPdf(x, column, dtn, weightedLogPdf, dtn.Mu.Length);

    /// <summary>
    ///     Adds the log probability of each discrete bin, reusing calculations for repeated values and kernels.
    /// </summary>
    /// <param name="x">Candidate matrix in internal coordinates.</param>
    /// <param name="column">Index of the discrete numerical column.</param>
    /// <param name="dtn">Kernel parameters, step size, bounds and scale for this column.</param>
    /// <param name="weightedLogPdf">Row-major candidate-by-kernel log totals to update.</param>
    /// <param name="nKernels">Number of active kernels, excluding any unused buffer capacity.</param>
    private static void AddDiscreteLogPdf(double[,] x, int column, BatchedNumericalDistributions dtn,
        double[] weightedLogPdf, int nKernels)
    {
        int nSamples = x.GetLength(0);
        var mu = dtn.Mu.AsSpan(0, nKernels);
        var sigma = dtn.Sigma.AsSpan(0, nKernels);
        bool isLog = dtn.IsLog;
        double step = dtn.Step;
        // AdaptedLow / AdaptedHigh recompute a logarithm per access on the log kinds: the same value every time.
        double adaptedLow = dtn.AdaptedLow, adaptedHigh = dtn.AdaptedHigh;

        // Candidate- and kernel-sized buffers, cut from one rented array each: the column, its unique values (and the
        // 1-D dedup's second component, the same values again), the unique kernels, the domain's standardized bounds
        // and log mass per unique kernel; and the two inverse maps.
        double[] perCall = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(3 * nSamples + 5 * nKernels, 1));
        int[] perCallIndexes = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(nSamples + nKernels, 1));
        try
        {
            var xcol = new Span<double>(perCall, 0, nSamples);
            var xiUniq = new Span<double>(perCall, nSamples, nSamples);
            var xiUniqAgain = new Span<double>(perCall, 2 * nSamples, nSamples);
            var muUniq = new Span<double>(perCall, 3 * nSamples, nKernels);
            var sigmaUniq = new Span<double>(perCall, 3 * nSamples + nKernels, nKernels);
            var normLow = new Span<double>(perCall, 3 * nSamples + 2 * nKernels, nKernels);
            var normHigh = new Span<double>(perCall, 3 * nSamples + 3 * nKernels, nKernels);
            var norm = new Span<double>(perCall, 3 * nSamples + 4 * nKernels, nKernels);
            var xiInv = new Span<int>(perCallIndexes, 0, nSamples);
            var msInv = new Span<int>(perCallIndexes, nSamples, nKernels);

            for (int s = 0; s < nSamples; s++)
                xcol[s] = x[s, column];
            // np.unique of one array: a value paired with itself matches another pair exactly when the values compare
            // equal, so the pair dedup groups the values as the 1-D one did.
            int nXi = UniqueInverse(xcol, xcol, xiUniq, xiUniqAgain, xiInv);
            int nMs = UniqueInverse(mu, sigma, muUniq, sigmaUniq, msInv);

            // The standardized cell bounds of every (unique candidate, unique kernel) pair, row-major by candidate, their
            // dedup, and the log mass of each unique pair; sized by the dedups above, so rented only now.
            int gridSize = nXi * nMs;
            double[] grid = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(5 * gridSize, 1));
            int[] gridIndexes = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(gridSize, 1));
            try
            {
                var a = new Span<double>(grid, 0, gridSize);
                var b = new Span<double>(grid, gridSize, gridSize);
                var aUniq = new Span<double>(grid, 2 * gridSize, gridSize);
                var bUniq = new Span<double>(grid, 3 * gridSize, gridSize);
                var logMassUniq = new Span<double>(grid, 4 * gridSize, gridSize);
                var gridInv = new Span<int>(gridIndexes, 0, gridSize);
                for (int p = 0; p < nXi; p++)
                {
                    double left = isLog ? Math.Log(xiUniq[p] - step / 2.0) : xiUniq[p] - step / 2.0;
                    double right = isLog ? Math.Log(xiUniq[p] + step / 2.0) : xiUniq[p] + step / 2.0;
                    StandardizeBounds(left, right, muUniq[..nMs], sigmaUniq,
                        a.Slice(p * nMs, nMs), b.Slice(p * nMs, nMs));
                }
                int nUnique = UniqueInverse(a, b, aUniq, bUniq, gridInv);
                // Exactly the unique pairs, as _log_gauss_mass_unique passes them: their count picks the erf path.
                TruncNorm.LogGaussMass(aUniq[..nUnique], bUniq[..nUnique], logMassUniq);

                for (int s = 0; s < nSamples; s++)
                {
                    int row = xiInv[s] * nMs;
                    for (int k = 0; k < nKernels; k++)
                        weightedLogPdf[s * nKernels + k] += logMassUniq[gridInv[row + msInv[k]]];
                }
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(grid);
                System.Buffers.ArrayPool<int>.Shared.Return(gridIndexes);
            }

            StandardizeBounds(adaptedLow, adaptedHigh, muUniq[..nMs], sigmaUniq, normLow, normHigh);
            // Python skips the dedup here ("very unlikely to observe duplications"), so the count is the unique kernels'.
            TruncNorm.LogGaussMass(normLow[..nMs], normHigh[..nMs], norm);
            // Expand the normalizers once into the now idle lower-bound buffer.
            for (int k = 0; k < nKernels; k++)
                normLow[k] = norm[msInv[k]];
            for (int s = 0; s < nSamples; s++)
                AccumulateLogRow(weightedLogPdf.AsSpan(s * nKernels, nKernels), normLow, subtract: true);
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(perCall);
            System.Buffers.ArrayPool<int>.Shared.Return(perCallIndexes);
        }
    }

    /// <summary>
    ///     The unique (a, b) pairs of two equally long arrays, in order of first occurrence, and for each position the
    ///     index of its pair among them: Python's <c>_unique_inverse_2d(a, b)</c>, and <c>np.unique(x,
    ///     return_inverse=True)</c> when both arrays are <c>x</c>, except that those return the pairs sorted.
    /// </summary>
    /// <param name="a">The pairs' first components.</param>
    /// <param name="b">The pairs' second components; as long as <paramref name="a" />, and may be the same span.</param>
    /// <param name="uniqueA">
    ///     Receives the unique pairs' first components; at least as long as <paramref name="a" /> and overlapping neither
    ///     input.
    /// </param>
    /// <param name="uniqueB">Receives their second components; the same requirements as <paramref name="uniqueA" />.</param>
    /// <param name="inverse">
    ///     Receives, for each position of <paramref name="a" />, the index of its pair in <paramref name="uniqueA" /> and
    ///     <paramref name="uniqueB" />; at least as long as <paramref name="a" />.
    /// </param>
    /// <returns>The number of unique pairs, written to the front of <paramref name="uniqueA" /> and <paramref name="uniqueB" />.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="b" /> or an output is shorter than <paramref name="a" />.</exception>
    /// <remarks>
    ///     <para>
    ///         Two pairs are the same when both components compare equal with <c>==</c>, the test NumPy's version applies
    ///         to neighbors after sorting (<c>(a_order[1:] != a_order[:-1]) | (b_order[1:] != b_order[:-1])</c>): -0.0
    ///         equals 0.0, and a NaN equals nothing, so a pair holding a NaN is always a new one. The pair kept for a group
    ///         is its first occurrence, as with the stable LINQ sort this replaced. Only the order of the unique pairs
    ///         differs from Python's, and no caller computes anything that depends on it.
    ///     </para>
    ///     <para>
    ///         An open-addressing table with linear probing, at most half full, holds each unique pair's index plus one
    ///         (zero marks an empty slot). Pairs holding a NaN are never stored, because no later pair can match them, so
    ///         they cannot pile up in one probe chain either.
    ///     </para>
    /// </remarks>
    internal static int UniqueInverse(
        ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> uniqueA, Span<double> uniqueB, Span<int> inverse)
    {
        int n = a.Length;
        int capacity = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(2 * n, 16));
        int mask = capacity - 1;
        int[] table = System.Buffers.ArrayPool<int>.Shared.Rent(capacity);
        try
        {
            // A rented array holds a previous caller's entries: every slot must read as empty first.
            Array.Clear(table, 0, capacity);
            int count = 0;
            for (int i = 0; i < n; i++)
            {
                double ai = a[i], bi = b[i];
                if (double.IsNaN(ai) || double.IsNaN(bi))
                {
                    uniqueA[count] = ai;
                    uniqueB[count] = bi;
                    inverse[i] = count++;
                    continue;
                }
                int slot = PairHash(ai, bi) & mask;
                while (true)
                {
                    int entry = table[slot];
                    if (entry == 0)
                    {
                        uniqueA[count] = ai;
                        uniqueB[count] = bi;
                        inverse[i] = count++;
                        table[slot] = count;
                        break;
                    }
                    if (uniqueA[entry - 1] == ai && uniqueB[entry - 1] == bi)
                    {
                        inverse[i] = entry - 1;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            return count;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(table);
        }
    }

    /// <summary>A hash of a pair of doubles, equal for any two pairs whose components compare equal.</summary>
    /// <param name="a">The first component; not NaN.</param>
    /// <param name="b">The second component; not NaN.</param>
    /// <returns>A well-mixed 32-bit value, possibly negative; callers mask it to a power-of-two table size.</returns>
    private static int PairHash(double a, double b)
    {
        // -0.0 == 0.0, so the two zeros must hash alike: both hash as +0.0. Any other values that compare equal have
        // the same bits.
        ulong ka = a == 0.0 ? 0UL : (ulong)BitConverter.DoubleToInt64Bits(a);
        ulong kb = b == 0.0 ? 0UL : (ulong)BitConverter.DoubleToInt64Bits(b);
        // SplitMix64's finalizer over both keys: doubles of integers differ only in their high bits, which the
        // multiplications and shifts spread over the low bits the mask keeps.
        ulong h = (ka * 0x9E3779B97F4A7C15UL) ^ kb;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9UL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBUL;
        return (int)(h ^ (h >> 31));
    }
}
