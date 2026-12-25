// SMS-EMOA environmental survival — "remove the individual with the least hypervolume contribution
// within its worst nondominated-sort front".
//
// Reference: Beume, Naujoks & Emmerich, "SMS-EMOA: Multiobjective selection based on dominated
// hypervolume", European Journal of Operational Research 181(3), 2007; survival details follow
// pymoo's `LeastHypervolumeContributionSurvival` (pymoo/algorithms/moo/sms.py, Apache-2.0). SMS-EMOA
// is NOT part of Optuna → this is a native port validated by convergence/HV, not bit-matched to an
// upstream (the `LmCmaSampler` / `JanusSampler` model).

using System;
using System.Collections.Generic;
using System.Linq;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.SmsEmoa;

/// <summary>
///     The least-hypervolume-contribution survival operator shared by <see cref="SmsEmoaSampler" /> and
///     its unit tests. Given a merged population in the <b>minimization</b> objective convention, it
///     nondominated-sorts, keeps whole fronts while they fit, and trims the single overflowing front by
///     repeatedly dropping the individual whose <i>exclusive</i> hypervolume contribution is least
///     (<c>HV(front) − HV(front∖{i})</c>) — pymoo's <c>hv.hvc.argmin()</c>. Objectives are normalized to
///     the supplied <c>ideal</c>/<c>nadir</c> box with the reference point shifted to <c>1 + eps</c>
///     (pymoo default <c>eps = 10</c>), so the survival ranking is on the population's own scale.
/// </summary>
internal static class SmsEmoaSurvival
{
    /// <summary>pymoo's default reference-point offset (<c>ref = 1 + eps</c> in normalized space).</summary>
    internal const double DefaultEps = 10.0;

    /// <summary>
    ///     Select <paramref name="nSurvive" /> survivor indices out of <paramref name="mergedLoss" />
    ///     (minimization convention: lower is better on every objective). <paramref name="ideal" /> and
    ///     <paramref name="nadir" /> are the per-objective normalization bounds (in SMS-EMOA, estimated
    ///     from the pre-merge parent population, as pymoo's <c>_advance</c> does). Returns the surviving
    ///     row indices, best fronts first, in ascending-index order within a front.
    /// </summary>
    /// <param name="mergedLoss">Minimization-oriented objective rows of the merged parent and offspring population.</param>
    /// <param name="nSurvive">Maximum number of individuals to retain.</param>
    /// <param name="ideal">Ideal objective vector used as the normalization origin.</param>
    /// <param name="nadir">Upper objective normalization reference.</param>
    /// <param name="eps">Positive padding used to place the hypervolume reference beyond the observed front.</param>
    /// <returns>Indices of the surviving rows in the merged objective matrix.</returns>
    internal static int[] Select(
        double[][] mergedLoss, int nSurvive, double[] ideal, double[] nadir, double eps = DefaultEps)
    {
        int n = mergedLoss.Length;
        if (nSurvive <= 0) return Array.Empty<int>();
        if (nSurvive >= n) return Enumerable.Range(0, n).ToArray();

        int m = mergedLoss[0].Length;
        int[] ranks = MultiObjective.FastNonDominationRank(mergedLoss);

        // Ranks are dense integers. Turn their counts into offsets and scatter in
        // input order. Only the front straddling the cutoff needs a mutable list.
        Span<int> offsets = n <= 256 ? stackalloc int[n] : new int[n];
        offsets.Clear();
        foreach (int rank in ranks)
            offsets[rank]++;
        int full = 0, cutoff = 0;
        while (full < nSurvive && full + offsets[cutoff] <= nSurvive)
        {
            int count = offsets[cutoff];
            offsets[cutoff++] = full;
            full += count;
        }

        var survivors = new int[nSurvive];
        var split = full == nSurvive ? null : new List<int>(offsets[cutoff]);
        for (int i = 0; i < n; i++)
        {
            int rank = ranks[i];
            if (rank < cutoff)
                survivors[offsets[rank]++] = i;
            else if (rank == cutoff)
                split?.Add(i);
        }
        if (split is not null)
        {
            TrimByHypervolume(split, mergedLoss, ideal, nadir, m, eps, nSurvive - full);
            split.CopyTo(survivors, full);
        }
        return survivors;
    }
    /// <summary>
    ///     Keep <paramref name="keep" /> of <paramref name="front" /> by repeatedly removing the
    ///     least-exclusive-HV-contribution individual (pymoo: <c>while ...: k = hv.hvc.argmin();
    ///     hv.delete(k)</c>). One objective has no hypervolume, so there the worst-value points are
    ///     dropped directly.
    /// </summary>
    /// <param name="front">Objective vectors of one nondominated front.</param>
    /// <param name="loss">Minimization-oriented objective coordinate values.</param>
    /// <param name="ideal">Ideal objective vector used as the normalization origin.</param>
    /// <param name="nadir">Upper objective normalization reference.</param>
    /// <param name="m">Number of objective or residual components.</param>
    /// <param name="eps">Positive padding used to place the hypervolume reference beyond the observed front.</param>
    /// <param name="keep">Number of split-front individuals to retain.</param>
    private static void TrimByHypervolume(
        List<int> front, double[][] loss, double[] ideal, double[] nadir, int m, double eps, int keep)
    {
        if (m == 1)
        {
            // No hypervolume in 1-D: the least "contribution" is the largest (worst) objective value.
            front.Sort((a, b) => loss[a][0].CompareTo(loss[b][0]));
            front.RemoveRange(keep, front.Count - keep);
            return;
        }

        var refPoint = new double[m];
        for (int j = 0; j < m; j++) refPoint[j] = 1.0 + eps;

        while (front.Count > keep)
        {
            var norm = new double[front.Count][];
            for (int i = 0; i < front.Count; i++)
                norm[i] = Normalize(loss[front[i]], ideal, nadir, refPoint);
            // Recompute the finite floor after each removal (QA-90).
            FloorNegativeInfinity(norm, refPoint);
            front.RemoveAt(LeastContributor(norm, refPoint));
        }
    }

    /// <summary>Compute each leave-one-out volume in the original tie-breaking order.</summary>
    /// <param name="rows">Objective vectors in the original front order.</param>
    /// <param name="reference">Reference point used for both the full and reduced fronts.</param>
    /// <returns>Index of the first row with the smallest loss of hypervolume on removal.</returns>
    private static int LeastContributor(double[][] rows, double[] reference)
    {
        // A strict staircase stays sorted and nondominated after any deletion.
        // Normalization can clip points or collapse coordinates, so check *after*
        // normalization and use general HV if there are ties or dominated rows.
        double[][]? sorted = null;
        if (reference.Length == 2 && double.IsFinite(reference[0]))
        {
            sorted = (double[][])rows.Clone();
            Array.Sort(sorted, static (a, b) => a[0].CompareTo(b[0]));
            for (int i = 1; i < sorted.Length; i++)
            {
                if (!(sorted[i - 1][0] < sorted[i][0] && sorted[i - 1][1] > sorted[i][1]))
                {
                    sorted = null;
                    break;
                }
            }
        }

        int[]? inverse = null;
        if (reference.Length == 3 && double.IsFinite(reference[0]))
        {
            var (unique, positions) = MultiObjective.UniqueRows(rows);
            if (unique.Length == rows.Length &&
                !MultiObjective.IsParetoFront(unique, assumeUniqueLexsorted: true).Contains(false))
            {
                sorted = unique;
                inverse = positions;
            }
        }

        int n = rows.Length - 1;
        var subset = sorted is null ? new double[n][] : null;
        double hvAll = sorted is null ? Hypervolume.ComputeHypervolume(rows, reference)
            : reference.Length == 2 ? Hypervolume.Compute2d(sorted, reference)
            : Hypervolume.Compute3d(sorted, reference);
        var volumes = sorted is null ? null : Hypervolume.LeaveOneOut(sorted, reference);
        int worst = 0;
        double minContribution = double.PositiveInfinity;
        for (int i = 0; i < rows.Length; i++)
        {
            double hvWithout;
            if (sorted is not null)
                hvWithout = volumes![inverse is null ? Array.IndexOf(sorted, rows[i]) : inverse[i]];
            else
            {
                Array.Copy(rows, subset!, i);
                Array.Copy(rows, i + 1, subset!, i, n - i);
                hvWithout = Hypervolume.ComputeHypervolume(subset!, reference);
            }
            double contribution = hvAll - hvWithout;
            if (contribution < minContribution)
            {
                minContribution = contribution;
                worst = i;
            }
        }
        return worst;
    }
    /// <summary>
    ///     pymoo <c>normalize(F, ideal, nadir)</c> = <c>(F − ideal) / (nadir − ideal)</c>, then clamped
    ///     to the reference point so a point outside the reference region satisfies the hypervolume
    ///     module's "all points dominate the reference" contract and simply contributes nothing there.
    /// </summary>
    /// <param name="loss">Minimization-oriented objective coordinate values.</param>
    /// <param name="ideal">Ideal objective vector used as the normalization origin.</param>
    /// <param name="nadir">Upper objective normalization reference.</param>
    /// <param name="refPoint">Hypervolume reference coordinates used for normalization.</param>
    /// <returns>The objective loss normalized between the ideal and reference points. A <c>+inf</c> loss lands on the
    ///     reference point (it contributes nothing on that objective); a <c>−inf</c> loss stays <c>−inf</c> for
    ///     <see cref="FloorNegativeInfinity" /> to place; a NaN coordinate goes to the reference point.</returns>
    /// <remarks>
    ///     The bounds come from finite values only (<c>SmsEmoaSampler.IdealNadir</c>), so a finite loss normalizes exactly
    ///     as it always did. NaN can still arise when <c>loss − ideal</c> and the range both overflow to infinity
    ///     (objectives spanning more than <see cref="double.MaxValue" />); a NaN coordinate breaks the hypervolume's
    ///     "dominates or equals the reference point" contract, so it is treated as the worst place, the reference point.
    /// </remarks>
    private static double[] Normalize(double[] loss, double[] ideal, double[] nadir, double[] refPoint)
    {
        var r = new double[loss.Length];
        for (int j = 0; j < loss.Length; j++)
        {
            double denom = nadir[j] - ideal[j];
            double v = denom > 0 ? (loss[j] - ideal[j]) / denom : 0.0;
            // Math.Min returns NaN when either argument is NaN, so NaN needs its own branch (see the remarks).
            r[j] = double.IsNaN(v) ? refPoint[j] : Math.Min(v, refPoint[j]);
        }
        return r;
    }

    /// <summary>
    ///     Replaces each <c>−inf</c> normalized coordinate with a finite one a full reference span below the best finite
    ///     coordinate of its column, in place.
    /// </summary>
    /// <param name="norm">The normalized rows of the front being trimmed; modified in place.</param>
    /// <param name="refPoint">The normalized reference point; its coordinate is the span used below the column's best.</param>
    /// <remarks>
    ///     A <c>−inf</c> loss (a maximized objective that reported <c>+inf</c>, or a minimized one that reported
    ///     <c>−inf</c>) is better than every finite value on that objective, so it should be kept before any of them; but
    ///     a hypervolume with an infinite coordinate is infinite, and the contributions <c>inf − inf</c> are NaN. Placing
    ///     it strictly below every finite coordinate of the column (the column's best, or the ideal point's 0 when that is
    ///     lower, minus the reference span) keeps that order and gives it a large, finite contribution. Several
    ///     <c>−inf</c> values in one column share the same place. A row set without <c>−inf</c> (every ordinary run) is
    ///     left untouched.
    /// </remarks>
    private static void FloorNegativeInfinity(double[][] norm, double[] refPoint)
    {
        for (int j = 0; j < refPoint.Length; j++)
        {
            bool hasNegativeInfinity = false;
            // Start from the ideal point's normalized coordinate: every finite parent lies at or above 0, and only an
            // offspring better than the parents' ideal goes below it.
            double best = 0.0;
            for (int i = 0; i < norm.Length; i++)
            {
                double v = norm[i][j];
                if (double.IsNegativeInfinity(v)) hasNegativeInfinity = true;
                else if (v < best) best = v;
            }
            if (!hasNegativeInfinity) continue;

            double floor = best - refPoint[j];
            for (int i = 0; i < norm.Length; i++)
                if (double.IsNegativeInfinity(norm[i][j])) norm[i][j] = floor;
        }
    }
}
