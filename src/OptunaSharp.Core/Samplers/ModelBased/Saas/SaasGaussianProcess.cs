// SAASBO's surrogate — the RBF (squared-exponential) ARD Gaussian process of Eriksson & Jankowiak,
// "High-Dimensional Bayesian Optimization with Sparse Axis-Aligned Subspaces" (UAI 2021, arXiv:2103.00349),
// §3.1 Eqn (1) and §4.1 Eqn (8). This is a NEW, beyond-core class (a fork of the model-based toolkit's GP
// machinery, NOT a copy of it) so SAASBO can carry exactly the paper's surrogate — an RBF kernel with a
// PER-DIMENSION inverse-squared length scale ρ_i and an EXPLICIT kernel variance σ²_k that the SAAS prior
// governs — without touching the Matérn-5/2 GPRegressor that TuRBO/REMBO/GPSampler depend on (the project
// rule: clone rather than modify a preexisting component when a sampler needs it different).
//
//   * §3.1 Eqn (1) (RBF kernel):  k_ψ(x, y) = σ²_k · exp{ −½ Σ_i ρ_i (x_i − y_i)² }
//                                 — ρ_i are inverse SQUARED length scales (ρ_i = 1/ℓ_i²), one per dimension,
//                                   and σ²_k is the amplitude/kernel variance (a modeled hyperparameter with
//                                   a LogNormal prior, NOT profiled out as in REMBO's SquaredExponentialGp).
//   * §4.1: the objective is noise-free, so the observation noise σ² is fixed to a tiny constant (1e-6).
//
// The class holds the GP math at a FIXED hyperparameter setting (marginal log likelihood + its analytic
// gradient w.r.t. (ρ, σ²_k) for MAP/NUTS inference, leave-one-out predictive log likelihood for MAP model
// selection) plus a factory (Condition) that factors the covariance once so the posterior can be queried
// cheaply across the many acquisition candidates. Linear algebra rides the repo's OpenBLAS-backed LinAlg
// (Cholesky / triangular solve), so results are tolerance-reproducible on a platform — SAASBO is a
// behavioral, paper-faithful port, not a byte-exact match against a foreign GP/NUTS library.

using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.ModelBased.Saas;

/// <summary>
///     A point in SAASBO's kernel-hyperparameter space: the per-dimension inverse-squared length scales
///     <c>ρ</c> (Eriksson &amp; Jankowiak 2021, Eqn (1)) and the scalar kernel variance <c>σ²_k</c>. The
///     observation noise is not carried here because SAASBO fixes it to a tiny constant (noise-free
///     objective, §4.1). A single one of these represents either a NUTS posterior draw <c>ψ_ℓ</c> or a MAP
///     point estimate <c>ψ_s</c>; the acquisition averages EI over a bag of them (Eqn (10)).
/// </summary>
/// <param name="Rho">The per-dimension inverse-squared length scales <c>ρ_i &gt; 0</c> (length = input dimension);
///     large <c>ρ_i</c> means dimension <c>i</c> is "on" (the SAAS prior keeps most near zero).</param>
/// <param name="KernelVariance">The kernel amplitude <c>σ²_k &gt; 0</c> multiplying the RBF covariance.</param>
internal readonly record struct SaasHyperparameters(double[] Rho, double KernelVariance);

/// <summary>
///     SAASBO's RBF ARD Gaussian process over a standardized, maximization-oriented objective on a
///     normalized <c>[0, 1]^D</c> input box (Eriksson &amp; Jankowiak 2021, §3.1 &amp; §4.1). It stores the
///     training data and the precomputed pairwise squared differences, and evaluates the GP quantities
///     inference needs at an arbitrary hyperparameter setting: the marginal log likelihood and its analytic
///     gradient (<see cref="MarginalLogLikelihoodAndGrad(SaasHyperparameters)" />), the leave-one-out predictive log likelihood
///     for MAP model selection (<see cref="LeaveOneOutLogLikelihood" />), and a factored
///     <see cref="SaasPosterior" /> (<see cref="Condition" />) for the acquisition.
///
///     <para><b>Not the Matérn GPRegressor.</b> The sibling <see cref="Gp.GPRegressor" /> in the model-based
///     toolkit is a Matérn-5/2 ARD GP (TuRBO's paper choice); this class exists because SAASBO's paper
///     specifies the RBF kernel with an explicit prior-governed kernel variance, which that GP does not
///     express. The kernel-generic marginal-likelihood gradient (<c>∂/∂ρ</c>, <c>∂/∂σ²_k</c>) is the same
///     algebra as <see cref="Gp.GPRegressor.LossAndGrad" />, specialized to the RBF value/derivative
///     <c>M(S) = e^{−S/2}</c>, <c>M'(S) = −½e^{−S/2}</c>.</para>
///
///     <para><b>Noise-free numerics.</b> The fixed noise is a tiny <c>1e-6</c> (§4.1), so the covariance can
///     be ill-conditioned once the search concentrates; a jitter ladder is added until the Cholesky
///     succeeds. When even the largest jitter fails, the marginal likelihood is reported as
///     <see cref="double.NegativeInfinity" /> (with a zero gradient) so a NUTS/MAP optimizer treats that
///     region as infeasible rather than throwing.</para>
/// </summary>
internal sealed class SaasGaussianProcess
{
    // Jitter added to the covariance diagonal (on top of the fixed noise) until the Cholesky factors —
    // escalated only when near-duplicate training points make C numerically singular at the noise floor.
    private static readonly double[] JitterLevels = { 0.0, 1e-8, 1e-6, 1e-4, 1e-2 };

    private readonly double[,] _x;             // (n, dim) normalized training inputs
    private readonly double[] _y;              // (n,) standardized, maximization-oriented targets
    private readonly double[,,] _squaredXDiff; // (dim, n, n): one contiguous matrix per coordinate
    private readonly double _noiseVar;         // fixed observation noise σ² (1e-6 for the noise-free paper)
    private readonly int _n;
    private readonly int _dim;

    /// <summary>The number of training observations the GP is conditioned on.</summary>
    internal int Count => _n;

    /// <summary>The input dimension <c>D</c> — the length of a hyperparameter's <c>ρ</c> vector.</summary>
    internal int Dim => _dim;

    /// <summary>The fixed observation-noise variance <c>σ²</c> added to the covariance diagonal.</summary>
    internal double NoiseVar => _noiseVar;

    /// <summary>The standardized training targets (maximization-oriented), retained by reference.</summary>
    internal double[] Targets => _y;

    /// <summary>The normalized training inputs (<c>n × dim</c>), retained by reference.</summary>
    internal double[,] Inputs => _x;

    /// <summary>
    ///     Builds a GP over fixed training observations. The targets must already be <b>standardized</b>
    ///     (zero mean, unit variance) and <b>maximization-oriented</b> — the caller sign-flips a minimizing
    ///     study — matching the coordinate the acquisition's incumbent is expressed in.
    /// </summary>
    /// <param name="x">Normalized training inputs in <c>[0, 1]^dim</c>, one point per row (<c>n × dim</c>, <c>n ≥ 1</c>).</param>
    /// <param name="y">Standardized, maximization-oriented targets, length <c>n</c>.</param>
    /// <param name="noiseVar">The fixed observation-noise variance (SAASBO uses <c>1e-6</c>; must be positive).</param>
    /// <exception cref="System.ArgumentException">The shapes are inconsistent, or <paramref name="noiseVar" /> is not positive.</exception>
    /// <param name="views">Optional views owned by the enclosing fit, bound to the same training targets.</param>
    internal SaasGaussianProcess(double[,] x, double[] y, double noiseVar, LinAlg.CovarianceViews? views = null)
    {
        _n = x.GetLength(0);
        _dim = x.GetLength(1);
        if (_n < 1)
            throw new ArgumentException("At least one training point is required.", nameof(x));
        if (y.Length != _n)
            throw new ArgumentException("y length must equal the number of training rows.", nameof(y));
        if (!(noiseVar > 0.0))
            throw new ArgumentException("noiseVar must be positive.", nameof(noiseVar));

        _x = x;
        _y = y;
        _noiseVar = noiseVar;
        if (views is not null)
            _workspace = new GradientWorkspace(_n, views);

        // A contiguous plane per dimension serves both the covariance rows and
        // the gradient's row-major pairwise sum. No extra transpose is needed.
        _squaredXDiff = new double[_dim, _n, _n];
        for (int d = 0; d < _dim; d++)
            for (int i = 0; i < _n; i++)
                for (int j = 0; j < _n; j++)
                {
                    double diff = _x[i, d] - _x[j, d];
                    _squaredXDiff[d, i, j] = diff * diff;
                }
    }

    // NUTS and MAP evaluate many gradients for this training set. A workspace
    // belongs to one evaluation at a time. No result or conditioned posterior
    // refers to any of these buffers.
    private GradientWorkspace? _workspace;

    private sealed class GradientWorkspace(int n, LinAlg.CovarianceViews? views = null)
    {
        /// <summary>
        ///     Unscaled radial basis kernel, reused for the weighted derivative terms once its original values
        ///     have been consumed.
        /// </summary>
        internal readonly double[,] Kernel = new double[n, n];
        /// <summary>Optional covariance and target views borrowed for the duration of a proposal.</summary>
        [NumSharp.NDBorrowed] // SaasboOptimizer.Propose owns the views.
        internal readonly LinAlg.CovarianceViews? Views = views;
        /// <summary>
        ///     Workspace for the noisy covariance matrix, overwritten by its inverse after factorization.
        /// </summary>
        internal readonly double[,] Covariance = views?.Matrix ?? new double[n, n];
        /// <summary>Storage for the lower Cholesky factor used in the likelihood and inverse calculations.</summary>
        internal readonly double[,] Factor = new double[n, n];
        /// <summary>Row-major contributions to a single gradient component before pairwise summation.</summary>
        internal readonly double[] Terms = new double[checked(n * n)];
        /// <summary>
        ///     Scratch vector for the triangular solve against the training targets and the subsequent sum of
        ///     squares.
        /// </summary>
        internal readonly double[] Solved = new double[n];
    }

    /// <summary>Build C, optionally keeping the unscaled RBF values for the gradient.</summary>
    /// <param name="rho">Inverse squared length scale for each input dimension.</param>
    /// <param name="variance">Kernel variance multiplying the unscaled radial basis function.</param>
    /// <param name="kernel">Optional matrix to receive the unscaled kernel entries.</param>
    /// <param name="destination">Optional matrix to fill with the covariance including observation noise.</param>
    /// <returns>The supplied destination or a newly allocated training covariance matrix.</returns>
    private double[,] Covariance(ReadOnlySpan<double> rho, double variance,
        double[,]? kernel = null, double[,]? destination = null)
    {
        var c = destination ?? new double[_n, _n];
        for (int i = 0; i < _n; i++)
        {
            int j = i;
            if (Vector.IsHardwareAccelerated)
            {
                // Different pairs in each lane. Each sum visits d in order,
                // including the diagonal, and keeps the scalar exponential.
                for (; j <= _n - Vector<double>.Count; j += Vector<double>.Count)
                {
                    var sums = Vector<double>.Zero;
                    for (int d = 0; d < _dim; d++)
                        sums += Vector.LoadUnsafe(ref _squaredXDiff[d, i, j]) * rho[d];
                    if (Vector<double>.Count == 4)
                    {
                        var terms = -0.5 * sums;
                        var values = VectorMath.ExpFour(terms[0], terms[1], terms[2], terms[3]);
                        for (int lane = 0; lane < 4; lane++)
                            Store(i, j + lane, values[lane]);
                    }
                    else
                    {
                        for (int lane = 0; lane < Vector<double>.Count; lane++)
                            Store(i, j + lane, Math.Exp(-0.5 * sums[lane]));
                    }
                }
            }
            for (; j < _n; j++)
            {
                double sum = 0;
                for (int d = 0; d < _dim; d++)
                    sum += _squaredXDiff[d, i, j] * rho[d];
                Store(i, j, Math.Exp(-0.5 * sum));
            }
        }

        void Store(int i, int j, double value)
        {
            if (kernel is not null)
                kernel[i, j] = kernel[j, i] = value;
            c[i, j] = c[j, i] = variance * value + (i == j ? _noiseVar : 0.0);
        }
        return c;
    }

    /// <summary>
    ///     The marginal log likelihood <c>log p(y | X, ψ)</c> (Eqn (3)) and its analytic gradient w.r.t. the
    ///     hyperparameters <c>(ρ, σ²_k)</c> at the setting <paramref name="hp" />. With
    ///     <c>S = D·ρ</c>, <c>K = σ²_k·M(S)</c>, <c>C = K + σ²I</c>, <c>C = L·Lᵀ</c>, <c>α = C⁻¹y</c>,
    ///     <c>G = ½(ααᵀ − C⁻¹)</c>:
    ///     <list type="bullet">
    ///       <item><c>MLL = −½ logdet C − ½ yᵀC⁻¹y − ½ n log 2π</c>,</item>
    ///       <item><c>∂MLL/∂ρ_d = σ²_k · Σ_{ij} (G ⊙ M'(S))[i,j] · D[i,j,d]</c>,</item>
    ///       <item><c>∂MLL/∂σ²_k = Σ_{ij} G[i,j] · M(S)[i,j]</c>.</item>
    ///     </list>
    ///     These are the exploited quantities for both MAP (Adam) and NUTS (leapfrog); the reparameterized
    ///     SAAS log-joint (<see cref="SaasModel" />) chains them through <c>ρ = τ·ρ̃</c> and adds the prior.
    ///
    ///     <para><b>Infeasible regions.</b> If the covariance will not Cholesky-factor even at the largest
    ///     jitter, the likelihood is <see cref="double.NegativeInfinity" /> and the gradient is all zeros —
    ///     so an optimizer/sampler rejects the point rather than propagating a <c>LinAlgError</c>.</para>
    /// </summary>
    /// <param name="hp">The hyperparameter setting <c>(ρ, σ²_k)</c> at which to evaluate.</param>
    /// <returns>The marginal log likelihood, its per-dimension <c>ρ</c> gradient, and its <c>σ²_k</c> gradient.</returns>
    /// <exception cref="System.ArgumentException"><paramref name="hp" />'s <c>ρ</c> length does not equal <see cref="Dim" />.</exception>
    internal (double Mll, double[] DRho, double DKernelVariance) MarginalLogLikelihoodAndGrad(SaasHyperparameters hp)
    {
        double[] rho = hp.Rho;
        if (rho.Length != _dim)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"rho length must equal the input dimension {_dim}."), nameof(hp));

        var gradient = new double[_dim];
        var (mll, dKernelVar) = MarginalLogLikelihoodAndGrad(rho, hp.KernelVariance, gradient);
        return (mll, gradient, dKernelVar);
    }

    /// <summary>Write the likelihood gradient directly to the caller's per-evaluation buffer.</summary>
    /// <param name="rho">Inverse squared length scale for each input dimension.</param>
    /// <param name="variance">Kernel variance before adding observation noise.</param>
    /// <param name="gradient">
    ///     Destination for the likelihood derivatives with respect to the inverse squared length scales.
    /// </param>
    /// <returns>
    ///     Marginal log likelihood and its kernel variance derivative. A failed factorization gives negative
    ///     infinity and zero derivatives.
    /// </returns>
    /// <exception cref="System.ArgumentException">
    ///     The scale or gradient length differs from the input dimension.
    /// </exception>
    internal (double Mll, double DKernelVariance) MarginalLogLikelihoodAndGrad(
        ReadOnlySpan<double> rho, double variance, Span<double> gradient)
    {
        if (rho.Length != _dim || gradient.Length != _dim)
            throw new ArgumentException("The scale and gradient buffers must match the input dimension.");
        var work = System.Threading.Interlocked.Exchange(ref _workspace, null) ?? new GradientWorkspace(_n);
        try
        {
            return EvaluateGradient(rho, variance, gradient, work);
        }
        finally
        {
            System.Threading.Interlocked.CompareExchange(ref _workspace, work, null);
        }
    }

    /// <summary>
    ///     Factors the training covariance and accumulates the analytic likelihood derivatives in row-major
    ///     order.
    /// </summary>
    /// <param name="rho">Inverse squared length scales in feature order.</param>
    /// <param name="sigma">Kernel variance multiplying the radial basis function.</param>
    /// <param name="dRho">Destination for one derivative per inverse squared length scale.</param>
    /// <param name="work">Exclusive buffers for this evaluation, overwritten during the solves and reductions.</param>
    /// <returns>
    ///     The log likelihood and kernel variance derivative, or negative infinity and zero if all jitter
    ///     attempts fail.
    /// </returns>
    private (double Mll, double DKernelVariance) EvaluateGradient(
        ReadOnlySpan<double> rho, double sigma, Span<double> dRho, GradientWorkspace work)
    {
        var kernel = work.Kernel;
        double[,] c = Covariance(rho, sigma, kernel, work.Covariance);
        if (!TryFactor(c, out double[,] l, work))
        {
            dRho.Clear();
            return (double.NegativeInfinity, 0.0);
        }
        // MLL = −½ logdet C − ½ yᵀC⁻¹y − ½ n log 2π, using logdet C = 2·Σ log L_ii and yᵀC⁻¹y = ‖L⁻¹y‖².
        double logdet = 0.0;
        for (int i = 0; i < _n; i++)
            logdet += 2.0 * Math.Log(l[i, i]);
        double[] invLy = work.Solved;
        _y.CopyTo(invLy, 0);
        LinAlg.SolveTriangularInPlace(l, invLy, upper: false);
        for (int i = 0; i < _n; i++)
            invLy[i] *= invLy[i];
        double mll = -0.5 * logdet - 0.5 * MathUtil.PairwiseSum(invLy) - 0.5 * _n * Math.Log(2.0 * Math.PI);

        // C has already been factored. The same two solves as in GPRegressor write
        // its inverse over it, without building an identity, L⁻¹ or a transpose.
        double[,] cInv = LinAlg.CholeskyInverse(l, c);
        double[] alpha = work.Views?.MultiplyTargets() ?? LinAlg.Dot(cInv, _y);

        // Keep the original row-major reductions. Each kernel value is needed once
        // for G ⊙ M and once for G ⊙ M' before its slot can hold the latter product.
        var terms = work.Terms;
        int flat = 0;
        for (int i = 0; i < _n; i++)
            for (int j = 0; j < _n; j++)
            {
                double gij = 0.5 * (alpha[i] * alpha[j] - cInv[i, j]);
                double value = kernel[i, j];
                terms[flat++] = gij * value;
                kernel[i, j] = gij * (-0.5 * value);
            }
        double dKernelVar = MathUtil.PairwiseSum(terms);

        // Each plane contains exactly n*n entries. Preserve their positions
        // so the existing reduction still gets the same sequence of products.
        var factors = MemoryMarshal.CreateReadOnlySpan(ref kernel[0, 0], terms.Length);
        for (int d = 0; d < _dim; d++)
        {
            var squares = MemoryMarshal.CreateReadOnlySpan(ref _squaredXDiff[d, 0, 0], terms.Length);
            int offset = 0;
            if (Vector.IsHardwareAccelerated && terms.Length >= 16)
            {
                var target = MemoryMarshal.Cast<double, Vector<double>>(terms.AsSpan());
                var fs = MemoryMarshal.Cast<double, Vector<double>>(factors);
                var xs = MemoryMarshal.Cast<double, Vector<double>>(squares);
                for (int v = 0; v < target.Length; v++)
                    target[v] = fs[v] * xs[v];
                offset = target.Length * Vector<double>.Count;
            }
            for (; offset < terms.Length; offset++)
                terms[offset] = factors[offset] * squares[offset];
            dRho[d] = sigma * MathUtil.PairwiseSum(terms);
        }

        return (mll, dKernelVar);
    }

    /// <summary>
    ///     The sum over training points of the leave-one-out predictive log likelihood (Rasmussen &amp;
    ///     Williams 2006, Eqns (5.10)–(5.12)) at the hyperparameter setting <paramref name="hp" /> — the
    ///     measure SAASBO-MAP uses to choose among its <c>S</c> pre-selected <c>τ</c> models (§A.2). With
    ///     <c>C⁻¹</c> and <c>α = C⁻¹y</c>, the LOO mean/variance are
    ///     <c>μ_i = y_i − α_i / [C⁻¹]_{ii}</c> and <c>σ²_i = 1 / [C⁻¹]_{ii}</c>, and the score is
    ///     <c>Σ_i (−½ log σ²_i − (y_i − μ_i)² / (2σ²_i) − ½ log 2π)</c>. Returns
    ///     <see cref="double.NegativeInfinity" /> when the covariance will not factor (so that model is
    ///     never selected).
    /// </summary>
    /// <param name="hp">The hyperparameter setting <c>(ρ, σ²_k)</c> at which to score the model.</param>
    /// <returns>The summed leave-one-out predictive log likelihood.</returns>
    /// <exception cref="System.ArgumentException"><paramref name="hp" />'s <c>ρ</c> length does not equal <see cref="Dim" />.</exception>
    internal double LeaveOneOutLogLikelihood(SaasHyperparameters hp)
    {
        if (hp.Rho.Length != _dim)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"rho length must equal the input dimension {_dim}."), nameof(hp));

        double[,] c = Covariance(hp.Rho, hp.KernelVariance);
        if (!TryFactor(c, out double[,] l))
            return double.NegativeInfinity;

        double[,] cInv = LinAlg.CholeskyInverse(l, c);
        double[] alpha = LinAlg.Dot(cInv, _y);

        var terms = new double[_n];
        for (int i = 0; i < _n; i++)
        {
            double cii = cInv[i, i];
            if (!(cii > 0.0))
                return double.NegativeInfinity;   // degenerate diagonal → the model is unusable.
            double predVar = 1.0 / cii;
            double residual = alpha[i] / cii;     // y_i − μ_i = α_i / [C⁻¹]_ii.
            terms[i] = -0.5 * Math.Log(predVar) - 0.5 * (residual * residual) / predVar - 0.5 * Math.Log(2.0 * Math.PI);
        }
        return MathUtil.PairwiseSum(terms);
    }

    /// <summary>
    ///     Factors the covariance at <paramref name="hp" /> once and returns a <see cref="SaasPosterior" />
    ///     that evaluates the GP posterior (and its input gradient) cheaply across acquisition candidates.
    ///     Escalates the diagonal jitter until the Cholesky succeeds so a concentrated search still yields a
    ///     usable posterior.
    /// </summary>
    /// <param name="hp">The hyperparameter setting <c>(ρ, σ²_k)</c> to condition on.</param>
    /// <returns>A factored posterior over the training data at the given hyperparameters.</returns>
    /// <exception cref="System.ArgumentException"><paramref name="hp" />'s <c>ρ</c> length does not equal <see cref="Dim" />.</exception>
    /// <exception cref="NumSharp.LinAlgError">The covariance stays non-positive-definite even at the largest jitter.</exception>
    internal SaasPosterior Condition(SaasHyperparameters hp)
    {
        if (hp.Rho.Length != _dim)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"rho length must equal the input dimension {_dim}."), nameof(hp));

        double[,] c = Covariance(hp.Rho, hp.KernelVariance);
        if (!TryFactor(c, out double[,] l))
            throw new NumSharp.LinAlgError("SAAS covariance is not positive definite at the largest jitter.");

        double[] invY = LinAlg.SolveTriangular(l, _y, upper: false);
        LinAlg.SolveTriangularInPlace(l, invY, upper: false, transposeA: true);   // C⁻¹y
        return new SaasPosterior(this, hp.Rho, hp.KernelVariance, l, invY);
    }

    /// <summary>Attempts a Cholesky factorization, escalating the diagonal jitter until it succeeds.</summary>
    /// <param name="c">The covariance matrix (mutated: jitter is added in place on retries).</param>
    /// <param name="l">The lower Cholesky factor when the method returns <c>true</c>.</param>
    /// <param name="work">
    ///     Optional evaluation workspace whose factor buffer and matrix view can be reused across attempts.
    /// </param>
    /// <returns><c>true</c> if some jitter level factored; <c>false</c> if even the largest failed.</returns>
    private bool TryFactor(double[,] c, out double[,] l, GradientWorkspace? work = null)
    {
        double prev = 0.0;
        foreach (double jitter in JitterLevels)
        {
            // Jitter is cumulative on the diagonal — add only the increment over the previous level so the
            // matrix is not re-cloned each attempt.
            double add = jitter - prev;
            prev = jitter;
            if (add != 0.0)
                for (int i = 0; i < _n; i++)
                    c[i, i] += add;
            try
            {
                l = work is null ? LinAlg.Cholesky(c)
                    : work.Views?.Factor(work.Factor) ?? LinAlg.Cholesky(c, work.Factor);
                return true;
            }
            catch (NumSharp.LinAlgError)
            {
                // not positive definite at this jitter; escalate.
            }
        }
        l = new double[0, 0];
        return false;
    }
}
