// Beyond-core copy of the Matérn-5/2 ARD Gaussian-process regressor for the model-based samplers
// (TuRBO-1 / TuRBO-m / REMBO). This is a VERBATIM duplicate of the Optuna-parity GP stack's
// OptunaSharp.Gp.GPRegressor, moved into its own namespace so these beyond-core samplers can own and
// evolve their GP machinery — e.g. REMBO's paper-faithful squared-exponential kernel lives beside this
// class in the same toolkit — WITHOUT modifying the shared parity stack that OptunaSharp.Samplers.GPSampler
// and the GP terminators depend on (the project rule: never change a preexisting component when a sampler
// needs it different — copy it). The kernel here stays Matérn-5/2 ARD because that is TuRBO's own paper
// choice (Eriksson et al. 2019, §C); REMBO instead uses the SquaredExponentialGp in this namespace.
// Keep this diff-identical to the parity GPRegressor so the two can be cross-referenced; any change meant
// for GPSampler belongs in OptunaSharp.Gp, not here.

using System;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Samplers.ModelBased.Gp;

/// <summary>
///     Gaussian-process regressor over a Matérn-5/2 ARD kernel — port of <c>GPRegressor</c> in
///     <c>optuna/_gp/gp.py</c>, the surrogate <see cref="OptunaSharp.Samplers.GPSampler" /> fits to the observed trials.
///     This type holds the kernel <b>forward</b> pass (<see cref="Kernel()" />,
///     <see cref="MarginalLogLikelihood" />) and the <b>hand-derived analytic gradient</b> of the
///     fit objective (<see cref="LossAndGrad" />) that replaces Optuna's PyTorch autograd.
///
///     <para><b>The §7 autodiff decision gate.</b> Optuna computes the marginal-log-likelihood
///     gradient with <c>torch.autograd</c> (its <c>Matern52Kernel</c> even writes its own backward).
///     Keeping the GP in Tier N (BCL + NumSharp only, no ~600 MB TorchSharp) requires deriving that
///     gradient by hand. The Matérn-5/2 marginal-likelihood gradient is closed form, so this is a
///     pure-managed computation; it is validated to match live PyTorch autograd to ~1e-11 (a
///     finite-difference self-check confirms correctness independently). See PORTING_PLAN §7.</para>
///
///     <para><b>Tolerance, not bit-exact (documented boundary).</b> The forward rides
///     <see cref="LinAlg.Cholesky(double[,])" /> (byte-identical to NumPy via OpenBLAS) and the managed
///     <see cref="LinAlg.SolveTriangular(double[,],double[],bool)" />; the gradient is a different
///     sequence of float ops than autograd's reverse pass, so loss and gradient agree with Python to
///     ~1e-11, not bit-for-bit — the managed-vs-LAPACK / autograd-order class the plan already
///     excuses for the GP stack. Everything downstream (the fit trajectory, the sampled params) is
///     therefore parity-verified to a tolerance rather than byte-for-byte.</para>
///
///     <para><b>The gradient (for a future reader diffing against Python).</b> With hyperparameters
///     <c>w = inverse_squared_lengthscales</c>, <c>s = kernel_scale</c>, <c>ν = noise_var</c>, the
///     squared-difference tensor <c>D[i,j,d]</c>, <c>S = D · w</c>, the Matérn value <c>M(S)</c> and
///     its derivative <c>M'(S) = dM/dS</c>, kernel <c>K = s·M(S)</c>, covariance <c>C = K + ν·I</c>,
///     Cholesky <c>C = L·Lᵀ</c>, <c>α = C⁻¹y</c>, and <c>G = ½(ααᵀ − C⁻¹)</c>:
///     <list type="bullet">
///       <item><c>∂MLL/∂w[d] = s · Σᵢⱼ (G ⊙ M'(S))[i,j] · D[i,j,d]</c></item>
///       <item><c>∂MLL/∂s   = Σᵢⱼ G[i,j] · M(S)[i,j]</c></item>
///       <item><c>∂MLL/∂ν   = ½(α·α − tr(C⁻¹))</c></item>
///     </list>
///     The fit optimizes raw (log-transformed) parameters, so each derivative is chained through
///     <c>w = eᵘ</c>, <c>s = eᵘ</c>, <c>ν = eᵘ + minimum_noise</c>, and the analytic
///     <see cref="Prior" /> derivative is added.</para>
/// </summary>
internal sealed class GPRegressor
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna._gp.gp");

    private readonly bool[] _isCategorical;
    private readonly double[,] _xTrain;   // (N, n_params) — completed trials only (kernel()/MLL/fit)
    private readonly double[] _yTrain;     // (N,)
    // squared_X_diff[i, j, d] as n_params planes of N × N, plane d at d * N * N, row-major (2026-12-07 perf pass): the
    // fit's distance sum and its length-scale gradient read one dimension's plane contiguously, in vectors, instead of a
    // (N, N, n_params) cube strided by n_params. The values are the cube's; only the layout differs. Built on first use
    // (SquaredXDiffPlanes), rented from the shared pool, and returned once a fit no longer needs it
    // (ReleaseSquaredXDiffPlanes); null in between. See SquaredXDiffPlanes for why.
    private double[]? _squaredXDiffPlanes;
    private readonly int _n;               // number of training (completed) points
    private readonly int _nParams;

    // The "all" set — completed trials plus any running trials appended by the Kriging-Believer path
    // (append_running_data). Equal to the train set until AppendRunningData is called. The posterior
    // (mean/variance and their gradients) reads these, matching Optuna's posterior() over _X_all.
    private double[,] _xAll;   // (N_all, n_params)
    private double[] _yAll;    // (N_all,)
    private int _nAll;         // number of "all" points

    /// <summary><c>inverse_squared_lengthscales</c> (one per parameter). Mutated by the fit loop.</summary>
    internal double[] InverseSquaredLengthscales { get; set; }

    /// <summary><c>kernel_scale</c>. Mutated by the fit loop.</summary>
    internal double KernelScale { get; set; }

    /// <summary><c>noise_var</c>. Mutated by the fit loop.</summary>
    internal double NoiseVar { get; set; }

    /// <summary>The number of normalized input coordinates modeled by the GP.</summary>
    internal int Dim => _nParams;

    /// <summary><c>length_scales = 1 / √(inverse_squared_lengthscales)</c> — the per-parameter length scales the acqf optimizer preconditions with.</summary>
    internal double[] LengthScales
    {
        get
        {
            var ls = new double[_nParams];
            for (int d = 0; d < _nParams; d++)
                ls[d] = 1.0 / Math.Sqrt(InverseSquaredLengthscales[d]);
            return ls;
        }
    }

    /// <summary>Creates a GP with fixed training observations and the supplied Matern kernel and noise parameters.</summary>
    /// <param name="isCategorical">A flag per coordinate indicating that the kernel must use categorical equality instead of numerical distance.</param>
    /// <param name="xTrain">The training inputs, with one normalized point per row and one parameter per column.</param>
    /// <param name="yTrain">The observed objective values used to train or condition the model.</param>
    /// <param name="inverseSquaredLengthscales">The positive inverse squared kernel length scale of each coordinate.</param>
    /// <param name="kernelScale">The positive amplitude multiplying the kernel covariance.</param>
    /// <param name="noiseVar">The observation-noise variance added to the training covariance diagonal.</param>
    /// <exception cref="System.ArgumentException">The training target count, categorical flags, or length-scale count does not agree with the training matrix dimensions.</exception>
    /// <remarks>Training arrays and categorical flags are retained by reference. Callers must keep their contents stable while this model or its cached covariance is in use.</remarks>
    internal GPRegressor(
        bool[] isCategorical,
        double[,] xTrain,
        double[] yTrain,
        double[] inverseSquaredLengthscales,
        double kernelScale,
        double noiseVar)
    {
        _n = xTrain.GetLength(0);
        _nParams = xTrain.GetLength(1);
        if (yTrain.Length != _n)
            throw new ArgumentException("y_train length must equal the number of rows in X_train.");
        if (isCategorical.Length != _nParams)
            throw new ArgumentException("is_categorical length must equal the number of parameters.");
        if (inverseSquaredLengthscales.Length != _nParams)
            throw new ArgumentException("inverse_squared_lengthscales length must equal the number of parameters.");

        _isCategorical = isCategorical;
        // The fit owns the training buffers and retains them across posterior queries. Keeping the
        // same row order is essential because cached distances and covariance factors index them.
        _xTrain = xTrain;
        _yTrain = yTrain;
        _xAll = xTrain;   // == train set until AppendRunningData appends the running (fantasy) data.
        _yAll = yTrain;
        _nAll = _n;
        InverseSquaredLengthscales = inverseSquaredLengthscales;
        KernelScale = kernelScale;
        NoiseVar = noiseVar;

        // squared_X_diff is built on first use (SquaredXDiffPlanes): a regressor built only for its kernel parameters
        // (fit_kernel_params' default warm start) never computes it.
    }

    /// <summary>
    ///     <c>squared_X_diff[i, j, d] = (X[i,d] - X[j,d])**2</c> (the Hamming indicator for categoricals), one N × N plane
    ///     per dimension, built from the training rows on first use with the constructor's former loop.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         2026-12-07 perf pass. <see cref="FitKernelParams" /> builds a default regressor on every call whether or not
    ///         the fit from the warm start succeeds, and the planes (N² × n_params values: 480 KB for 100 six-dimensional
    ///         points) were built eagerly for each, a large-object-heap allocation from about 42 such points on, collected
    ///         only with generation 2. They are now built when a fit or <see cref="Kernel()" /> first reads them, from
    ///         <see cref="System.Buffers.ArrayPool{T}.Shared" />, and returned by <see cref="ReleaseSquaredXDiffPlanes" />
    ///         when the fit is done with them, so consecutive trials reuse one array.
    ///     </para>
    ///     <para>
    ///         The values are the constructor's: the same loop over the training rows, which the constructor's contract
    ///         keeps stable while the model is in use. A rented array can be longer than N² × n_params; nothing reads
    ///         past that length.
    ///     </para>
    /// </remarks>
    private double[] SquaredXDiffPlanes => _squaredXDiffPlanes ??= BuildSquaredXDiffPlanes();

    /// <summary>Builds <see cref="SquaredXDiffPlanes" /> into an array rented from the shared pool.</summary>
    /// <returns>The planes; the first N² × n_params values are written, any further ones are stale and never read.</returns>
    private double[] BuildSquaredXDiffPlanes()
    {
        double[] planes = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(_nParams * _n * _n, 1));
        for (int i = 0; i < _n; i++)
            for (int j = 0; j < _n; j++)
                for (int d = 0; d < _nParams; d++)
                {
                    double diff = _xTrain[i, d] - _xTrain[j, d];
                    double sq = diff * diff;
                    planes[(d * _n + i) * _n + j] = _isCategorical[d] ? (sq > 0.0 ? 1.0 : 0.0) : sq;
                }
        return planes;
    }

    /// <summary>
    ///     Returns <see cref="SquaredXDiffPlanes" />' array to the shared pool and forgets it; a later read builds it again.
    /// </summary>
    /// <remarks>
    ///     Called only by <see cref="FitInner" /> on the regressor it is fitting, which nothing else holds yet, so no
    ///     reader can still be using the returned array. The field is cleared before the return, so the array is never
    ///     returned twice.
    /// </remarks>
    private void ReleaseSquaredXDiffPlanes()
    {
        double[]? planes = _squaredXDiffPlanes;
        if (planes is null)
            return;
        _squaredXDiffPlanes = null;
        System.Buffers.ArrayPool<double>.Shared.Return(planes);
    }

    /// <summary>
    ///     <c>Matern52Kernel</c>: value <c>M(t)</c> and derivative <c>dM/dt</c> at a squared distance
    ///     <c>t</c>. With <c>u = √(5t)</c>, <c>M = e^{-u}(5/3·t + u + 1)</c> and
    ///     <c>dM/dt = -5/6·(u + 1)·e^{-u}</c> (Optuna saves this derivative by hand to avoid the
    ///     autograd divide-by-zero at <c>t = 0</c>).
    /// </summary>
    /// <param name="t">The nonnegative squared kernel distance between two input points.</param>
    /// <returns>The Matern-5/2 kernel value and derivative for the supplied distance argument.</returns>
    internal static (double Value, double Deriv) Matern52(double t)
    {
        double u = Math.Sqrt(5.0 * t);
        double expPart = Math.Exp(-u);
        double value = expPart * ((5.0 / 3.0) * t + u + 1.0);
        double deriv = (-5.0 / 6.0) * (u + 1.0) * expPart;
        return (value, deriv);
    }

    /// <summary>
    ///     <see cref="Matern52(double)" /> for every lane of <paramref name="t" />: each lane's value and derivative have
    ///     the bits the scalar function gives that lane's distance (a NaN distance gives NaN in both forms, see the remarks).
    /// </summary>
    /// <param name="t">Nonnegative squared kernel distances, one per lane.</param>
    /// <returns>The Matern-5/2 kernel value and derivative of every lane.</returns>
    /// <remarks>
    ///     <para>
    ///         <b>Bit-identical vector form (2026-12-08 perf pass).</b> <c>5t</c>, <c>u = √(5t)</c>, the polynomial
    ///         <c>((5/3·t) + u) + 1</c>, its product with the exponential and the derivative's <c>((-5/6)·(u + 1))·e^{-u}</c>
    ///         are lane-wise IEEE operations in the scalar function's order and with its folded constants, each rounded once
    ///         and none fused into a multiply-add (the JIT contracts nothing it is not asked to), so every lane rounds as the
    ///         scalar expression does. <see cref="System.Numerics.Vector.SquareRoot{T}" /> is the correctly rounded square
    ///         root on every tier (<c>sqrtpd</c>, or <see cref="Math.Sqrt" /> per element in the software fallback), the
    ///         same double <see cref="Math.Sqrt" /> returns.
    ///     </para>
    ///     <para>
    ///         Only <c>e^{-u}</c> stays per lane (<see cref="ExpOfNegatedLanes" />), from the same <see cref="Math.Exp" />
    ///         the scalar function calls: a vector exponential rounds differently, so it would change the bits.
    ///     </para>
    ///     <para>
    ///         <b>NaN.</b> A NaN distance gives a NaN value and derivative in both forms, but which NaN (its sign and
    ///         payload) is not part of the contract: in <c>e^{-u}·(…)</c> two NaN operands meet (the exponential's, whose
    ///         sign <c>-u</c> flipped, and the polynomial's), the processor returns one of them, and the JIT may order a
    ///         multiplication's operands differently in the two forms (observed with .NET 8 on x64, 2026-12-08: the scalar
    ///         function returned the distance's NaN, the vector form the exponential's; .NET 10 picked the same one in
    ///         both). IEEE 754 leaves that choice open, and no result can depend on it: a NaN distance makes the whole fit
    ///         NaN.
    ///     </para>
    ///     <para>
    ///         Callers use it only when <see cref="System.Numerics.Vector.IsHardwareAccelerated" /> holds; the scalar
    ///         <see cref="Matern52(double)" /> stays every other path and the columns after a row's last whole vector.
    ///     </para>
    /// </remarks>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static (System.Numerics.Vector<double> Value, System.Numerics.Vector<double> Deriv) Matern52(
        System.Numerics.Vector<double> t)
    {
        System.Numerics.Vector<double> u = System.Numerics.Vector.SquareRoot(new System.Numerics.Vector<double>(5.0) * t);
        System.Numerics.Vector<double> expPart = ExpOfNegatedLanes(u);
        System.Numerics.Vector<double> value =
            expPart * (new System.Numerics.Vector<double>(5.0 / 3.0) * t + u + System.Numerics.Vector<double>.One);
        System.Numerics.Vector<double> deriv =
            new System.Numerics.Vector<double>(-5.0 / 6.0) * (u + System.Numerics.Vector<double>.One) * expPart;
        return (value, deriv);
    }

    /// <summary><c>Math.Exp(-u)</c> for every lane of <paramref name="u" />, written into one vector.</summary>
    /// <param name="u">The lanes whose negation is exponentiated.</param>
    /// <returns>A vector holding <c>e^{-u}</c> lane by lane.</returns>
    /// <remarks>
    ///     Each lane is negated and exponentiated by the scalar operations <see cref="Matern52(double)" /> uses
    ///     (<c>-u</c> flips the sign bit, then <see cref="Math.Exp" />), so a lane gets exactly the scalar
    ///     <c>expPart</c>, signed zeros and NaN payloads included; a vector negation could be lowered as <c>0 - u</c>,
    ///     which turns <c>+0.0</c> into <c>+0.0</c> instead of <c>-0.0</c>.
    /// </remarks>
    private static System.Numerics.Vector<double> ExpOfNegatedLanes(System.Numerics.Vector<double> u)
    {
        System.Runtime.CompilerServices.Unsafe.SkipInit(out System.Numerics.Vector<double> result);
        ref double lane0 = ref System.Runtime.CompilerServices.Unsafe.As<System.Numerics.Vector<double>, double>(ref result);
        for (int lane = 0; lane < System.Numerics.Vector<double>.Count; lane++)
            System.Runtime.CompilerServices.Unsafe.Add(ref lane0, lane) = Math.Exp(-u[lane]);
        return result;
    }

    /// <summary>A vector whose first lane is <paramref name="first" /> and whose other lanes are <c>+0.0</c>.</summary>
    /// <param name="first">The first lane's value.</param>
    /// <returns>The vector <c>(first, 0.0, …, 0.0)</c>.</returns>
    /// <remarks>
    ///     <see cref="LossAndGrad" />'s diagonal term: adding it to a row's first vector (which starts on the diagonal)
    ///     adds <c>ν</c> to the diagonal lane and <c>0.0</c> to the others, exactly the scalar
    ///     <c>(i == j ? ν : 0.0)</c>. The lanes are cleared explicitly, so the result does not depend on whether stack
    ///     memory is zeroed.
    /// </remarks>
    private static System.Numerics.Vector<double> FirstLaneOnly(double first)
    {
        Span<double> lanes = stackalloc double[System.Numerics.Vector<double>.Count];
        lanes.Clear();
        lanes[0] = first;
        return new System.Numerics.Vector<double>(lanes);
    }

    /// <summary>The squared distance <c>S[i,j] = Σ_d squared_X_diff[i,j,d] · w[d]</c>.</summary>
    /// <returns>The pairwise length-scale-weighted squared distances between input rows.</returns>
    private double[,] SquaredDistance() => SquaredDistance(new double[_n, _n]);

    /// <summary>
    ///     <see cref="SquaredDistance()" /> into a caller's n × n buffer, every element overwritten: the same sums in the
    ///     same order, for <see cref="LossAndGrad" />, which reuses one buffer across the fit's evaluations (plan 15).
    /// </summary>
    /// <param name="s">The n × n buffer to fill; its previous contents are irrelevant.</param>
    /// <returns><paramref name="s" />, holding the weighted squared distances between the training rows.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="s" /> is smaller than n × n.</exception>
    /// <remarks>
    ///     <para>
    ///         <b>Half the sums (2026-12-07 perf pass).</b> <c>S</c> is symmetric to the bit: <c>X[j,d] - X[i,d]</c> is
    ///         exactly <c>-(X[i,d] - X[j,d])</c> under round-to-nearest, so both squares (and indicators) are the same
    ///         double, and both sums add the same terms in the same dimension order. Each pair is summed once, on
    ///         <c>j &gt;= i</c>, and written to both entries. (The training inputs are finite normalized parameters; a NaN
    ///         input could carry another payload on the mirrored side.)
    ///     </para>
    ///     <para>
    ///         <b>Vector path.</b> One lane per <c>j</c>: each lane starts at <c>0.0</c> and adds <c>plane_d[i, j] * w[d]</c>
    ///         in dimension order, lane-wise, with no fused multiply-add, so every sum has the scalar bits; the columns
    ///         after the last whole vector take the scalar path.
    ///     </para>
    /// </remarks>
    private double[,] SquaredDistance(double[,] s)
    {
        double[] w = InverseSquaredLengthscales;
        int nn = _n * _n;
        int lanes = System.Numerics.Vector<double>.Count;
        double[] planeValues = SquaredXDiffPlanes;
        ref double planes = ref System.Runtime.InteropServices.MemoryMarshal.GetArrayDataReference(planeValues);
        for (int i = 0; i < _n; i++)
        {
            int j = i;
            if (System.Numerics.Vector.IsHardwareAccelerated && _n - i >= lanes)
            {
                // Vector path: whole vectors of j from the diagonal on.
                for (; j <= _n - lanes; j += lanes)
                {
                    var acc = System.Numerics.Vector<double>.Zero;
                    for (int d = 0; d < _nParams; d++)
                        acc += System.Numerics.Vector.LoadUnsafe(ref planes, (nuint)(d * nn + i * _n + j))
                               * new System.Numerics.Vector<double>(w[d]);
                    for (int lane = 0; lane < lanes; lane++)
                    {
                        s[i, j + lane] = acc[lane];
                        s[j + lane, i] = acc[lane];
                    }
                }
            }
            // Scalar path: the columns after the last whole vector, or the whole upper row.
            for (; j < _n; j++)
            {
                double acc = 0.0;
                for (int d = 0; d < _nParams; d++)
                    acc += planeValues[d * nn + i * _n + j] * w[d];
                s[i, j] = acc;
                s[j, i] = acc;
            }
        }
        return s;
    }

    /// <summary>
    ///     The training kernel matrix <c>K = kernel_scale · M(S)</c> (no noise on the diagonal),
    ///     matching <c>GPRegressor.kernel()</c> with no arguments.
    /// </summary>
    /// <returns>The Matern-5/2 covariance matrix before adding observation noise.</returns>
    /// <remarks>
    ///     <b>Half the pairs, a vector at a time (2026-12-08 perf pass).</b> <c>S</c> is symmetric to the bit
    ///     (<see cref="SquaredDistance(double[,])" /> writes one sum to both entries), so <c>K</c> is: each pair's value is
    ///     taken once, on <c>j &gt;= i</c>, and written to both entries. Each row's pairs run a vector at a time where the
    ///     hardware has vectors, through the bit-identical <see cref="Matern52(System.Numerics.Vector{double})" /> and a
    ///     lane-wise product with the scale; the pairs after a row's last whole vector, and every pair without vector
    ///     hardware, take the scalar <see cref="Matern52(double)" />.
    /// </remarks>
    internal double[,] Kernel()
    {
        double[,] s = SquaredDistance();
        double scale = KernelScale;
        var k = new double[_n, _n];
        int lanes = System.Numerics.Vector<double>.Count;
        bool vectorPairs = System.Numerics.Vector.IsHardwareAccelerated;
        var scaleVector = new System.Numerics.Vector<double>(scale);
        for (int i = 0; i < _n; i++)
        {
            int j = i;
            if (vectorPairs)
            {
                // Vector path: whole vectors of j from the diagonal on; each lane is also its mirrored entry.
                for (; j <= _n - lanes; j += lanes)
                {
                    System.Numerics.Vector<double> kij =
                        scaleVector * Matern52(System.Numerics.Vector.LoadUnsafe(ref s[i, j])).Value;
                    System.Numerics.Vector.StoreUnsafe(kij, ref k[i, j]);
                    for (int lane = 0; lane < lanes; lane++)
                        k[j + lane, i] = kij[lane];
                }
            }
            // Scalar path: the pairs after the last whole vector, or the whole upper row.
            for (; j < _n; j++)
            {
                double kij = scale * Matern52(s[i, j]).Value;
                k[i, j] = kij;
                k[j, i] = kij;
            }
        }
        return k;
    }

    /// <summary>
    ///     The cross-kernel matrix <c>K[b,j] = kernel_scale · M(sqdist(x1_b, x2_j))</c> — the two-argument
    ///     <c>GPRegressor.kernel(X1, X2)</c>, used by the posterior. <paramref name="x1" /> is
    ///     <c>(B, dim)</c>, <paramref name="x2" /> is <c>(N, dim)</c>; the result is <c>(B, N)</c>.
    /// </summary>
    /// <param name="x1">The first matrix of normalized input rows.</param>
    /// <param name="x2">The second matrix of normalized input rows.</param>
    /// <returns>The Matern-5/2 covariance matrix before adding observation noise.</returns>
    internal double[,] Kernel(double[,] x1, double[,] x2)
    {
        int b = x1.GetLength(0);
        int nn = x2.GetLength(0);
        double[] w = InverseSquaredLengthscales;
        double scale = KernelScale;
        var k = new double[b, nn];
        // Joint predictions compare the query matrix with itself. Squaring the reversed
        // difference gives the same bits for finite coordinates (also for the Hamming
        // indicator). Keep both evaluations for non-finite inputs with distinct NaNs.
        bool symmetric = ReferenceEquals(x1, x2);
        if (symmetric)
            foreach (double value in x1)
                if (!double.IsFinite(value))
                {
                    symmetric = false;
                    break;
                }
        if (symmetric && System.Numerics.Vector.IsHardwareAccelerated && b >= 32)
        {
            // Reuse the posterior kernel's point-wise SIMD path on the upper
            // triangle. Finite coordinates guarantee equal mirrored distances.
            int length = checked(_nParams * nn);
            double[] transposed = System.Buffers.ArrayPool<double>.Shared.Rent(length);
            try
            {
                for (int d = 0; d < _nParams; d++)
                    for (int j = 0; j < nn; j++)
                        transposed[d * nn + j] = x2[j, d];
                var output = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref k[0, 0], k.Length);
                KernelRows(x1, 0, b, x2, nn, w, scale, output, transposed.AsSpan(0, length), upperOnly: true);
                for (int i = 1; i < b; i++)
                    for (int j = 0; j < i; j++)
                        k[i, j] = k[j, i];
                return k;
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(transposed);
            }
        }
        for (int i = 0; i < b; i++)
            for (int j = symmetric ? i : 0; j < nn; j++)
            {
                double acc = 0.0;
                for (int d = 0; d < _nParams; d++)
                {
                    double diff = x1[i, d] - x2[j, d];
                    double sq = diff * diff;
                    if (_isCategorical[d])
                        sq = sq > 0.0 ? 1.0 : 0.0;
                    acc += sq * w[d];
                }
                k[i, j] = scale * Matern52(acc).Value;
                if (symmetric && i != j)
                    k[j, i] = k[i, j];
            }
        return k;
    }

    /// <summary>
    ///     The GP posterior mean and variance at the query points <paramref name="x" /> (<c>(B, dim)</c>)
    ///     — <c>GPRegressor.posterior(x, joint=False)</c>. With <c>k = kernel(x, X)</c>,
    ///     <c>mean = k · C⁻¹y</c> and <c>var = kernel_scale − k · (C⁻¹kᵀ)</c> (clamped at 0), reusing the
    ///     cached Cholesky factor and <c>C⁻¹y</c> from <see cref="CacheMatrix" />. Consumed by the
    ///     acquisition functions (Phase 3.2 part 3).
    /// </summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <returns>The posterior mean and marginal variance at each query row.</returns>
    /// <exception cref="System.InvalidOperationException">The training covariance has not been prepared by CacheMatrix.</exception>
    /// <remarks>
    ///     <para>
    ///         Computed <see cref="PosteriorRowBlock" /> query rows at a time (2026-12-07 perf pass): the acquisition
    ///         optimizer asks for 2,048 candidates at once, and the whole cross-kernel matrix and its solve were two
    ///         B × N_all large-object-heap matrices per trial (1.6 MB each at 100 points), most of a GP study's allocation
    ///         and of its full collections. A row's mean, solve and variance read only that row, with the same operations
    ///         in the same order as before (<see cref="LinAlg.CholeskySolveRightBlock" />), so every value keeps its bits.
    ///     </para>
    /// </remarks>
    internal (double[] Mean, double[] Var) Posterior(double[,] x)
    {
        if (_covYYChol is null)
            throw new InvalidOperationException("Call CacheMatrix before Posterior.");

        int b = x.GetLength(0);
        var mean = new double[b];
        var variance = new double[b];
        if (b == 0)
            return (mean, variance);

        int nAll = _nAll;
        int blockRows = Math.Min(b, PosteriorRowBlock);
        double[] w = InverseSquaredLengthscales;
        double scale = KernelScale;
        // Pooled, and sized for one slice of rows: cov_fx_fX's rows, row-major, and the solve's transposed block.
        double[] kernelBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(blockRows * nAll, 1));
        double[] solveBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(blockRows * nAll, 1));
        // The training rows by dimension ([d * N_all + j]), for KernelRows' vector path over training points (2026-12-07
        // perf pass); built per call from _xAll's current values, and only when a batch is large enough to pay for it.
        bool vectorRows = System.Numerics.Vector.IsHardwareAccelerated
                          && nAll >= System.Numerics.Vector<double>.Count && b >= KernelRowsVectorMinBatch;
        double[]? byDimension = vectorRows
            ? System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(_nParams * nAll, 1))
            : null;
        try
        {
            if (byDimension is not null)
            {
                for (int d = 0; d < _nParams; d++)
                    for (int j = 0; j < nAll; j++)
                        byDimension[d * nAll + j] = _xAll[j, d];
            }

            for (int start = 0; start < b; start += blockRows)
            {
                int rows = Math.Min(blockRows, b - start);
                Span<double> k = kernelBuffer.AsSpan(0, rows * nAll);
                KernelRows(x, start, rows, _xAll, nAll, w, scale, k,                // cov_fx_fX[start .. start + rows)
                    byDimension is null ? ReadOnlySpan<double>.Empty : byDimension.AsSpan(0, _nParams * nAll));

                // mean = cov_fx_fX @ C⁻¹y, one sequential sum per row. Four rows run side by side (2026-12-07 perf
                // pass): each sum is still its own chain in j order, but four independent chains hide the addition's
                // latency that one chain waits on; the rows after the last group of four take the single-row loop.
                int r = 0;
                for (; r + 3 < rows; r += 4)
                {
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    int o0 = r * nAll, o1 = o0 + nAll, o2 = o1 + nAll, o3 = o2 + nAll;
                    for (int j = 0; j < nAll; j++)
                    {
                        double c = _covYYInvY[j];
                        s0 += k[o0 + j] * c;
                        s1 += k[o1 + j] * c;
                        s2 += k[o2 + j] * c;
                        s3 += k[o3 + j] * c;
                    }
                    mean[start + r] = s0;
                    mean[start + r + 1] = s1;
                    mean[start + r + 2] = s2;
                    mean[start + r + 3] = s3;
                }
                for (; r < rows; r++)
                {
                    double s = 0.0;
                    for (int j = 0; j < nAll; j++)
                        s += k[r * nAll + j] * _covYYInvY[j];
                    mean[start + r] = s;
                }

                // V = cov_fx_fX @ C⁻¹ = solve( X (L Lᵀ) = cov_fx_fX ) via two right-side triangular solves (X Lᵀ =
                // cov_fx_fX, then X L = that), fused on one block (plan 15); the block holds V transposed.
                Span<double> v = solveBuffer.AsSpan(0, nAll * rows);
                LinAlg.CholeskySolveRightBlock(_covYYChol, k, rows, nAll, v);

                // var = scale - Σ_j cov_fx_fX[r, j] · V[r, j], four rows side by side as for the mean.
                r = 0;
                for (; r + 3 < rows; r += 4)
                {
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    int o0 = r * nAll, o1 = o0 + nAll, o2 = o1 + nAll, o3 = o2 + nAll;
                    for (int j = 0; j < nAll; j++)
                    {
                        int vj = j * rows + r;
                        s0 += k[o0 + j] * v[vj];
                        s1 += k[o1 + j] * v[vj + 1];
                        s2 += k[o2 + j] * v[vj + 2];
                        s3 += k[o3 + j] * v[vj + 3];
                    }
                    variance[start + r] = Math.Max(0.0, KernelScale - s0);
                    variance[start + r + 1] = Math.Max(0.0, KernelScale - s1);
                    variance[start + r + 2] = Math.Max(0.0, KernelScale - s2);
                    variance[start + r + 3] = Math.Max(0.0, KernelScale - s3);
                }
                for (; r < rows; r++)
                {
                    double s = 0.0;
                    for (int j = 0; j < nAll; j++)
                        s += k[r * nAll + j] * v[j * rows + r];
                    variance[start + r] = Math.Max(0.0, KernelScale - s);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(kernelBuffer);
            System.Buffers.ArrayPool<double>.Shared.Return(solveBuffer);
            if (byDimension is not null)
                System.Buffers.ArrayPool<double>.Shared.Return(byDimension);
        }
        return (mean, variance);
    }

    /// <summary>
    ///     How many query rows <see cref="Posterior" /> computes at a time: large enough for the triangular sweeps' vector
    ///     path to run whole vectors, small enough that a slice's two buffers stay out of the large object heap for a few
    ///     hundred training points.
    /// </summary>
    private const int PosteriorRowBlock = 64;

    /// <summary>
    ///     The smallest query batch for which <see cref="Posterior" /> lays the training rows out by dimension for
    ///     <see cref="KernelRows" />' vector path: the layout costs one pass over the training rows, which a single
    ///     query row (the local search's point evaluations) would not earn back.
    /// </summary>
    private const int KernelRowsVectorMinBatch = 8;

    /// <summary>
    ///     Rows <paramref name="start" /> .. <paramref name="start" /> + <paramref name="rows" /> of
    ///     <see cref="Kernel(double[,], double[,])" />'s <c>K[b, j]</c>, written row-major into <paramref name="k" />: the same
    ///     sums in the same order, the same scale and Matérn 5/2 value.
    /// </summary>
    /// <param name="x1">The query rows (B × dim).</param>
    /// <param name="start">The first query row.</param>
    /// <param name="rows">How many query rows.</param>
    /// <param name="x2">The training rows (N × dim).</param>
    /// <param name="nn">How many training rows to read (N).</param>
    /// <param name="w">The inverse squared length scales, read once by the caller.</param>
    /// <param name="scale">The kernel scale, read once by the caller.</param>
    /// <param name="k">At least rows × nn values; receives the kernel values.</param>
    /// <param name="x2ByDimension">
    ///     <paramref name="x2" /> laid out by dimension (<c>[d * nn + j]</c>, the same values) for the vector path, or empty
    ///     for the scalar path alone.
    /// </param>
    /// <remarks>
    ///     <b>Vector path (2026-12-07 perf pass).</b> One lane per training point: each lane's distance is accumulated as the
    ///     scalar loop accumulates it (<c>acc = 0.0</c>, then <c>acc += sq * w[d]</c> in dimension order, the categorical
    ///     indicator selected exactly as <c>sq &gt; 0.0 ? 1.0 : 0.0</c>, NaN included), with lane-wise IEEE operations and
    ///     no fused multiply-add, so every distance has the scalar bits. Since the 2026-12-08 perf pass the Matérn value and
    ///     the scale's product are vector operations too (<see cref="Matern52(System.Numerics.Vector{double})" />: the
    ///     square root and the polynomial lane-wise, only <c>Math.Exp</c> per lane), with the same bits as the scalar
    ///     function's. The training points after the last whole vector, and every point without vector hardware or a
    ///     laid-out copy, take the scalar path.
    /// </remarks>
    private void KernelRows(
        double[,] x1, int start, int rows, double[,] x2, int nn, double[] w, double scale, Span<double> k,
        ReadOnlySpan<double> x2ByDimension, bool upperOnly = false)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        bool vector = System.Numerics.Vector.IsHardwareAccelerated && nn >= lanes && !x2ByDimension.IsEmpty;
        bool numerical = vector && nn >= 2 * lanes && Array.IndexOf(_isCategorical, true) < 0;
        ref double t0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(x2ByDimension);
        ref double k0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(k);
        var scaleVector = new System.Numerics.Vector<double>(scale);
        for (int r = 0; r < rows; r++)
        {
            int i = start + r;
            int j = upperOnly ? i : 0;
            if (vector)
            {
                // For numerical spaces share the query and weight broadcasts
                // between two independent training blocks. Each lane still adds
                // contributions in increasing dimension order.
                if (numerical)
                {
                    for (; j <= nn - 2 * lanes; j += 2 * lanes)
                    {
                        var a = System.Numerics.Vector<double>.Zero;
                        var b = a;
                        for (int d = 0; d < _nParams; d++)
                        {
                            int offset = d * nn + j;
                            var query = new System.Numerics.Vector<double>(x1[i, d]);
                            var weight = new System.Numerics.Vector<double>(w[d]);
                            var da = query - System.Numerics.Vector.LoadUnsafe(ref t0, (nuint)offset);
                            var db = query - System.Numerics.Vector.LoadUnsafe(ref t0, (nuint)(offset + lanes));
                            a += (da * da) * weight;
                            b += (db * db) * weight;
                        }
                        System.Numerics.Vector.StoreUnsafe(scaleVector * Matern52(a).Value, ref k0, (nuint)(r * nn + j));
                        System.Numerics.Vector.StoreUnsafe(scaleVector * Matern52(b).Value, ref k0, (nuint)(r * nn + j + lanes));
                    }
                }
                // Remaining whole vectors, including mixed spaces.
                for (; j <= nn - lanes; j += lanes)
                {
                    var acc = System.Numerics.Vector<double>.Zero;
                    for (int d = 0; d < _nParams; d++)
                    {
                        var diff = new System.Numerics.Vector<double>(x1[i, d])
                                   - System.Numerics.Vector.LoadUnsafe(ref t0, (nuint)(d * nn + j));
                        var sq = diff * diff;
                        if (_isCategorical[d])
                            sq = System.Numerics.Vector.ConditionalSelect(
                                System.Numerics.Vector.GreaterThan(sq, System.Numerics.Vector<double>.Zero),
                                System.Numerics.Vector<double>.One, System.Numerics.Vector<double>.Zero);
                        acc += sq * new System.Numerics.Vector<double>(w[d]);
                    }
                    // scale · M(t) for the whole vector: every lane has the scalar bits (see the remarks).
                    System.Numerics.Vector.StoreUnsafe(scaleVector * Matern52(acc).Value, ref k0, (nuint)(r * nn + j));
                }
            }
            // Scalar path: the training points after the last whole vector, or every point.
            for (; j < nn; j++)
            {
                double acc = 0.0;
                for (int d = 0; d < _nParams; d++)
                {
                    double diff = x1[i, d] - x2[j, d];
                    double sq = diff * diff;
                    if (_isCategorical[d])
                        sq = sq > 0.0 ? 1.0 : 0.0;
                    acc += sq * w[d];
                }
                k[r * nn + j] = scale * Matern52(acc).Value;
            }
        }
    }

    /// <summary>
    ///     The <b>joint</b> GP posterior mean and full covariance at the query points <paramref name="x" />
    ///     (<c>(B, dim)</c>) — <c>GPRegressor.posterior(x, joint=True)</c>. With <c>k = kernel(x, X_all)</c>,
    ///     <c>mean = k · C⁻¹y</c>, and the covariance <c>cov = kernel(x, x) − k·C⁻¹·kᵀ</c> whose diagonal is
    ///     clamped ≥ 0 (the off-diagonal covariances stay signed). Used by <see cref="OptunaSharp.Gp.ConditionalGPRegressor" />
    ///     to condition on the running fantasies (Phase 3.2 part 3e-6).
    /// </summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <returns>The posterior mean vector and joint covariance matrix of the query rows.</returns>
    /// <exception cref="System.InvalidOperationException">The training covariance has not been prepared by CacheMatrix.</exception>
    internal (double[] Mean, double[,] Cov) PosteriorJoint(double[,] x)
    {
        if (_covYYChol is null)
            throw new InvalidOperationException("Call CacheMatrix before PosteriorJoint.");

        int b = x.GetLength(0);
        double[,] covFxFX = Kernel(x, _xAll);       // (B, N_all)
        double[,] cov = Kernel(x, x); // Each prior entry is read once, then replaced by its posterior.

        var mean = new double[b];
        for (int i = 0; i < b; i++)
        {
            double s = 0.0;
            for (int j = 0; j < _nAll; j++)
                s += covFxFX[i, j] * _covYYInvY[j];
            mean[i] = s;
        }

        // V = cov_fx_fX @ C⁻¹  (X (L Lᵀ) = cov_fx_fX).
        double[,] v = SolveCholesky(_covYYChol, covFxFX, left: false);   // (B, N_all)
        // Rounding can make opposite entries different. Compute both triangles.
        LinAlg.SubtractRowProducts(cov, v, covFxFX);
        for (int a = 0; a < b; a++)
            cov[a, a] = Math.Max(0.0, cov[a, a]);
        return (mean, cov);
    }

    /// <summary>
    ///     The posterior mean and variance at a single query point <paramref name="x" /> together with
    ///     their gradients w.r.t. <paramref name="x" /> — the analytic replacement for autograd through
    ///     <c>posterior</c>, used by the acquisition-function gradient (Phase 3.2 part 3b). With
    ///     <c>k_j = kernel_scale·M(S_j)</c>, <c>V = C⁻¹kᵀ</c>: <c>mean = k·C⁻¹y</c>,
    ///     <c>var = kernel_scale − k·V</c> (clamped at 0), and for a continuous dimension <c>d</c>
    ///     (<c>∂k_j/∂x_d = kernel_scale·M'(S_j)·w_d·2(x_d − X_{j,d})</c>):
    ///     <c>∂mean/∂x_d = Σ_j ∂k_j/∂x_d·C⁻¹y_j</c> and <c>∂var/∂x_d = −2·Σ_j ∂k_j/∂x_d·V_j</c>. The
    ///     categorical (Hamming) dimensions have zero derivative, and where the variance is clamped the
    ///     variance gradient is 0 (torch's <c>clamp_min_</c> backward) — matching autograd, including the
    ///     NaNs Optuna itself produces where the posterior collapses.
    /// </summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <returns>The posterior mean, variance, their coordinate derivatives, and whether numerical variance clamping occurred.</returns>
    /// <exception cref="System.InvalidOperationException">The training covariance has not been prepared by CacheMatrix.</exception>
    internal (double Mean, double Var, double[] DMean, double[] DVar, bool VarClamped) PosteriorWithGrad(double[] x)
    {
        if (_covYYChol is null)
            throw new InvalidOperationException("Call CacheMatrix before PosteriorWithGrad.");

        double[] w = InverseSquaredLengthscales;
        double scale = KernelScale;
        // One scratch region per evaluation. The acquisition function retains
        // only the two derivative arrays, never these kernel and solve vectors.
        int size = checked(3 * _nAll);
        Span<double> scratch = size <= 512 ? stackalloc double[size] : new double[size];
        var k = scratch.Slice(0, _nAll);
        var mp = scratch.Slice(_nAll, _nAll);
        var v = scratch.Slice(2 * _nAll);
        for (int j = 0; j < _nAll; j++)
        {
            double s = 0.0;
            for (int d = 0; d < _nParams; d++)
            {
                double diff = x[d] - _xAll[j, d];
                double sq = diff * diff;
                if (_isCategorical[d])
                    sq = sq > 0.0 ? 1.0 : 0.0;
                s += sq * w[d];
            }
            (double value, double deriv) = Matern52(s);
            v[j] = k[j] = scale * value;
            mp[j] = deriv;
        }

        // V = C⁻¹ kᵀ via inv(Lᵀ)·inv(L)·k. The Lᵀ solve reads L transposed in place, the same operations as solving with
        // a materialized Lᵀ, without an n × n allocation per point (plan 15).
        LinAlg.SolveTriangularInPlace(_covYYChol, v, upper: false);
        LinAlg.SolveTriangularInPlace(_covYYChol, v, upper: false, transposeA: true);

        // mean = k·C⁻¹y and the variance's k·V, each a sequential sum in j order, run side by side (2026-12-07 perf pass):
        // the mean reads only k, so computing it after the solves changes nothing, and two independent chains hide the
        // latency one chain waits on.
        double mean = 0.0;
        double rawVar = scale;
        for (int j = 0; j < _nAll; j++)
        {
            double kj = k[j];
            mean += kj * _covYYInvY[j];
            rawVar -= kj * v[j];
        }
        bool clamped = rawVar < 0.0;
        double variance = clamped ? 0.0 : rawVar;

        var dMean = new double[_nParams];
        var dVar = new double[_nParams];
        // The continuous dimensions two at a time: four independent chains (each dimension's ∂mean and ∂var sums, in j
        // order as before). The categorical (Hamming) dimensions keep their zero derivative.
        int d0 = NextContinuousDimension(-1);
        while (d0 >= 0)
        {
            int d1 = NextContinuousDimension(d0);
            if (d1 < 0)
            {
                (dMean[d0], dVar[d0]) = PosteriorGradientDimension(x, d0, scale, w, mp, v, clamped);
                break;
            }

            double dm0 = 0.0, dv0 = 0.0, dm1 = 0.0, dv1 = 0.0;
            double w0 = w[d0], w1 = w[d1], x0 = x[d0], x1 = x[d1];
            for (int j = 0; j < _nAll; j++)
            {
                // scale * mp[j] is the first product of both dimensions' dkj = scale * mp[j] * w[d] * 2.0 * (x[d] - X[j, d]),
                // evaluated left to right; computing it once gives both the same value.
                double scaledDeriv = scale * mp[j];
                double dk0 = scaledDeriv * w0 * 2.0 * (x0 - _xAll[j, d0]);
                double dk1 = scaledDeriv * w1 * 2.0 * (x1 - _xAll[j, d1]);
                double c = _covYYInvY[j];
                double vj = v[j];
                dm0 += dk0 * c;
                dv0 += dk0 * vj;
                dm1 += dk1 * c;
                dv1 += dk1 * vj;
            }
            dMean[d0] = dm0;
            dVar[d0] = clamped ? 0.0 : -2.0 * dv0;
            dMean[d1] = dm1;
            dVar[d1] = clamped ? 0.0 : -2.0 * dv1;
            d0 = NextContinuousDimension(d1);
        }
        return (mean, variance, dMean, dVar, clamped);
    }

    /// <summary>The first continuous (non-categorical) dimension after <paramref name="after" />, or -1.</summary>
    /// <param name="after">The dimension to search after; -1 to search from the start.</param>
    /// <returns>The dimension's index, or -1 when every later dimension is categorical.</returns>
    private int NextContinuousDimension(int after)
    {
        for (int d = after + 1; d < _nParams; d++)
            if (!_isCategorical[d])
                return d;
        return -1;
    }

    /// <summary>
    ///     One continuous dimension's posterior mean and variance derivatives, as <see cref="PosteriorWithGrad" />
    ///     computes them for a dimension left without a partner: <c>∂mean/∂x_d = Σ_j ∂k_j/∂x_d·C⁻¹y_j</c> and
    ///     <c>∂var/∂x_d = −2·Σ_j ∂k_j/∂x_d·V_j</c> (0 where the variance is clamped), both sums in j order.
    /// </summary>
    /// <param name="x">The query point.</param>
    /// <param name="d">The continuous dimension.</param>
    /// <param name="scale">The kernel scale.</param>
    /// <param name="w">The inverse squared length scales.</param>
    /// <param name="mp">The Matérn derivatives M'(S_j) at the query point.</param>
    /// <param name="v">V = C⁻¹kᵀ.</param>
    /// <param name="clamped">Whether the variance was clamped at 0.</param>
    /// <returns>The two derivatives.</returns>
    private (double DMean, double DVar) PosteriorGradientDimension(
        double[] x, int d, double scale, double[] w, ReadOnlySpan<double> mp, ReadOnlySpan<double> v, bool clamped)
    {
        double dm = 0.0;
        double dv = 0.0;
        for (int j = 0; j < _nAll; j++)
        {
            double dkj = scale * mp[j] * w[d] * 2.0 * (x[d] - _xAll[j, d]);
            dm += dkj * _covYYInvY[j];
            dv += dkj * v[j];
        }
        return (dm, clamped ? 0.0 : -2.0 * dv);
    }

    /// <summary>
    ///     <c>marginal_log_likelihood()</c> (constant omitted): <c>-½·logdet(C) - ½·yᵀC⁻¹y</c> with
    ///     <c>C = K + noise_var·I</c>, exploiting the Cholesky factor <c>C = L·Lᵀ</c>:
    ///     <c>logdet_part = -Σ log(diag L)</c> and <c>quad_part = -½·‖L⁻¹y‖²</c>.
    /// </summary>
    /// <returns>The Gaussian marginal log likelihood at the current kernel parameters.</returns>
    /// <exception cref="NumSharp.LinAlgError">The covariance matrix is not numerically positive definite and cannot be Cholesky-factored.</exception>
    internal double MarginalLogLikelihood()
    {
        double[,] c = Kernel();
        for (int i = 0; i < _n; i++)
            c[i, i] += NoiseVar;
        double[,] l = LinAlg.Cholesky(c);

        double logdetPart = 0.0;
        for (int i = 0; i < _n; i++)
            logdetPart -= Math.Log(l[i, i]);

        double[] invLy = LinAlg.SolveTriangular(l, _yTrain, upper: false);
        for (int i = 0; i < _n; i++)
            invLy[i] *= invLy[i];
        double quadPart = -0.5 * MathUtil.PairwiseSum(invLy);
        return logdetPart + quadPart;
    }

    /// <summary>
    ///     The fit objective <c>loss(raw_params) = -MLL - log_prior</c> and its gradient w.r.t. the
    ///     raw (log-transformed) parameters — the analytic replacement for Optuna's
    ///     <c>loss_func</c> (autograd) inside <c>_fit_kernel_params</c>. This sets the three
    ///     hyperparameters from <paramref name="rawParams" /> (as the fit loop does on every
    ///     evaluation): <c>w = exp(raw[:n])</c>, <c>s = exp(raw[n])</c>, and, unless
    ///     <paramref name="deterministicObjective" />, <c>ν = exp(raw[n+1]) + minimum_noise</c>
    ///     (else <c>ν = minimum_noise</c>, and the noise gradient is exactly 0).
    /// </summary>
    /// <param name="rawParams">The unconstrained kernel-optimization coordinates whose value and gradient are evaluated.</param>
    /// <param name="minimumNoise">The positive floor on observation noise used when fitting the GP.</param>
    /// <param name="deterministicObjective">Whether the objective is treated as noiseless apart from the minimum variance floor.</param>
    /// <returns>The negative marginal log likelihood plus prior penalty and its gradient in raw parameter coordinates.</returns>
    internal (double Loss, double[] Grad) LossAndGrad(
        double[] rawParams, double minimumNoise, bool deterministicObjective)
    {
        int n = _nParams;
        var w = new double[n];
        for (int d = 0; d < n; d++)
            w[d] = Math.Exp(rawParams[d]);
        double s = Math.Exp(rawParams[n]);
        double nv = deterministicObjective ? minimumNoise : Math.Exp(rawParams[n + 1]) + minimumNoise;

        InverseSquaredLengthscales = w;
        KernelScale = s;
        NoiseVar = nv;

        // ---- forward: S, M(S), M'(S), K, C = K + ν·I, Cholesky ----
        // The n × n scratch below lives on the regressor across the fit's evaluations (plan 15): every element is
        // rewritten before it is read on each call, so a reused buffer holds what a fresh one would.
        _fitScratch ??= new FitScratch(_n);
        double[,] sq = SquaredDistance(_fitScratch.Distance);
        double[,] k0 = _fitScratch.K0;   // M(S)
        double[,] mp = _fitScratch.Mp;   // M'(S)
        double[,] c = _fitScratch.C;     // C = s·M(S) + ν·I
        // S is symmetric to the bit (SquaredDistance), so M(S), M'(S) and C are: each pair's Matérn value is taken once,
        // on j >= i, and written to both entries (2026-12-07 perf pass: half the exp and sqrt calls of every evaluation).
        // Off the diagonal both entries hold s * value + 0.0, the same expression the full loop evaluated twice.
        // Since the 2026-12-08 perf pass a row's pairs run a vector at a time where the hardware has vectors: the vector
        // Matern52 gives every lane the scalar value and derivative bits, C's lanes are s * value plus ν on the diagonal
        // lane (the first lane of the row's first vector) and 0.0 elsewhere, the scalar expression lane-wise, and each lane
        // is written to its mirrored entry too. The pairs after a row's last whole vector take the scalar loop.
        int lanes = System.Numerics.Vector<double>.Count;
        bool vectorPairs = System.Numerics.Vector.IsHardwareAccelerated;
        var scaleVector = new System.Numerics.Vector<double>(s);
        System.Numerics.Vector<double> diagonalAddend = FirstLaneOnly(nv);
        for (int i = 0; i < _n; i++)
        {
            int j = i;
            if (vectorPairs)
            {
                for (; j <= _n - lanes; j += lanes)
                {
                    (System.Numerics.Vector<double> value, System.Numerics.Vector<double> deriv) =
                        Matern52(System.Numerics.Vector.LoadUnsafe(ref sq[i, j]));
                    System.Numerics.Vector<double> cij =
                        scaleVector * value + (j == i ? diagonalAddend : System.Numerics.Vector<double>.Zero);
                    System.Numerics.Vector.StoreUnsafe(value, ref k0[i, j]);
                    System.Numerics.Vector.StoreUnsafe(deriv, ref mp[i, j]);
                    System.Numerics.Vector.StoreUnsafe(cij, ref c[i, j]);
                    for (int lane = 0; lane < lanes; lane++)
                    {
                        int jl = j + lane;
                        if (jl == i)
                            continue;   // the diagonal entry is its own mirror
                        k0[jl, i] = value[lane];
                        mp[jl, i] = deriv[lane];
                        c[jl, i] = cij[lane];
                    }
                }
            }
            for (; j < _n; j++)
            {
                (double value, double deriv) = Matern52(sq[i, j]);
                double cij = s * value + (i == j ? nv : 0.0);
                k0[i, j] = value;
                mp[i, j] = deriv;
                c[i, j] = cij;
                if (j != i)
                {
                    k0[j, i] = value;
                    mp[j, i] = deriv;
                    c[j, i] = cij;
                }
            }
        }

        // All distances have been consumed. Reuse that matrix for L, then C's for its inverse.
        double[,] l = _fitScratch.Views?.Factor(sq) ?? LinAlg.Cholesky(c, sq);
        double logdetPart = 0.0;
        for (int i = 0; i < _n; i++)
            logdetPart -= Math.Log(l[i, i]);
        double[] invLy = _fitScratch.Solved;
        _yTrain.CopyTo(invLy, 0);
        LinAlg.SolveTriangularInPlace(l, invLy, upper: false);
        for (int i = 0; i < _n; i++)
            invLy[i] *= invLy[i];
        double mll = logdetPart - 0.5 * MathUtil.PairwiseSum(invLy);
        double logPrior = Prior.DefaultLogPrior(this);
        double loss = -mll - logPrior;

        // ---- backward: C⁻¹ = L⁻ᵀL⁻¹, α = C⁻¹y, G = ½(ααᵀ - C⁻¹) ----
        // C⁻¹ = L⁻ᵀL⁻¹ is the solve with L, then Lᵀ, of the identity, the two triangular solves this used to spell out,
        // fused on one block (plan 15). Since the 2026-12-07 perf pass CholeskyInverse runs them without an identity
        // matrix and without the first sweep's arithmetic on L⁻¹'s structural zeros, bit for bit the same solve.
        double[,] cInv = LinAlg.CholeskyInverse(l, c);   // L⁻ᵀL⁻¹ = C⁻¹
        double[] alpha = _fitScratch.Views?.MultiplyTargets() ?? LinAlg.Dot(cInv, _yTrain);

        // ∂MLL/∂ν = ½(α·α - tr(C⁻¹))
        double[] alphaSq = invLy; // The quadratic form has already been reduced.
        double traceCInv = 0.0;
        for (int i = 0; i < _n; i++)
        {
            alphaSq[i] = alpha[i] * alpha[i];
            traceCInv += cInv[i, i];
        }
        double dmllDNoise = 0.5 * (MathUtil.PairwiseSum(alphaSq) - traceCInv);

        // G = ½(ααᵀ - C⁻¹); ∂MLL/∂s = Σ G⊙M(S); P = G⊙M'(S); ∂MLL/∂w[d] = s·Σ P⊙D[:,:,d]
        double[] products = _fitScratch.Products;
        FillGradientMatrices(alpha, cInv, k0, mp, products);
        double dmllDScale = MathUtil.PairwiseSum(products);

        // Each derivative has been replaced by its product with G. The flattened
        // scale terms are also dead after the sum, so each plane can reuse their buffer.
        double[,] p = mp;
        // Store the unscaled derivatives in the destination until the chain rule below.
        var grad = new double[n + 2];
        double[] pd = products;
        for (int d = 0; d < n; d++)
        {
            // pd = P ⊙ squared_X_diff[:, :, d], row-major: elementwise products, the same bits in any lane order.
            MultiplyPlane(p, d, pd);
            grad[d] = s * MathUtil.PairwiseSum(pd);
        }

        // ---- chain to raw params and add the analytic prior gradient ----
        //   d(log_prior)/d(raw_w[d]) = (0.1/w²-0.1)·w = 0.1/w - 0.1·w
        //   d(log_prior)/d(raw_s)    = (1/s-1)·s      = 1 - s
        //   d(log_prior)/d(raw_ν)    = (0.1/ν-30)·(ν - minimum_noise)
        for (int d = 0; d < n; d++)
            grad[d] = -(grad[d] * w[d]) - (0.1 / w[d] - 0.1 * w[d]);
        grad[n] = -(dmllDScale * s) - (1.0 - s);
        grad[n + 1] = deterministicObjective
            ? 0.0
            : -(dmllDNoise * (nv - minimumNoise)) - ((0.1 / nv - 30.0) * (nv - minimumNoise));

        return (loss, grad);
    }

    /// <summary>
    ///     <c>G = ½(ααᵀ - C⁻¹)</c>, <c>G ⊙ M(S)</c> (row-major, for its pairwise sum) and <c>P = G ⊙ M'(S)</c>, element by
    ///     element as <see cref="LossAndGrad" /> computed them inline.
    /// </summary>
    /// <param name="alpha">α = C⁻¹y.</param>
    /// <param name="cInv">C⁻¹, n × n.</param>
    /// <param name="k0">M(S), n × n.</param>
    /// <param name="mp">M'(S) on input, G ⊙ M'(S) on return.</param>
    /// <param name="gK0">Receives G ⊙ M(S) flattened row-major, n² values.</param>
    /// <remarks>
    ///     Every element is <c>gij = 0.5 * (alpha[i] * alpha[j] - cInv[i, j])</c>, then <c>gij * k0[i, j]</c> and
    ///     <c>gij * mp[i, j]</c>: no element reads another, so the vector path (one lane per <c>j</c>, lane-wise IEEE
    ///     operations, no fused multiply-add) writes the scalar bits (2026-12-07 perf pass); the columns after the last whole
    ///     vector take the scalar path.
    /// </remarks>
    private void FillGradientMatrices(
        double[] alpha, double[,] cInv, double[,] k0, double[,] mp, double[] gK0)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        for (int i = 0; i < _n; i++)
        {
            double alphaI = alpha[i];
            int j = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && _n >= lanes)
            {
                // Vector path: whole vectors of j; the rows of the n × n matrices are contiguous.
                var half = new System.Numerics.Vector<double>(0.5);
                var ai = new System.Numerics.Vector<double>(alphaI);
                ref double alpha0 = ref alpha[0];
                ref double cInvRow = ref cInv[i, 0];
                ref double k0Row = ref k0[i, 0];
                ref double mpRow = ref mp[i, 0];
                ref double gK0Row = ref gK0[i * _n];
                for (; j <= _n - lanes; j += lanes)
                {
                    var gij = half * (ai * System.Numerics.Vector.LoadUnsafe(ref alpha0, (nuint)j)
                                      - System.Numerics.Vector.LoadUnsafe(ref cInvRow, (nuint)j));
                    System.Numerics.Vector.StoreUnsafe(gij * System.Numerics.Vector.LoadUnsafe(ref k0Row, (nuint)j), ref gK0Row, (nuint)j);
                    System.Numerics.Vector.StoreUnsafe(gij * System.Numerics.Vector.LoadUnsafe(ref mpRow, (nuint)j), ref mpRow, (nuint)j);
                }
            }
            // Scalar path: the columns after the last whole vector, or the whole row.
            for (; j < _n; j++)
            {
                double gij = 0.5 * (alphaI * alpha[j] - cInv[i, j]);
                gK0[i * _n + j] = gij * k0[i, j];
                mp[i, j] = gij * mp[i, j];
            }
        }
    }

    /// <summary>
    ///     <c>pd = P ⊙ squared_X_diff[:, :, d]</c>, flattened row-major: <c>pd[i * n + j] = P[i, j] * plane_d[i, j]</c>.
    /// </summary>
    /// <param name="p">P, n × n.</param>
    /// <param name="d">The dimension whose distance plane multiplies P.</param>
    /// <param name="pd">Receives the n² products.</param>
    /// <remarks>
    ///     Independent elementwise products in the same operand order, so the vector path (2026-12-07 perf pass) writes the
    ///     scalar bits; the elements after the last whole vector take the scalar path.
    /// </remarks>
    private void MultiplyPlane(double[,] p, int d, double[] pd)
    {
        int nn = _n * _n;
        int planeStart = d * nn;
        double[] planeValues = SquaredXDiffPlanes;
        int k = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && nn >= System.Numerics.Vector<double>.Count)
        {
            // Vector path: P is one contiguous row-major block, as is the plane.
            int lanes = System.Numerics.Vector<double>.Count;
            ref double p0 = ref p[0, 0];
            ref double plane = ref planeValues[planeStart];
            ref double out0 = ref pd[0];
            for (; k <= nn - lanes; k += lanes)
                System.Numerics.Vector.StoreUnsafe(
                    System.Numerics.Vector.LoadUnsafe(ref p0, (nuint)k) * System.Numerics.Vector.LoadUnsafe(ref plane, (nuint)k),
                    ref out0, (nuint)k);
        }
        // Scalar path: the elements after the last whole vector, or all of them.
        for (; k < nn; k++)
            pd[k] = p[k / _n, k % _n] * planeValues[planeStart + k];
    }

    /// <summary>
    ///     <see cref="LossAndGrad" />'s n × n scratch, created on its first call and reused by every later one (plan 15).
    /// </summary>
    /// <remarks>
    ///     A fit evaluates the loss dozens of times, and each evaluation used to allocate nine n × n arrays: from 104
    ///     training points on, each is a large-object-heap allocation, which is collected only with generation 2. Reuse is
    ///     safe because one regressor's fit evaluates its loss on one thread, one call at a time (each fit, TuRBO's
    ///     included, runs on a regressor of its own), and every call rewrites each buffer before reading it.
    /// </remarks>
    private FitScratch? _fitScratch;

    /// <summary>
    ///     Drops <see cref="LossAndGrad" />'s n × n scratch once a fit has finished evaluating the loss, so a regressor
    ///     kept for its posterior (or as the next fit's warm start) does not keep the five fit buffers alive.
    /// </summary>
    /// <remarks>A later <see cref="LossAndGrad" /> call simply allocates the scratch again.</remarks>
    internal void ReleaseFitScratch() => _fitScratch = null;

    /// <summary>The n × n buffers <see cref="LossAndGrad" /> reuses across one fit's evaluations.</summary>
    private sealed class FitScratch
    {
        /// <summary>The weighted squared distances S.</summary>
        internal readonly double[,] Distance;

        /// <summary>The Matérn 5/2 values M(S).</summary>
        internal readonly double[,] K0;

        /// <summary>The Matérn 5/2 derivatives M'(S).</summary>
        internal readonly double[,] Mp;

        /// <summary>The covariance C = s·M(S) + ν·I.</summary>
        internal readonly double[,] C;
        internal readonly double[] Solved;
        [NumSharp.NDBorrowed] // FitInner owns and disposes the views.
        internal LinAlg.CovarianceViews? Views;

        /// <summary>Successive row-major reductions of G ⊙ M(S), then P ⊙ D[:, :, d].</summary>
        internal readonly double[] Products;

        /// <summary>Allocates the buffers for <paramref name="n" /> training points.</summary>
        /// <param name="n">The number of training points.</param>
        internal FitScratch(int n)
        {
            Distance = new double[n, n];
            K0 = new double[n, n];
            Mp = new double[n, n];
            C = new double[n, n];
            Solved = new double[n];
            Products = new double[n * n];
        }
    }

    private double[,]? _covYYChol;
    private double[] _covYYInvY = Array.Empty<double>();

    /// <summary>
    ///     <c>_cache_matrix()</c> — factor <c>C = K + noise_var·I = L·Lᵀ</c> once and precompute
    ///     <c>C⁻¹y</c>, the quantities the posterior (acquisition functions, Phase 3.2 part 3) needs.
    /// </summary>
    /// <exception cref="NumSharp.LinAlgError">The covariance matrix is not numerically positive definite and cannot be Cholesky-factored.</exception>
    internal void CacheMatrix()
    {
        double[,] c = Kernel();
        for (int i = 0; i < _n; i++)
            c[i, i] += NoiseVar;
        _covYYChol = LinAlg.Cholesky(c);
        // C⁻¹y = L⁻ᵀ(L⁻¹y); the Lᵀ solve reads L transposed in place (plan 15), the same operations as before.
        _covYYInvY = SolveCholesky(_covYYChol, _yTrain);
    }

    /// <summary>
    ///     <c>append_running_data(X_running, y_running)</c> — the Kriging-Believer step. Extend the cached
    ///     covariance factorization with the running trials' points (using the posterior mean as their
    ///     fantasy objective values), so subsequent <see cref="Posterior" /> / <see cref="PosteriorWithGrad" />
    ///     calls condition on the running trials. The completed-only <c>kernel()</c>/fit state is left
    ///     untouched (only the "all" set and the covariance grow); <b>must be called once</b>, after
    ///     <see cref="CacheMatrix" />. Mirrors Optuna's <c>GPRegressor.append_running_data</c>.
    /// </summary>
    /// <param name="xRunning">The normalized input rows of pending trials.</param>
    /// <param name="yRunning">The values assigned to the pending trials, in matching row order.</param>
    /// <exception cref="System.InvalidOperationException">The training covariance has not been prepared by CacheMatrix.</exception>
    /// <exception cref="NumSharp.LinAlgError">The covariance matrix is not numerically positive definite and cannot be Cholesky-factored.</exception>
    internal void AppendRunningData(double[,] xRunning, double[] yRunning)
    {
        if (_covYYChol is null)
            throw new InvalidOperationException("Call CacheMatrix before AppendRunningData.");

        int r = xRunning.GetLength(0);
        double[,] kernelRunningTrain = Kernel(xRunning, _xTrain);        // (r, N)
        double[,] kernelRunningRunning = Kernel(xRunning, xRunning);     // (r, r)
        for (int i = 0; i < r; i++)
            kernelRunningRunning[i, i] += NoiseVar;

        // _X_all = cat(X_train, X_running); _y_all = cat(y_train, y_running).
        var xAll = new double[_n + r, _nParams];
        for (int i = 0; i < _n; i++)
            for (int d = 0; d < _nParams; d++)
                xAll[i, d] = _xTrain[i, d];
        for (int i = 0; i < r; i++)
            for (int d = 0; d < _nParams; d++)
                xAll[_n + i, d] = xRunning[i, d];
        var yAll = new double[_n + r];
        Array.Copy(_yTrain, yAll, _n);
        Array.Copy(yRunning, 0, yAll, _n, r);

        _covYYChol = ExtendCholesky(_covYYChol, kernelRunningTrain, kernelRunningRunning);
        _covYYInvY = SolveCholesky(_covYYChol, yAll);
        _xAll = xAll;
        _yAll = yAll;
        _nAll = _n + r;
    }

    /// <summary>The cached lower Cholesky factor <c>L</c> of <c>C = K + noise_var·I</c> (<see cref="OptunaSharp.Gp.ConditionalGPRegressor" /> conditions on it).</summary>
    /// <exception cref="System.InvalidOperationException">The training covariance has not been prepared by CacheMatrix.</exception>
    internal double[,] CovYYChol => _covYYChol ?? throw new InvalidOperationException("Call CacheMatrix first.");

    /// <summary><c>kernel(X1)</c> — the cross kernel <c>kernel(X1, X_train)</c> against the completed-trial inputs.</summary>
    /// <param name="x1">The first matrix of normalized input rows.</param>
    /// <returns>The covariance between each query row and each training row.</returns>
    internal double[,] KernelToTrain(double[,] x1) => Kernel(x1, _xTrain);

    /// <summary>
    ///     The kernel row <c>k[j] = kernel(x, others[j])</c> at a single query point <paramref name="x" />
    ///     together with its gradient <c>dk[j,d] = ∂k[j]/∂x_d</c> — the cross-kernel building block the
    ///     <see cref="OptunaSharp.Gp.ConditionalGPRegressor" /> gradient chains through (<c>∂k/∂x_d =
    ///     kernel_scale·M'(S)·w_d·2(x_d − others[j,d])</c>; categorical/Hamming dims have zero derivative).
    /// </summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <param name="others">The input rows against which the query kernel row is computed.</param>
    /// <returns>The query-to-input covariance row and its normalized-coordinate derivatives.</returns>
    internal (double[] K, double[,] Dk) KernelRowWithGrad(double[] x, double[,] others)
    {
        int m = others.GetLength(0);
        double[] w = InverseSquaredLengthscales;
        double scale = KernelScale;
        var k = new double[m];
        var dk = new double[m, _nParams];
        for (int j = 0; j < m; j++)
        {
            double s = 0.0;
            for (int d = 0; d < _nParams; d++)
            {
                double diff = x[d] - others[j, d];
                double sq = diff * diff;
                if (_isCategorical[d])
                    sq = sq > 0.0 ? 1.0 : 0.0;
                s += sq * w[d];
            }
            (double value, double deriv) = Matern52(s);
            k[j] = scale * value;
            for (int d = 0; d < _nParams; d++)
                dk[j, d] = _isCategorical[d] ? 0.0 : scale * deriv * w[d] * 2.0 * (x[d] - others[j, d]);
        }
        return (k, dk);
    }

    /// <summary><c>kernel(x, X_train)</c> row and its x-gradient — <see cref="KernelRowWithGrad" /> against the completed-trial inputs.</summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <returns>The query-to-training covariance row and its normalized-coordinate derivatives.</returns>
    internal (double[] K, double[,] Dk) KernelRowToTrainWithGrad(double[] x) => KernelRowWithGrad(x, _xTrain);

    /// <summary>
    ///     <c>_solve_cholesky(L, B, left)</c> — solve <c>(L Lᵀ) X = B</c> (<paramref name="left" />
    ///     <c>true</c>) or <c>X (L Lᵀ) = B</c> (<c>false</c>) via two triangular solves, where
    ///     <c>C = L Lᵀ</c>.
    /// </summary>
    /// <param name="l">The lower-triangular Cholesky factor of the positive-definite coefficient matrix.</param>
    /// <param name="b">The vector or matrix right-hand side aligned with the Cholesky factor.</param>
    /// <param name="left">True solves with the coefficient matrix on the left; false solves with it on the right.</param>
    /// <returns>The solution obtained by applying the two triangular factors of the covariance matrix.</returns>
    internal static double[,] SolveCholesky(double[,] l, double[,] b, bool left = true)
    {
        if (left)
        {
            // L (Lᵀ X) = B, then Lᵀ X = tmp: both triangular solves fused on one block (plan 15).
            return LinAlg.CholeskySolve(l, b, left: true);
        }
        // (X L) Lᵀ = B, then X L = rt: both triangular solves fused on one block (plan 15).
        return LinAlg.CholeskySolve(l, b, left: false);
    }

    /// <summary><c>_solve_cholesky(L, b)</c> for a vector right-hand side (<c>left=True</c>): <c>C⁻¹b = L⁻ᵀ(L⁻¹b)</c>.</summary>
    /// <param name="l">The lower-triangular Cholesky factor of the positive-definite coefficient matrix.</param>
    /// <param name="b">The vector or matrix right-hand side aligned with the Cholesky factor.</param>
    /// <returns>The solution obtained by applying the two triangular factors of the covariance matrix.</returns>
    internal static double[] SolveCholesky(double[,] l, double[] b)
    {
        double[] invLb = LinAlg.SolveTriangular(l, b, upper: false);
        // Lᵀ read in place (plan 15): the operations of solving with a materialized Lᵀ, without the n × n copy.
        LinAlg.SolveTriangularInPlace(l, invLb, upper: false, transposeA: true);
        return invLb;
    }

    /// <summary>
    ///     <c>_extend_cholesky(L11, K21, K22)</c> — the Cholesky factor of the bordered matrix
    ///     <c>[[K11, K21ᵀ], [K21, K22]]</c> given <c>K11 = L11·L11ᵀ</c>:
    ///     <c>L = [[L11, 0], [L21, chol(K22 − L21·L21ᵀ)]]</c> with <c>L21ᵀ = L11⁻¹·K21ᵀ</c>.
    /// </summary>
    /// <param name="l11">The existing lower-triangular Cholesky factor for the first block.</param>
    /// <param name="k21">The covariance block between newly appended and existing observations.</param>
    /// <param name="k22">The lower-right covariance block for the new observations, including any required diagonal noise.</param>
    /// <returns>The lower-triangular Cholesky factor after appending the new covariance block.</returns>
    /// <exception cref="NumSharp.LinAlgError">The covariance matrix is not numerically positive definite and cannot be Cholesky-factored.</exception>
    internal static double[,] ExtendCholesky(double[,] l11, double[,] k21, double[,] k22)
    {
        int n1 = l11.GetLength(0);
        int n2 = k22.GetLength(0);
        double[,] l21T = LinAlg.SolveTriangular(l11, Transpose(k21), upper: false, left: true);  // L11 L21ᵀ = K21ᵀ  → (n1, n2)
        double[,] l21 = Transpose(l21T);                                                          // (n2, n1)
        double[,] l21l21T = LinAlg.Dot(l21, l21T);                                                // (n2, n2)
        var schur = new double[n2, n2];
        for (int i = 0; i < n2; i++)
            for (int j = 0; j < n2; j++)
                schur[i, j] = k22[i, j] - l21l21T[i, j];
        double[,] l22 = LinAlg.Cholesky(schur);

        var l = new double[n1 + n2, n1 + n2];
        for (int i = 0; i < n1; i++)
            for (int j = 0; j < n1; j++)
                l[i, j] = l11[i, j];
        for (int i = 0; i < n2; i++)
        {
            for (int j = 0; j < n1; j++)
                l[n1 + i, j] = l21[i, j];
            for (int j = 0; j < n2; j++)
                l[n1 + i, n1 + j] = l22[i, j];
        }
        return l;
    }

    /// <summary>
    ///     <c>_fit_kernel_params</c> — maximize the marginal log likelihood over the (log-transformed)
    ///     kernel hyperparameters with the ported <see cref="LBfgsB" /> (scipy's <c>l-bfgs-b</c>), then
    ///     set the fitted hyperparameters and cache the covariance. <paramref name="gtol" /> maps to
    ///     L-BFGS-B's <c>pgtol</c> exactly as <c>scipy.optimize.minimize(method="l-bfgs-b")</c> does
    ///     (the other options keep their defaults: <c>factr = 1e7</c>, <c>m = 10</c>). Throws when the
    ///     optimizer does not converge (Optuna's <c>RuntimeError("Optimization failed: ...")</c>).
    /// </summary>
    /// <param name="minimumNoise">The positive floor on observation noise used when fitting the GP.</param>
    /// <param name="deterministicObjective">Whether the objective is treated as noiseless apart from the minimum variance floor.</param>
    /// <param name="gtol">The gradient-norm tolerance used to stop the kernel-parameter optimizer.</param>
    /// <returns>A GP fitted from the supplied initial kernel parameters.</returns>
    /// <exception cref="System.InvalidOperationException">The numerical optimizer terminates without a successful kernel fit.</exception>
    private GPRegressor FitInner(double minimumNoise, bool deterministicObjective, double gtol)
    {
        int nParams = _nParams;
        var initial = new double[nParams + 2];
        for (int d = 0; d < nParams; d++)
            initial[d] = Math.Log(InverseSquaredLengthscales[d]);
        initial[nParams] = Math.Log(KernelScale);
        // 0.99 * minimum_noise is subtracted to keep the initial noise strictly above the floor.
        initial[nParams + 1] = Math.Log(NoiseVar - 0.99 * minimumNoise);

        LBfgsB.Result res;
        try
        {
            _fitScratch ??= new FitScratch(_n);
            using var views = new LinAlg.CovarianceViews(_fitScratch.C, _yTrain);
            _fitScratch.Views = views;
            res = LBfgsB.Minimize(
                rawParams => LossAndGrad(rawParams, minimumNoise, deterministicObjective),
                initial, bounds: null, m: 10, factr: 1e7, pgtol: gtol, maxfun: 15000, maxiter: 15000, maxls: 20);
        }
        finally
        {
            // The fitted regressor outlives its fit (posterior queries, the next trial's warm start), and nothing
            // after the fit evaluates the loss again: drop the n × n scratch now instead of keeping it alive with it.
            ReleaseFitScratch();
        }
        if (res.WarnFlag != 0)
        {
            // The regressor is discarded (fit_kernel_params retries from the defaults); its planes go back now.
            ReleaseSquaredXDiffPlanes();
            throw new InvalidOperationException("Optimization failed");
        }

        double[] xOpt = res.X;
        for (int d = 0; d < nParams; d++)
            InverseSquaredLengthscales[d] = Math.Exp(xOpt[d]);
        KernelScale = Math.Exp(xOpt[nParams]);
        NoiseVar = deterministicObjective ? minimumNoise : minimumNoise + Math.Exp(xOpt[nParams + 1]);
        CacheMatrix();
        // The fitted regressor serves posterior queries (the cross-kernel reads the rows, not the planes) and the next
        // trial's warm start (its parameters only): the planes go back to the pool, and a later Kernel() rebuilds them.
        ReleaseSquaredXDiffPlanes();
        return this;
    }

    /// <summary>
    ///     <c>fit_kernel_params</c> — the robust entry point: fit starting from
    ///     <paramref name="gprCache" /> (the previous trial's kernel parameters) and, if that fails,
    ///     retry from the all-ones default; if both fail, fall back to the default parameters and log
    ///     a warning (matching Optuna's <c>fit_kernel_params</c>). <paramref name="isCategorical" /> flags the
    ///     Hamming-distance dimensions; <paramref name="x" /> is the normalized training inputs and
    ///     <paramref name="y" /> the standardized objective.
    /// </summary>
    /// <param name="x">Normalized input coordinates in search-space order; rectangular matrices contain one point per row.</param>
    /// <param name="y">The second numerical input, aligned with the first input where both are sequences.</param>
    /// <param name="isCategorical">A flag per coordinate indicating that the kernel must use categorical equality instead of numerical distance.</param>
    /// <param name="minimumNoise">The positive floor on observation noise used when fitting the GP.</param>
    /// <param name="deterministicObjective">Whether the objective is treated as noiseless apart from the minimum variance floor.</param>
    /// <param name="gprCache">A previously fitted GP whose kernel parameters provide a warm start, or null for the default initialization.</param>
    /// <param name="gtol">The gradient-norm tolerance used to stop the kernel-parameter optimizer.</param>
    /// <returns>A fitted GP with cached training covariance factors.</returns>
    internal static GPRegressor FitKernelParams(
        double[,] x, double[] y, bool[] isCategorical,
        double minimumNoise, bool deterministicObjective,
        GPRegressor? gprCache = null, double gtol = 1e-2)
    {
        int dim = x.GetLength(1);
        GPRegressor Default() => new(isCategorical, x, y, Ones(dim), 1.0, 1.0);

        GPRegressor defaultCache = Default();
        gprCache ??= Default();

        // First try optimizing from the provided cache, then from the default parameters; if both
        // fail, fall back to the default parameters — Optuna's fit_kernel_params robustness retry.
        Exception? error = null;
        foreach (GPRegressor cache in new[] { gprCache, defaultCache })
        {
            try
            {
                return new GPRegressor(
                    isCategorical, x, y,
                    (double[])cache.InverseSquaredLengthscales.Clone(),
                    cache.KernelScale, cache.NoiseVar)
                    .FitInner(minimumNoise, deterministicObjective, gtol);
            }
            catch (Exception e) when (e is InvalidOperationException or NumSharp.LinAlgError)
            {
                // Optuna catches RuntimeError here, which covers both scipy's "Optimization failed"
                // (our InvalidOperationException from a nonzero L-BFGS-B warnflag) and torch's Cholesky
                // failure (our NumSharp.LinAlgError). Retry from the default kernel parameters next.
                error = e;
            }
        }

        _logger.Warning(
            $"The optimization of kernel parameters failed: \n{error?.Message}\n"
            + "The default initial kernel parameters will be used instead.");
        GPRegressor fallback = Default();
        fallback.CacheMatrix();
        return fallback;
    }

    /// <summary>Returns a new vector of the requested length filled with one.</summary>
    /// <param name="n">The number of elements or points to process.</param>
    /// <returns>A new vector of the requested length filled with one.</returns>
    private static double[] Ones(int n)
    {
        var a = new double[n];
        Array.Fill(a, 1.0);
        return a;
    }

    /// <summary>Returns a new matrix with rows and columns exchanged.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>A new matrix with rows and columns exchanged.</returns>
    private static double[,] Transpose(double[,] a)
    {
        int rows = a.GetLength(0), cols = a.GetLength(1);
        var t = new double[cols, rows];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                t[j, i] = a[i, j];
        return t;
    }
}
