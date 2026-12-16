using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.CmaEs;

/// <summary>
///     CatCMA with Margin (CatCMAwM): port of cmaes 0.13.1's <c>CatCMAwM</c> (<c>cmaes/_catcmawm.py</c>; Hamano,
///     Nomura, Saito, Uchida and Shirakawa, "CatCMA with Margin for Single- and Multi-Objective Mixed-Variable
///     Black-Box Optimization", arXiv:2504.07884). One joint search distribution over continuous, integer and
///     categorical variables: a multivariate Gaussian for the continuous and integer coordinates (integers are the
///     Gaussian's coordinates discretized through midpoint thresholds) and one categorical distribution per
///     categorical variable, updated together from the same ranking. This is what lets <see cref="CmaEsSampler" />
///     learn categorical parameters, which Optuna's own CMA-ES hands to its independent sampler.
/// </summary>
/// <remarks>
///     <para>
///         <b>Bit-exact to cmaes 0.13.1.</b> Every expression keeps numpy's evaluation order and reduction order: the
///         contiguous sums are numpy's pairwise sums (<see cref="MathUtil.PairwiseSum(double[])" />), reductions over a
///         strided axis are sequential, matrix products, 1-D dots and <c>eigh</c> go through NumSharp's OpenBLAS
///         (<see cref="LinAlg" />), and the margin correction's <c>norm.cdf</c> and <c>chi2.ppf(df=1)</c> are SciPy's own
///         cephes routines (<see cref="ScipyCephes" />). Scalar powers call <see cref="Math.Pow" /> where Python's
///         <c>**</c> calls the C runtime's <c>pow</c>, and array <c>** 2</c> is a product (numpy's square fast path).
///         <c>gen_catcmawm_oracle.py</c> records real runs; <c>CatCmaWmOracleTests</c> replays them.
///     </para>
///     <para>
///         <b>Footgun: the summed array's memory layout, not the expression's axis, decides pairwise or in order.</b>
///         The integer centering's bias sums a fancy-indexed copy, which numpy lays out in F order, so its columns
///         are contiguous and summed pairwise. With N_mi = 1, y_w's product and rank_mu's stack are contiguous along
///         the population and summed pairwise too. The two orders agree below 8 terms, so a mismatch hides until mu
///         reaches 8 (a population of 16 or more). The oracle's <c>one_float_popsize_32</c>,
///         <c>one_integer_popsize_24</c> and <c>integers_around_zero_popsize_40</c> cases hold those shapes. The bias
///         also needs terms of mixed binades: on a grid far from 0, a sum of a few is exact in any order.
///     </para>
///     <para>
///         <b>Two departures from the Python class, neither reachable from the sampler.</b> The integer space is
///         float64 (<c>z_space</c> rows of Python ints would make cmaes keep an int64 grid, whose pickle differs; the
///         sampler always passes floats, as the reference OptunaHub sampler does), and <c>should_stop</c> is not
///         ported (no sampler calls it).
///     </para>
///     <para>
///         <b>Footgun: the stored random state.</b> cmaes pickles CatCMAwM's whole <c>__dict__</c>, its
///         <c>RandomState</c> included, so the bytes depend on the generator's state; the sampler reseeds before every
///         ask, so the trials never do. Python tells a freshly built or freshly restored object, so every state it
///         stores holds the generator exactly as it was built: an object that has asked since must
///         <see cref="RewindRng" /> before it tells, or its pickle differs from Python's in the generator's bytes.
///     </para>
/// </remarks>
internal sealed partial class CatCmaWm
{
    /// <summary>One element object of the interquartile history: a numpy scalar's identity, for the pickle.</summary>
    /// <param name="Value">The scalar's value.</param>
    private sealed record IqValue(double Value)
    {
        /// <summary>Compares by reference, as Python's pickle memo does (two equal values can be two objects).</summary>
        /// <param name="other">The other box.</param>
        /// <returns>True only for the same object.</returns>
        public bool Equals(IqValue? other) => ReferenceEquals(this, other);

        /// <summary>The reference's hash, consistent with <see cref="Equals(IqValue?)" />.</summary>
        /// <returns>The identity hash.</returns>
        public override int GetHashCode() => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(this);
    }

    private const double Eps = 1e-8;
    private const double MeanMax = 1e32;
    private const double SigmaMax = 1e32;

    /// <summary>
    ///     One sampled solution: cmaes' <c>CatCMAwM.Solution</c>. <see cref="X" /> and <see cref="Z" /> are what the
    ///     objective evaluates (repaired continuous values and discretized integers), <see cref="C" /> the one-hot
    ///     categorical sample, and <see cref="VRaw" /> the raw Gaussian sample <see cref="Tell" /> updates from.
    /// </summary>
    /// <param name="X">The continuous values clipped to their bounds, or null without continuous variables.</param>
    /// <param name="Z">The integer values (grid points), or null without integer variables.</param>
    /// <param name="C">
    ///     The categorical sample as a one-hot (n_categorical × k_max) matrix, padding columns false; a row can be all
    ///     false when the cumulative probabilities round below the uniform draw (cmaes keeps that row, and the sampler
    ///     then reads choice 0, as <c>argmax</c> does). Null without categorical variables.
    /// </param>
    /// <param name="VRaw">The raw Gaussian sample (continuous then integer coordinates), or null without either.</param>
    internal sealed record Solution(double[]? X, double[]? Z, bool[,]? C, double[]? VRaw);

    // ---- dimensions and flags (Python: _Nco, _Nin, _Nca, _Nmi, _use_*) ----
    private readonly int _nco;
    private readonly int _nin;
    private readonly int _nca;
    private readonly int _nmi;
    private readonly bool _useContinuous;
    private readonly bool _useInteger;
    private readonly bool _useGaussian;
    private readonly bool _useCategorical;
    private readonly int[] _continuousIdx;
    private readonly int[] _discreteIdx;

    // ---- weights and learning rates ----
    private readonly int _popsize;
    private readonly int _mu;
    private readonly double _muEff;
    private readonly double _c1;
    private readonly double _cmu;
    private readonly double[] _weights;

    private int _g;
    private NumPyRandom _rng;

    /// <summary>
    ///     The generator's state when this object was built (after seeding) or restored: the state every pickle of the
    ///     reference flow holds, which <see cref="RewindRng" /> brings back. The key is a copy (<c>get_state</c> clones
    ///     it), so draws never reach it.
    /// </summary>
    private NativeRandomState _rngAtLoad;

    // ---- integer variables (present only with _useInteger) ----
    private readonly double[,] _zSpace = new double[0, 0];
    private readonly double[,] _zLim = new double[0, 0];
    private readonly double _alpha;
    private readonly double[] _pmut = Array.Empty<double>();
    private bool[] _intSucc = Array.Empty<bool>();

    // ---- the Gaussian (present only with _useGaussian) ----
    private readonly double[,]? _xSpace;
    private readonly double[] _mean = Array.Empty<double>();
    private double _sigma;
    private double[,] _c = new double[0, 0];
    private double[]? _d;
    private double[,]? _b;
    private readonly double _cm;
    private readonly double _cSigma;
    private readonly double _dSigma;
    private readonly double _cc;
    private readonly double _chiN;
    private double[] _pSigma = Array.Empty<double>();
    private double[] _pc = Array.Empty<double>();
    private readonly double[] _a = Array.Empty<double>();
    private readonly double _minEigenvalue;
    private readonly int _iqhistTerm;
    /// <summary>
    ///     The interquartile-range history (<c>_iqhist_values</c>), newest first, as boxes: Python's list holds numpy
    ///     scalar objects, and <c>insert(0, max(history))</c> inserts an element object a second time, which its pickle
    ///     writes as a memo reference; the boxes keep that identity through a pickle round trip.
    /// </summary>
    private readonly List<IqValue> _iqhistValues = new();
    private readonly double _tolx;
    private readonly double _tolxup;
    private readonly double _tolfun;
    private readonly double _tolconditioncov;
    private readonly int _funhistTerm;
    private readonly double[] _funhistValues = Array.Empty<double>();

    // ---- categorical variables (present only with _useCategorical) ----
    private readonly int[] _k = Array.Empty<int>();
    private readonly int _kmax;
    private readonly double[,] _q = new double[0, 0];
    private readonly double[] _qmin = Array.Empty<double>();
    private readonly long _paramSum;
    private readonly double _alphaSnr;
    private readonly double _deltaInit;
    private double _bigDelta;
    private readonly double _bigDeltaMax;
    private double _gamma;
    private double[] _s = Array.Empty<double>();
    private double _delta;
    private double _eps;

    // ---- Python scalar types the pickle must reproduce (a float or a numpy float64, per attribute) ----
    // Each starts as the Python float __init__ assigns and turns numpy once a tell computes it from numpy values.

    /// <summary>Whether <c>_sigma</c> is a numpy scalar (after the first Gaussian update, unless capped at 1e32).</summary>
    private bool _sigmaIsNumpy;

    /// <summary>Whether <c>_Delta</c> is a numpy scalar (after the first categorical update).</summary>
    private bool _bigDeltaIsNumpy;

    /// <summary>Whether <c>_delta</c> is a numpy scalar (from the second categorical update: it divides by the numpy Delta).</summary>
    private bool _deltaIsNumpy;

    /// <summary>Whether <c>_gamma</c> is a numpy scalar (after the first categorical update).</summary>
    private bool _gammaIsNumpy;

    /// <summary>Whether <c>_eps</c> is a numpy scalar (after the first categorical update).</summary>
    private bool _epsIsNumpy;

    /// <summary>
    ///     Builds the optimizer as cmaes' <c>CatCMAwM.__init__</c> does: the population and weights, then the integer
    ///     grids, the Gaussian and the categorical distributions, each only when its variables exist.
    /// </summary>
    /// <param name="xSpace">The continuous bounds, one <c>[low, high]</c> row per variable, or null for none.</param>
    /// <param name="zSpace">
    ///     The integer grids, one row of distinct values per variable (sorted here, padded with the row's largest
    ///     value to the longest row), or null for none.
    /// </param>
    /// <param name="cSpace">The number of categories of each categorical variable (each at least 2), or null for none.</param>
    /// <param name="populationSize">The population size; null takes <c>4 + floor(3 ln(N_mi + N_ca))</c>.</param>
    /// <param name="mean">The Gaussian's initial mean (continuous then integer coordinates); null takes the box's centre.</param>
    /// <param name="sigma">The initial step size; null takes 1.</param>
    /// <param name="cov">The initial covariance; null takes <c>diag((width / 6)²)</c> continuous and <c>(width / 5)²</c> integer.</param>
    /// <param name="catParam">The initial categorical probabilities (n_categorical × k_max, zero-padded); null takes uniform.</param>
    /// <param name="seed">The generator's seed; null seeds it from OS entropy, as <c>np.random.RandomState(None)</c>.</param>
    /// <exception cref="ValueError">
    ///     cmaes' validation messages: no variable at all, a non-positive population, an integer row shorter than two or
    ///     with duplicates, malformed continuous bounds, a mean, sigma or covariance of the wrong shape or sign, fewer
    ///     than two categories, or a malformed categorical parameter.
    /// </exception>
    /// <exception cref="InvalidOperationException">cmaes' internal assertions on the learning rates (not reachable with valid sizes).</exception>
    internal CatCmaWm(
        double[,]? xSpace = null,
        double[][]? zSpace = null,
        int[]? cSpace = null,
        int? populationSize = null,
        double[]? mean = null,
        double? sigma = null,
        double[,]? cov = null,
        double[,]? catParam = null,
        int? seed = null)
    {
        _nco = xSpace?.GetLength(0) ?? 0;
        _nin = zSpace?.Length ?? 0;
        _nca = cSpace?.Length ?? 0;
        _nmi = _nco + _nin;
        if (_nmi + _nca <= 0)
            throw new ValueError("The total number of dimensions must be positive.");

        _useContinuous = _nco > 0;
        _useInteger = _nin > 0;
        _useGaussian = _nmi > 0;
        _useCategorical = _nca > 0;
        _continuousIdx = Enumerable.Range(0, _nco).ToArray();
        _discreteIdx = Enumerable.Range(_nco, _nin).ToArray();

        int popsize = populationSize ?? 4 + (int)Math.Floor(3 * Math.Log(_nmi + _nca));
        if (popsize <= 0)
            throw new ValueError("population_size must be non-zero positive value.");
        _popsize = popsize;

        // --- CMA-ES weight (active covariance matrix adaptation) ---
        _mu = _popsize / 2;
        var weightsPrime = new double[_popsize];
        for (int i = 0; i < _popsize; i++)
            weightsPrime[i] = Math.Log((_popsize + 1) / 2.0) - Math.Log(i + 1);
        // (np.sum(w[:mu]) ** 2) / np.sum(w[:mu] ** 2): the slice sums are numpy's pairwise sums, the scalar ** 2 is
        // numpy's scalar power (C pow), the array ** 2 its square fast path (a product).
        _muEff = Math.Pow(MathUtil.PairwiseSum(weightsPrime, 0, _mu), 2)
                 / MathUtil.PairwiseSum(Squares(weightsPrime, 0, _mu), 0, _mu);
        int nMinus = _popsize - _mu;
        double muEffMinus = Math.Pow(MathUtil.PairwiseSum(weightsPrime, _mu, nMinus), 2)
                            / MathUtil.PairwiseSum(Squares(weightsPrime, _mu, nMinus), 0, nMinus);

        // learning rate for the rank-one update
        const double alphaCov = 2;
        _c1 = alphaCov / (Math.Pow(_nmi + 1.3, 2) + _muEff);
        // learning rate for the rank-μ update; Python's min() keeps its first argument unless the second is smaller.
        double cmuB = alphaCov * (_muEff - 2 + 1 / _muEff)
                      / ((double)((long)(_nmi + 2) * (_nmi + 2)) + alphaCov * _muEff / 2);
        double cmuA = 1 - _c1 - Eps;  // _EPS is for large popsize.
        _cmu = cmuB < cmuA ? cmuB : cmuA;
        if (!(_c1 <= 1 - _cmu))
            throw new InvalidOperationException("Invalid learning rate for the rank-one update.");
        if (!(_cmu <= 1 - _c1))
            throw new InvalidOperationException("Invalid learning rate for the rank-μ update.");

        double minAlpha = _nmi == 0
            ? 0.0
            : PyMin(PyMin(1 + _c1 / _cmu, 1 + (2 * muEffMinus) / (_muEff + 2)), (1 - _c1 - _cmu) / (_nmi * _cmu));

        // TODO (cmaes): Handle ranking ties when computing weights.
        double positiveSum = MathUtil.PairwiseSum(weightsPrime.Where(w => w > 0).ToArray());
        double negativeSum = MathUtil.PairwiseSum(weightsPrime.Where(w => w < 0).Select(w => Math.Abs(w)).ToArray());
        // np.where evaluates both scalars first: (1 / positive_sum) * w and (min_alpha / negative_sum) * w.
        double positiveScale = 1 / positiveSum;
        double negativeScale = minAlpha / negativeSum;
        _weights = new double[_popsize];
        for (int i = 0; i < _popsize; i++)
            _weights[i] = weightsPrime[i] >= 0 ? positiveScale * weightsPrime[i] : negativeScale * weightsPrime[i];

        _g = 0;
        _rng = np.random.RandomState();
        if (seed is not null) _rng.seed(seed.Value);
        _rngAtLoad = _rng.get_state();

        // --- initialization for each domain ---
        if (_useInteger)
        {
            (_zSpace, _zLim) = InitDiscretization(zSpace!);
            // margin value for integer variables
            _alpha = 1 - Math.Pow(0.73, 1.0 / (_nin + _nca));
            // mutation rates for integer variables: (0.5 - _EPS) * np.ones(Nin)
            _pmut = Enumerable.Repeat((0.5 - Eps) * 1.0, _nin).ToArray();
            // successful integer mutation
            _intSucc = new bool[_nin];
        }

        if (_useGaussian)
        {
            if (xSpace is not null)
            {
                for (int i = 0; i < _nco; i++)
                {
                    double lb = xSpace[i, 0], ub = xSpace[i, 1];
                    if (lb >= ub)
                        throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                            $"Lower bound must be less than upper bound at index {i}: {PythonRepr.Repr(lb)} >= {PythonRepr.Repr(ub)}"));
                }
                _xSpace = (double[,])xSpace.Clone();
            }

            // bounds for the mixed continuous and integer space
            var lowerG = new double[_nmi];
            var upperG = new double[_nmi];
            for (int i = 0; i < _nco; i++)
            {
                lowerG[i] = _xSpace![i, 0];
                upperG[i] = _xSpace[i, 1];
            }
            for (int i = 0; i < _nin; i++)
            {
                // np.min / np.max of each padded grid row: the row's smallest and largest value.
                lowerG[_nco + i] = _zSpace[i, 0];
                upperG[_nco + i] = _zSpace[i, _zSpace.GetLength(1) - 1];
            }

            if (mean is null)
            {
                // Set initial mean to the center of the search space
                _mean = new double[_nmi];
                for (int i = 0; i < _nmi; i++)
                {
                    bool lowFinite = lowerG[i] != double.NegativeInfinity, upFinite = upperG[i] != double.PositiveInfinity;
                    if (lowFinite && upFinite) _mean[i] = (lowerG[i] + upperG[i]) / 2;
                    else if (!lowFinite && upFinite) _mean[i] = upperG[i] - 1;
                    else if (lowFinite && !upFinite) _mean[i] = lowerG[i] + 1;
                }
            }
            else
            {
                if (mean.Length != _nmi)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"Invalid shape of mean: expected length {_nmi}, but got {mean.Length}."));
                _mean = (double[])mean.Clone();
            }
            if (!_mean.All(v => Math.Abs(v) < MeanMax))
                throw new InvalidOperationException(
                    $"Abs of all elements of mean vector must be less than {PythonRepr.Repr(MeanMax)}.");

            if (sigma is null)
                _sigma = 1.0;
            else
            {
                if (sigma.Value <= 0)
                    throw new ValueError("sigma must be non-zero positive value.");
                _sigma = sigma.Value;
            }

            if (cov is null)
            {
                // Set initial standard deviation to width / 6 (continuous), width / 5 (integer).
                _c = new double[_nmi, _nmi];
                for (int i = 0; i < _nmi; i++)
                {
                    double width = Math.Min(_mean[i] - lowerG[i], upperG[i] - _mean[i]);
                    // np.minimum propagates NaN; Math.Min does too.
                    width /= i < _nco ? 6 : 5;
                    _c[i, i] = double.IsFinite(width) ? width * width : 1.0;
                }
            }
            else
            {
                if (cov.GetLength(0) != _nmi || cov.GetLength(1) != _nmi)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"Invalid shape of covariance matrix: expected ({_nmi}, {_nmi}), but got ({cov.GetLength(0)}, {cov.GetLength(1)})."));
                _c = (double[,])cov.Clone();
            }
            _d = null;
            _b = null;

            // --- Other CMA-ES parameters ---
            _cm = 1.0;
            _cSigma = (_muEff + 2) / (_nmi + _muEff + 5);
            // max(0, sqrt(...) - 1): Python's max keeps 0 unless the second value is larger (NaN included).
            double dsTerm = Math.Sqrt((_muEff - 1) / (_nmi + 1)) - 1;
            _dSigma = 1 + 2 * (dsTerm > 0 ? dsTerm : 0.0) + _cSigma;
            if (!(_cSigma < 1))
                throw new InvalidOperationException("Invalid learning rate for cumulation for the step-size control.");
            _cc = (4 + _muEff / _nmi) / (_nmi + 4 + 2 * _muEff / _nmi);
            if (!(_cc <= 1))
                throw new InvalidOperationException("Invalid learning rate for cumulation for the rank-one update.");
            // E||N(0, I_Nmi)||; Nmi ** 2 is a Python int.
            _chiN = Math.Sqrt(_nmi) * (1.0 - (1.0 / (4.0 * _nmi)) + 1.0 / (21.0 * ((long)_nmi * _nmi)));

            _pSigma = new double[_nmi];
            _pc = new double[_nmi];
            _a = Enumerable.Repeat(1.0, _nmi).ToArray();
            _minEigenvalue = 1e-30;
            _iqhistTerm = 20 + (int)Math.Ceiling(3.0 * _nmi / _popsize);
            _tolx = 1e-12 * _sigma;
            _tolxup = 1e4;
            _tolfun = 1e-12;
            _tolconditioncov = 1e14;
            _funhistTerm = 10 + (int)Math.Ceiling(30.0 * _nmi / _popsize);
            // np.empty: Python leaves whatever memory held; zeros here (only the pickle can tell, see CmaPickle).
            _funhistValues = new double[_funhistTerm * 2];
        }

        if (_useCategorical)
        {
            _k = (int[])cSpace!.Clone();
            for (int i = 0; i < _nca; i++)
                if (_k[i] < 2)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"All elements of c_space must be >= 2. Found {_k[i]} at index {i}."));
            _kmax = _k.Max();
            if (catParam is null)
            {
                _q = new double[_nca, _kmax];
                for (int i = 0; i < _nca; i++)
                    for (int j = 0; j < _k[i]; j++)
                        _q[i, j] = 1.0 / _k[i];
            }
            else
            {
                _q = ValidateCatParam(catParam);
            }
            // margin value for categorical variables: a float over the int array K - 1.
            double qminNumerator = 1 - Math.Pow(0.73, 1.0 / (_nin + _nca));
            _qmin = _k.Select(k => qminNumerator / (k - 1)).ToArray();

            // --- ASNG parameters (Akimoto et al., ICML 2019) ---
            _paramSum = _k.Sum(k => (long)(k - 1));
            _alphaSnr = 1.5;
            _deltaInit = 1.0;
            _bigDelta = 1.0;
            _bigDeltaMax = double.PositiveInfinity;
            _gamma = 0.0;
            _s = new double[_paramSum];
            _delta = _deltaInit / _bigDelta;
            _eps = _delta;
        }
    }

    /// <summary>Number of continuous variables.</summary>
    internal int NContinuous => _nco;

    /// <summary>Number of integer variables.</summary>
    internal int NInteger => _nin;

    /// <summary>Number of categorical variables.</summary>
    internal int NCategorical => _nca;

    /// <summary>The population size: how many solutions <see cref="Tell" /> takes.</summary>
    internal int PopulationSize => _popsize;

    /// <summary>The generation, incremented by every <see cref="Tell" />.</summary>
    internal int Generation => _g;

    /// <summary>The number of categories of each categorical variable (for the sampler's choice mapping).</summary>
    internal IReadOnlyList<int> Categories => _k;

    /// <summary>
    ///     The state a tell moves, keyed by cmaes' attribute names (<c>g</c>, <c>_mean</c>, <c>_sigma</c>, <c>_C</c>
    ///     flattened row-major, ...), each as doubles: the oracle tests compare it value for value to localize a
    ///     divergence before the pickle's bytes would. Only the attributes this optimizer has are present.
    /// </summary>
    /// <returns>Attribute name → values (a scalar as a one-element array).</returns>
    internal Dictionary<string, double[]> Digest()
    {
        var d = new Dictionary<string, double[]> { ["g"] = new double[] { _g } };
        if (_useGaussian)
        {
            d["_mean"] = (double[])_mean.Clone();
            d["_p_sigma"] = (double[])_pSigma.Clone();
            d["_pc"] = (double[])_pc.Clone();
            d["_A"] = (double[])_a.Clone();
            if (_d is not null) d["_D"] = (double[])_d.Clone();
            d["_C"] = _c.Cast<double>().ToArray();
            if (_b is not null) d["_B"] = _b.Cast<double>().ToArray();
            d["_sigma"] = new[] { _sigma };
            d["_iqhist_values"] = _iqhistValues.Select(v => v.Value).ToArray();
        }
        if (_useInteger)
        {
            d["_pmut"] = (double[])_pmut.Clone();
            d["_int_succ"] = _intSucc.Select(b => b ? 1.0 : 0.0).ToArray();
        }
        if (_useCategorical)
        {
            d["_q"] = _q.Cast<double>().ToArray();
            d["_s"] = (double[])_s.Clone();
            d["_Delta"] = new[] { _bigDelta };
            d["_gamma"] = new[] { _gamma };
            d["_delta"] = new[] { _delta };
            d["_eps"] = new[] { _eps };
        }
        return d;
    }

    /// <summary>
    ///     Reseeds the generator: <c>optimizer._rng.seed(seed)</c>, which the sampler calls before every ask so a
    ///     trial's sample depends only on its seed and the distribution.
    /// </summary>
    /// <param name="seed">The seed (the sampler's draw plus the trial number).</param>
    internal void ReseedRng(int seed) => _rng.seed((uint)seed);

    /// <summary>
    ///     Puts the generator back in the state it had when this object was built or restored, which is the state the
    ///     reference flow pickles: Python restores the stored state on every ask and tells a freshly restored (or, before
    ///     the first state, a freshly built) object, so its generator is still the stored one when it pickles. Call it
    ///     before <see cref="Tell" /> on an object that has asked since it was loaded; it changes no sample, since every
    ///     ask is reseeded first.
    /// </summary>
    /// <remarks>
    ///     Pickles agree only if the generator agrees: by induction every stored state of a run holds the pristine
    ///     generator of the optimizer built in the trial that told first, because <see cref="Tell" /> draws nothing.
    /// </remarks>
    internal void RewindRng()
        => _rng.set_state(new NativeRandomState((uint[])_rngAtLoad.Key.Clone(), _rngAtLoad.Pos, _rngAtLoad.HasGauss,
            _rngAtLoad.CachedGaussian));

    /// <summary>
    ///     Samples one solution (cmaes' <c>ask</c>): a raw Gaussian draw split into repaired continuous values and
    ///     discretized integers, then one categorical draw. Draws <c>randn(N_mi)</c> then <c>rand(N_ca)</c>, in that order.
    /// </summary>
    /// <returns>The solution.</returns>
    internal Solution Ask()
    {
        double[]? x = null, z = null, vRaw = null;
        bool[,]? c = null;
        if (_useGaussian)
        {
            vRaw = SampleFromGaussian();
            if (_useContinuous)
                x = RepairContinuousParams(Gather(vRaw, _continuousIdx));
            if (_useInteger)
                z = Discretization(Gather(vRaw, _discreteIdx));
        }
        if (_useCategorical)
            c = SampleFromCategorical();
        return new Solution(x, z, c, vRaw);
    }

    /// <summary>
    ///     Tells a generation's values (cmaes' <c>tell</c>): ranks the solutions, adds the box-constraint penalty of
    ///     the raw continuous coordinates and ranks again, then integer centering, the Gaussian update, the integer
    ///     margin correction and the categorical natural-gradient update, in that order.
    /// </summary>
    /// <param name="solutions">
    ///     Exactly <see cref="PopulationSize" /> solutions with their minimized values, in the order they were asked; the
    ///     list is re-sorted in place, as Python sorts the caller's list.
    /// </param>
    /// <exception cref="ValueError">The list is not one population long (cmaes' message).</exception>
    /// <exception cref="ArgumentException">A raw coordinate's magnitude reaches 1e32 (cmaes' assertion, as <see cref="Cma" /> reports it).</exception>
    internal void Tell(List<(Solution Solution, double Value)> solutions)
    {
        if (solutions.Count != _popsize)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Must tell population_size-length solutions: expected {_popsize}, but got {solutions.Count}."));

        // list.sort(key=...): CPython's stable merge sort on `<`, NaN values included.
        PyListSort.Sort(solutions, (a, b) => a.Value < b.Value);
        var fvals = solutions.Select(s => s.Value).ToArray();

        // calculate penalty values for infeasible continuous solutions
        var penalties = new double[_popsize];
        if (_useContinuous)
        {
            var vRawRows = solutions.Select(s => s.Solution.VRaw!).ToArray();
            penalties = CalcContinuousPenalty(vRawRows, fvals);
        }
        for (int i = 0; i < _popsize; i++)
            solutions[i] = (solutions[i].Solution, solutions[i].Value + penalties[i]);
        PyListSort.Sort(solutions, (a, b) => a.Value < b.Value);

        double[,]? sv = null;
        if (_useGaussian)
        {
            sv = new double[_popsize, _nmi];
            for (int k = 0; k < _popsize; k++)
                for (int i = 0; i < _nmi; i++)
                {
                    double v = solutions[k].Solution.VRaw![i];
                    if (!(Math.Abs(v) < MeanMax))
                        throw new ArgumentException(
                            $"Abs of all param values must be less than {PythonRepr.Repr(MeanMax)} to avoid overflow errors.");
                    sv[k, i] = v;
                }
        }
        bool[][,]? sc = _useCategorical ? solutions.Select(s => s.Solution.C!).ToArray() : null;

        _g += 1;

        // Stores 'best' and 'worst' values of the last 'self._funhist_term' generations (the unpenalized ranking).
        if (_useGaussian)
        {
            int funhistIdx = 2 * (_g % _funhistTerm);
            _funhistValues[funhistIdx] = fvals[0];
            _funhistValues[funhistIdx + 1] = fvals[^1];
        }

        if (_useInteger)
            IntegerCentering(sv!);

        // --- update distribution parameters ---
        if (_useGaussian)
            UpdateGaussian(sv!);
        if (_useInteger)
            MarginCorrection();
        if (_useCategorical)
            UpdateCategorical(sc!);
    }

    // =====================================================================================================
    //  Initialization helpers
    // =====================================================================================================

    /// <summary>
    ///     cmaes' <c>_init_discretization</c>: validates each grid, sorts it, pads it with its largest value to the
    ///     longest row, and takes the midpoints as discretization thresholds.
    /// </summary>
    /// <param name="zSpace">The integer grids.</param>
    /// <returns>The padded grid matrix and its threshold matrix.</returns>
    /// <exception cref="ValueError">A row has fewer than two values or repeats one (cmaes' messages).</exception>
    private static (double[,] ZSpace, double[,] ZLim) InitDiscretization(double[][] zSpace)
    {
        for (int i = 0; i < zSpace.Length; i++)
        {
            double[] row = zSpace[i];
            if (row.Length < 2)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                    $"z_space must be a sequence of arrays with length >= 2. Found length {row.Length} at index {i}: {PythonRepr.Repr(row)}"));
            if (row.Distinct().Count() < row.Length)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                    $"Elements in each array of z_space must be unique. Found duplicate at index {i}: {PythonRepr.Repr(row)}"));
        }
        int maxLength = zSpace.Max(r => r.Length);
        var grid = new double[zSpace.Length, maxLength];
        for (int i = 0; i < zSpace.Length; i++)
        {
            double[] sorted = zSpace[i].OrderBy(v => v).ToArray();
            for (int j = 0; j < maxLength; j++)
                grid[i, j] = j < sorted.Length ? sorted[j] : sorted[^1];
        }
        var lim = new double[zSpace.Length, maxLength - 1];
        for (int i = 0; i < zSpace.Length; i++)
            for (int j = 0; j < maxLength - 1; j++)
                lim[i, j] = (grid[i, j + 1] + grid[i, j]) / 2;
        return (grid, lim);
    }

    /// <summary>Checks a user-supplied categorical parameter as cmaes does and copies it.</summary>
    /// <param name="catParam">The (n_categorical × k_max) probabilities, zero-padded.</param>
    /// <returns>A copy.</returns>
    /// <exception cref="ValueError">Wrong shape, non-zero padding, a value outside [0, 1], or a row not summing to 1.</exception>
    private double[,] ValidateCatParam(double[,] catParam)
    {
        if (catParam.GetLength(0) != _nca || catParam.GetLength(1) != _kmax)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Invalid shape of categorical distribution parameter: expected ({_nca}, {_kmax}), got ({catParam.GetLength(0)}, {catParam.GetLength(1)})."));
        for (int i = 0; i < _nca; i++)
            for (int j = _k[i]; j < _kmax; j++)
                if (catParam[i, j] != 0)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"Parameters in categorical distribution with fewer categories must be zero-padded at the end. Non-zero padding found at row {i}."));
        foreach (double v in catParam)
            if (!(v >= 0 && v <= 1))
                throw new ValueError("All elements in categorical distribution parameter must be between 0 and 1.");
        for (int i = 0; i < _nca; i++)
        {
            double sum = 0;
            for (int j = 0; j < _kmax; j++) sum += catParam[i, j];
            // np.allclose(sum, 1): |sum - 1| <= 1e-8 + 1e-5 * 1.
            if (!(Math.Abs(sum - 1) <= 1e-8 + 1e-5))
                throw new ValueError("Each row in categorical distribution parameter must sum to 1.");
        }
        return (double[,])catParam.Clone();
    }

    // =====================================================================================================
    //  Sampling
    // =====================================================================================================

    /// <summary>
    ///     cmaes' <c>_eigen_decomposition</c>: symmetrizes C, takes numpy's <c>eigh</c>, floors negative eigenvalues
    ///     at <c>_EPS</c>, rebuilds C as <c>B diag(D²) Bᵀ</c>, and caches B and D until a tell clears them.
    /// </summary>
    /// <returns>The eigenvectors (columns) and the square roots of the eigenvalues.</returns>
    private (double[,] B, double[] D) EigenDecomposition()
    {
        if (_b is not null && _d is not null)
            return (_b, _d);

        // _C = (_C + _C.T) / 2 (addition commutes, so both halves get the same bits; the diagonal is unchanged).
        for (int i = 0; i < _nmi; i++)
            for (int j = i + 1; j < _nmi; j++)
            {
                double avg = (_c[i, j] + _c[j, i]) / 2;
                _c[i, j] = avg;
                _c[j, i] = avg;
            }
        var (d2, b) = LinAlg.Eigh(_c);
        var d = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            d[i] = Math.Sqrt(d2[i] < 0 ? Eps : d2[i]);
        _c = LinAlg.Dot(LinAlg.Dot(b, Diag(d.Select(v => v * v).ToArray())), Transpose(b));
        _b = b;
        _d = d;
        return (b, d);
    }

    /// <summary>cmaes' <c>_sample_from_gaussian</c>: <c>v = m + (σ A) ⊙ (B diag(D) ξ)</c>, ξ ~ N(0, I).</summary>
    /// <returns>The raw sample.</returns>
    private double[] SampleFromGaussian()
    {
        var (b, d) = EigenDecomposition();
        double[] xi = NumPyDraws.Randn(_rng, _nmi);
        double[] y = LinAlg.Dot(LinAlg.Dot(b, Diag(d)), xi);
        var v = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            v[i] = _mean[i] + (_sigma * _a[i]) * y[i];  // (self._sigma * self._A) * y, then + mean
        return v;
    }

    /// <summary>
    ///     cmaes' <c>_sample_from_categorical</c>: one uniform draw per variable, the category whose cumulative interval
    ///     <c>[cum_q - q, cum_q)</c> holds it (the expression is kept: <c>cum_q - q</c> need not equal the previous sum).
    /// </summary>
    /// <returns>The one-hot (n_categorical × k_max) sample.</returns>
    private bool[,] SampleFromCategorical()
    {
        double[] randQ = NumPyDraws.Rand(_rng, _nca);
        var c = new bool[_nca, _kmax];
        for (int i = 0; i < _nca; i++)
        {
            double cum = 0;
            for (int j = 0; j < _kmax; j++)
            {
                cum += _q[i, j];  // cumsum(axis=1): sequential along the row
                c[i, j] = cum - _q[i, j] <= randQ[i] && randQ[i] < cum;
            }
        }
        return c;
    }

    /// <summary>cmaes' <c>_repair_continuous_params</c>: clips each continuous value to its bounds.</summary>
    /// <param name="continuousParam">The raw continuous coordinates.</param>
    /// <returns>The clipped values (a new array).</returns>
    private double[] RepairContinuousParams(double[] continuousParam)
    {
        var p = new double[continuousParam.Length];
        for (int i = 0; i < p.Length; i++)
        {
            double v = continuousParam[i] < _xSpace![i, 0] ? _xSpace[i, 0] : continuousParam[i];
            p[i] = v > _xSpace[i, 1] ? _xSpace[i, 1] : v;
        }
        return p;
    }

    /// <summary>
    ///     cmaes' <c>_discretization</c>: each integer coordinate becomes the grid value whose threshold interval holds
    ///     it (<c>np.searchsorted(z_lim[i], v)</c>, side left: the count of thresholds strictly below the value).
    /// </summary>
    /// <param name="vDiscrete">The integer coordinates, one per integer variable.</param>
    /// <returns>The grid values.</returns>
    private double[] Discretization(double[] vDiscrete)
    {
        var z = new double[vDiscrete.Length];
        int nLim = _zLim.GetLength(1);
        for (int i = 0; i < vDiscrete.Length; i++)
            z[i] = _zSpace[i, SearchSortedLeft(i, nLim, vDiscrete[i])];
        return z;
    }

    /// <summary>numpy's <c>searchsorted(z_lim[row], v)</c> (side left), NaN sorting after every number.</summary>
    /// <param name="row">The integer variable.</param>
    /// <param name="nLim">The threshold row's length.</param>
    /// <param name="v">The value.</param>
    /// <returns>The insertion index.</returns>
    private int SearchSortedLeft(int row, int nLim, double v)
    {
        if (double.IsNaN(v))
            return nLim;  // numpy orders NaN last
        int lo = 0, hi = nLim;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (_zLim[row, mid] < v) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    // =====================================================================================================
    //  Tell: penalty, integer centering, Gaussian update, margin correction, categorical update
    // =====================================================================================================

    /// <summary>
    ///     cmaes' <c>_calc_continuous_penalty</c> (Hansen's box-constraint handling, IEEE TEC 2009): the interquartile
    ///     range of the ranked values feeds a history whose median scales a quadratic penalty on each raw continuous
    ///     coordinate outside its bounds.
    /// </summary>
    /// <param name="vRaw">The ranked solutions' raw coordinates (popsize rows of N_mi).</param>
    /// <param name="sortedFvals">The ranked values.</param>
    /// <returns>One penalty per solution (zero inside the box).</returns>
    private double[] CalcContinuousPenalty(double[][] vRaw, double[] sortedFvals)
    {
        double iqRange = sortedFvals[3 * _popsize / 4] - sortedFvals[_popsize / 4];

        // insert iq_range in history
        if (double.IsFinite(iqRange) && iqRange > 0)
            _iqhistValues.Insert(0, new IqValue(iqRange));
        else if (iqRange == double.PositiveInfinity && _iqhistValues.Count > 1)
            _iqhistValues.Insert(0, PyMax(_iqhistValues));
        // else: ignore 0 or nan values
        if (_iqhistValues.Count > _iqhistTerm)
            _iqhistValues.RemoveAt(_iqhistValues.Count - 1);

        var boundLow = new double[_nmi];
        var boundUp = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
        {
            boundLow[i] = i < _nco ? _xSpace![i, 0] : double.NegativeInfinity;
            boundUp[i] = i < _nco ? _xSpace![i, 1] : double.PositiveInfinity;
        }
        var diagCa = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            diagCa[i] = _c[i, i] * _a[i];

        double deltaFit = Median(_iqhistValues.Select(v => v.Value).ToList());
        double denom = Math.Pow(_sigma, 2) * MathUtil.PairwiseSum(diagCa);
        var gamma = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            gamma[i] = 1.0 * 2 * deltaFit / denom;  // np.ones(Nmi) * 2 * delta_fit / (...), left to right

        double spread = 3 * _sigma;
        double mFactor = PyMaxOne(Math.Sqrt(_nmi) / _muEff);
        double incFactor = Math.Pow(1.1, PyMaxOne(_muEff / (10 * _nmi)));
        for (int i = 0; i < _nmi; i++)
        {
            double thresh = spread * Math.Sqrt(diagCa[i]) * mFactor;
            bool incLow = _mean[i] < boundLow[i] && Math.Abs(_mean[i] - boundLow[i]) > thresh;
            bool incUp = boundUp[i] < _mean[i] && Math.Abs(boundUp[i] - _mean[i]) > thresh;
            if (incLow || incUp)
                gamma[i] *= incFactor;
        }

        var logDiag = diagCa.Select(v => Math.Log(v)).ToArray();
        double meanLog = MathUtil.PairwiseSum(logDiag) / _nmi;
        var xis = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            xis[i] = Math.Exp(0.9 * (logDiag[i] - meanLog));

        var penalties = new double[_popsize];
        var terms = new double[_nmi];
        for (int k = 0; k < _popsize; k++)
        {
            for (int i = 0; i < _nmi; i++)
            {
                double v = vRaw[k][i];
                double feas = v < boundLow[i] ? boundLow[i] : (v > boundUp[i] ? boundUp[i] : v);
                double diff = feas - v;
                terms[i] = gamma[i] * (diff * diff) / xis[i];
            }
            penalties[k] = MathUtil.PairwiseSum(terms);  // sum over the contiguous last axis: pairwise per row
        }
        return penalties;
    }

    /// <summary>
    ///     cmaes' <c>_integer_centering</c> (Marty et al. 2024): moves the integer coordinates of the top μ solutions
    ///     onto their grid values where they mutated, and shifts the unmutated ones so the selected samples carry no
    ///     net bias away from the mean's grid value; records which integer variables mutated successfully.
    /// </summary>
    /// <param name="vRaw">The ranked raw coordinates (popsize × N_mi), modified in place.</param>
    private void IntegerCentering(double[,] vRaw)
    {
        var vOld = (double[,])vRaw.Clone();
        double[] intM = Discretization(Gather(_mean, _discreteIdx));
        var mpos = new double[_nin];
        var mneg = new double[_nin];
        _intSucc = new bool[_nin];
        for (int i = 0; i < _mu; i++)
        {
            double[] vin = Row(vRaw, i, _discreteIdx);
            double[] intVin = Discretization(vin);
            for (int j = 0; j < _nin; j++)
            {
                bool mutated = intVin[j] != intM[j];
                _intSucc[j] = _intSucc[j] || mutated;
                double diff = intVin[j] - vin[j];
                // (~mutated) * (diff > 0) * diff: a bool product, then bool × float (False gives 0.0 * diff).
                mpos[j] += (!mutated && diff > 0 ? 1.0 : 0.0) * diff;
                mneg[j] += (!mutated && diff < 0 ? 1.0 : 0.0) * diff;
                if (mutated)
                    vRaw[i, _discreteIdx[j]] = intVin[j];
            }
        }

        // bias = np.sum((v_raw - v_old)[:mu, discrete_idx], axis=0). The fancy index builds an F-ORDERED copy (strides
        // (8, mu * 8)), so each column is contiguous and numpy sums it pairwise, for any N_in. An in-order sum agrees
        // below 8 terms and parts from mu >= 8 once the column mixes binades (oracle case
        // integers_around_zero_popsize_40, tell 6; found by TraderLab's assembly port, 2026-12-01).
        var bias = new double[_nin];
        var column = new double[_mu];
        for (int j = 0; j < _nin; j++)
        {
            for (int i = 0; i < _mu; i++)
                column[i] = vRaw[i, _discreteIdx[j]] - vOld[i, _discreteIdx[j]];
            bias[j] = MathUtil.PairwiseSum(column);
        }
        var alphas = new double[_nin];
        foreach (double[] moves in new[] { mpos, mneg })
            for (int j = 0; j < _nin; j++)
                if (bias[j] * moves[j] < 0)
                    alphas[j] = NpMinimum(1.0, -bias[j] / moves[j]);

        for (int i = 0; i < _mu; i++)
        {
            double[] intVoldin = Discretization(Row(vOld, i, _discreteIdx));
            double[] intVin = Discretization(Row(vRaw, i, _discreteIdx));
            for (int j = 0; j < _nin; j++)
            {
                double delta = intVoldin[j] - vOld[i, _discreteIdx[j]];
                bool nonMutated = intVin[j] == intM[j];
                bool indic = bias[j] * delta < 0 && nonMutated;
                // v += indic * alphas * Delta: (indic ? alphas : 0.0) * Delta, added even when zero (signed zeros).
                vRaw[i, _discreteIdx[j]] += (indic ? 1.0 : 0.0) * alphas[j] * delta;
            }
        }
    }

    /// <summary>
    ///     cmaes' <c>_update_gaussian</c>: the CMA-ES mean, step-size and active covariance update on the
    ///     margin-scaled samples, then a floor on the step size so C's smallest eigenvalue stays above 1e-30.
    /// </summary>
    /// <param name="sv">The ranked (and integer-centered) raw coordinates, popsize × N_mi.</param>
    /// <exception cref="InvalidOperationException">cmaes' assertion <c>delta_h_sigma &lt;= 1</c> fails (not reachable: it is at most cc(2 - cc) ≤ 1).</exception>
    private void UpdateGaussian(double[,] sv)
    {
        // x_k = (sv - m) / A + m ~ N(m, σ² C);  y_k = (x_k - m) / σ ~ N(0, C)  (two roundings, as written)
        var yk = new double[_popsize, _nmi];
        for (int k = 0; k < _popsize; k++)
            for (int i = 0; i < _nmi; i++)
            {
                double xk = (sv[k, i] - _mean[i]) / _a[i] + _mean[i];
                yk[k, i] = (xk - _mean[i]) / _sigma;
            }

        var (b, d) = EigenDecomposition();

        // Selection and recombination: y_w = np.sum(y_k[:mu].T * w[:mu], axis=1). numpy lays the product out
        // (N_mi, mu) in F order, so each row is strided and adds in order from +0.0; with N_mi = 1 the row is
        // contiguous and numpy sums it pairwise (oracle cases one_float_popsize_32 / one_integer_popsize_24, tell 1).
        var yw = new double[_nmi];
        if (_nmi == 1)
        {
            var terms = new double[_mu];
            for (int k = 0; k < _mu; k++)
                terms[k] = yk[k, 0] * _weights[k];
            yw[0] = MathUtil.PairwiseSum(terms);
        }
        else
        {
            for (int i = 0; i < _nmi; i++)
            {
                double s = 0;
                for (int k = 0; k < _mu; k++)
                    s += yk[k, i] * _weights[k];
                yw[i] = s;
            }
        }
        double meanStep = _cm * _sigma;
        for (int i = 0; i < _nmi; i++)
            _mean[i] += meanStep * yw[i];

        // Step-size control. C^(-1/2) = B D^(-1) B^T.
        double[,] c2 = LinAlg.Dot(LinAlg.Dot(b, Diag(d.Select(v => 1 / v).ToArray())), Transpose(b));
        double[] c2yw = LinAlg.Dot(c2, yw);
        double psCoef = Math.Sqrt(_cSigma * (2 - _cSigma) * _muEff);
        var pSigma = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            pSigma[i] = (1 - _cSigma) * _pSigma[i] + psCoef * c2yw[i];
        _pSigma = pSigma;

        double normPSigma = LinAlg.Norm(_pSigma);
        _sigma *= Math.Exp((_cSigma / _dSigma) * (normPSigma / _chiN - 1));
        // `sigma *= np.exp(...)` makes sigma a numpy scalar; min(sigma, _SIGMA_MAX) returns the Python float bound
        // only when it is strictly smaller (a NaN sigma stays, as min() keeps its first argument then).
        _sigmaIsNumpy = true;
        if (SigmaMax < _sigma)
        {
            _sigma = SigmaMax;
            _sigmaIsNumpy = false;
        }

        // Covariance matrix adaption
        double hSigmaCondLeft = normPSigma / Math.Sqrt(1 - Math.Pow(1 - _cSigma, 2 * (_g + 1)));
        double hSigmaCondRight = (1.4 + 2.0 / (_nmi + 1)) * _chiN;
        double hSigma = hSigmaCondLeft < hSigmaCondRight ? 1.0 : 0.0;  // (p.28)

        double pcCoef = hSigma * Math.Sqrt(_cc * (2 - _cc) * _muEff);
        var pc = new double[_nmi];
        for (int i = 0; i < _nmi; i++)
            pc[i] = (1 - _cc) * _pc[i] + pcCoef * yw[i];
        _pc = pc;

        // w_io = w * where(w >= 0, 1, Nmi / (norm(C^(-1/2) y_k^T, axis=0) ** 2 + EPS)): the column norms reduce over the
        // strided axis 0 in order, then sqrt, then ** 2 (a square), as Cma.Tell documents.
        double[,] c2ykT = LinAlg.Dot(c2, Transpose(yk));
        var wio = new double[_popsize];
        for (int k = 0; k < _popsize; k++)
        {
            double factor;
            if (_weights[k] >= 0)
                factor = 1;
            else
            {
                double colSumSq = 0;
                for (int i = 0; i < _nmi; i++) colSumSq += c2ykT[i, k] * c2ykT[i, k];
                double colNorm = Math.Sqrt(colSumSq);
                factor = _nmi / (colNorm * colNorm + Eps);
            }
            wio[k] = _weights[k] * factor;
        }

        double deltaHSigma = (1 - hSigma) * _cc * (2 - _cc);
        if (!(deltaHSigma <= 1))
            throw new InvalidOperationException("delta_h_sigma must be at most 1.");

        double[,] rankOne = LinAlg.Outer(_pc, _pc);
        // rank_mu = np.sum([w * np.outer(y, y) for ...], axis=0): the outer product first, then the weight. The sum runs
        // over the stack's outer axis, in order, while N_mi >= 2; at N_mi = 1 the (popsize, 1, 1) stack is contiguous
        // along k and numpy sums it pairwise.
        var rankMu = new double[_nmi, _nmi];
        if (_nmi == 1)
        {
            var terms = new double[_popsize];
            for (int k = 0; k < _popsize; k++)
                terms[k] = wio[k] * (yk[k, 0] * yk[k, 0]);
            rankMu[0, 0] = MathUtil.PairwiseSum(terms);
        }
        else
        {
            for (int i = 0; i < _nmi; i++)
                for (int j = 0; j < _nmi; j++)
                {
                    double s = 0;
                    for (int k = 0; k < _popsize; k++)
                        s += wio[k] * (yk[k, i] * yk[k, j]);
                    rankMu[i, j] = s;
                }
        }
        double cCoef = 1 + _c1 * deltaHSigma - _c1 - _cmu * MathUtil.PairwiseSum(_weights);
        var cNew = new double[_nmi, _nmi];
        for (int i = 0; i < _nmi; i++)
            for (int j = 0; j < _nmi; j++)
                cNew[i, j] = cCoef * _c[i, j] + _c1 * rankOne[i, j] + _cmu * rankMu[i, j];
        _c = cNew;

        // post-processing to prevent the minimum eigenvalue from becoming too small
        _b = null;
        _d = null;
        var (_, dUpdated) = EigenDecomposition();
        double sigmaMin = Math.Sqrt(_minEigenvalue / dUpdated.Min());
        // max(sigma, sigma_min): Python keeps sigma unless sigma_min is strictly larger (a numpy scalar then).
        if (sigmaMin > _sigma)
        {
            _sigma = sigmaMin;
            _sigmaIsNumpy = true;
        }
    }

    /// <summary>
    ///     cmaes' <c>_margin_correction</c> for the integer coordinates (CatCMA with margin's modified correction): an
    ///     integer whose mean sits past half its cell (the edge case) has its mutation rate bounded and the mean moved
    ///     to keep it; the others have both neighbouring cells' probabilities lower-bounded by α/2 (upper-bounded by
    ///     the previous mutation rate when no integer mutation succeeded), moving the mean and the affine scale A.
    /// </summary>
    private void MarginCorrection()
    {
        int nLim = _zLim.GetLength(1);
        double[] mInt0 = Gather(_mean, _discreteIdx);  // updated_m_integer (a copy)
        var mZLimLow = new double[_nin];
        var mZLimUp = new double[_nin];
        var zScale = new double[_nin];
        var lowCdf = new double[_nin];
        var upCdf = new double[_nin];
        var midCdf = new double[_nin];
        var edgeMask = new bool[_nin];
        var sideMask = new bool[_nin];
        for (int j = 0; j < _nin; j++)
        {
            int mPos = SearchSortedLeft(j, nLim, mInt0[j]);
            mZLimLow[j] = _zLim[j, Math.Clamp(mPos - 1, 0, nLim - 1)];
            mZLimUp[j] = _zLim[j, Math.Clamp(mPos, 0, nLim - 1)];
            int dj = _discreteIdx[j];
            zScale[j] = _sigma * _a[dj] * Math.Sqrt(_c[dj, dj]);
            lowCdf[j] = ScipyCephes.NormCdf(mZLimLow[j], mInt0[j], zScale[j]);
            upCdf[j] = 1.0 - ScipyCephes.NormCdf(mZLimUp[j], mInt0[j], zScale[j]);
            midCdf[j] = 1.0 - (lowCdf[j] + upCdf[j]);
            double mx = NpMaximum(lowCdf[j], upCdf[j]);
            edgeMask[j] = mx > 0.5;
            sideMask[j] = mx <= 0.5;
        }

        if (edgeMask.Any(b => b))
        {
            var modifySign = new double[_nin];
            var pMut = new double[_nin];
            for (int j = 0; j < _nin; j++)
            {
                modifySign[j] = NpSign(_mean[_discreteIdx[j]] - mZLimUp[j]);
                double p = NpMaximum(NpMinimum(lowCdf[j], upCdf[j]), _alpha);
                if (!_intSucc[j])
                    p = NpMinimum(p, _pmut[j]);
                pMut[j] = NpClip(p, Eps, 0.5 - Eps);
            }

            // modify A
            double[] mIntGrid = Discretization(mInt0);
            double chiAlpha = ScipyCephes.Chi2PpfDf1(1.0 - 2.0 * _alpha);
            for (int j = 0; j < _nin; j++)
            {
                if (!edgeMask[j]) continue;
                int dj = _discreteIdx[j];
                double aLower = Math.Abs(mIntGrid[j] - mZLimUp[j]) / (_sigma * Math.Sqrt(chiAlpha * _c[dj, dj]));
                _a[dj] = NpMaximum(_a[dj], aLower);
            }

            for (int j = 0; j < _nin; j++)
            {
                int dj = _discreteIdx[j];
                // distance from m_z_lim_up, with the A just updated: (σ A) √(χ²⁻¹(1 - 2 p_mut) C_jj)
                double dist = _sigma * _a[dj] * Math.Sqrt(ScipyCephes.Chi2PpfDf1(1.0 - 2.0 * pMut[j]) * _c[dj, dj]);
                // mean + edge_mask * (target - mean): False multiplies through (0 × x), as numpy does.
                _mean[dj] = _mean[dj] + (edgeMask[j] ? 1.0 : 0.0) * (mZLimUp[j] + modifySign[j] * dist - _mean[dj]);
            }
            for (int j = 0; j < _nin; j++)
                if (edgeMask[j])
                    _pmut[j] = pMut[j];
        }

        if (sideMask.Any(b => b))
        {
            double halfAlpha = _alpha / 2;
            var deltaCdf = new double[_nin];
            for (int j = 0; j < _nin; j++)
            {
                lowCdf[j] = NpMaximum(lowCdf[j], halfAlpha);
                upCdf[j] = NpMaximum(upCdf[j], halfAlpha);
                if (!_intSucc[j])
                    midCdf[j] = NpMaximum(midCdf[j], 1 - _pmut[j]);
            }
            for (int j = 0; j < _nin; j++)
            {
                double dc = 1 - lowCdf[j] - upCdf[j] - midCdf[j];
                dc /= _intSucc[j]
                    ? lowCdf[j] + upCdf[j] + midCdf[j] - 3 * _alpha / 2
                    : lowCdf[j] + upCdf[j] + midCdf[j] - _alpha - (1 - _pmut[j]);
                deltaCdf[j] = dc;
            }
            for (int j = 0; j < _nin; j++)
            {
                lowCdf[j] += deltaCdf[j] * (lowCdf[j] - halfAlpha);
                upCdf[j] += deltaCdf[j] * (upCdf[j] - halfAlpha);
                lowCdf[j] = NpClip(lowCdf[j], Eps, 0.5 - Eps);
                upCdf[j] = NpClip(upCdf[j], Eps, 0.5 - Eps);
            }
            for (int j = 0; j < _nin; j++)
            {
                int dj = _discreteIdx[j];
                double chiLowSq = Math.Sqrt(ScipyCephes.Chi2PpfDf1(1.0 - 2 * lowCdf[j]));
                double chiUpSq = Math.Sqrt(ScipyCephes.Chi2PpfDf1(1.0 - 2 * upCdf[j]));
                double cDiagSq = Math.Sqrt(_c[dj, dj]);
                double side = sideMask[j] ? 1.0 : 0.0;
                _a[dj] = _a[dj] + side * ((mZLimUp[j] - mZLimLow[j]) / ((chiLowSq + chiUpSq) * _sigma * cDiagSq) - _a[dj]);
                _mean[dj] = _mean[dj] + side * ((mZLimLow[j] * chiUpSq + mZLimUp[j] * chiLowSq) / (chiLowSq + chiUpSq) - _mean[dj]);
            }
            for (int j = 0; j < _nin; j++)
                if (sideMask[j])
                    _pmut[j] = lowCdf[j] + upCdf[j];
        }
    }

    /// <summary>
    ///     cmaes' <c>_update_categorical</c>: the natural-gradient step of the categorical parameters with the
    ///     Adaptive Stochastic Natural Gradient step size (Akimoto et al., ICML 2019), then CatCMA's margin correction
    ///     (every probability at least <c>q_min</c>, each row renormalized).
    /// </summary>
    /// <param name="sc">The ranked solutions' one-hot samples.</param>
    private void UpdateCategorical(bool[][,] sc)
    {
        // natural gradient: (w[:mu, None, None] * (sc[:mu] - q)).sum(axis=0), the outer axis in order.
        var ngrad = new double[_nca, _kmax];
        for (int i = 0; i < _nca; i++)
            for (int j = 0; j < _kmax; j++)
            {
                double s = 0;
                for (int k = 0; k < _mu; k++)
                    s += _weights[k] * ((sc[k][i, j] ? 1.0 : 0.0) - _q[i, j]);
                ngrad[i, j] = s;
            }

        // approximation of the square root of the fisher information matrix (Appendix B of Akimoto et al.)
        var sl = new List<double>((int)_paramSum);
        for (int i = 0; i < _nca; i++)
        {
            int k = _k[i];
            var grad = new double[k - 1];
            for (int j = 0; j < k - 1; j++) grad[j] = ngrad[i, j];
            double gradSum = MathUtil.PairwiseSum(grad);
            double qK = _q[i, k - 1];
            double sqrtQK = Math.Sqrt(qK);
            for (int j = 0; j < k - 1; j++)
            {
                double sqrtQ = Math.Sqrt(_q[i, j]);
                double si = 1.0 / sqrtQ * grad[j];
                si += sqrtQ * gradSum / (qK + sqrtQK);
                sl.Add(si);
            }
        }
        double[] ngradSqF = sl.ToArray();

        double pnorm = Math.Sqrt(LinAlg.Dot(ngradSqF, ngradSqF));
        _eps = _delta / (pnorm + Eps);
        _epsIsNumpy = true;
        for (int i = 0; i < _nca; i++)
            for (int j = 0; j < _kmax; j++)
                _q[i, j] += _eps * ngrad[i, j];

        // update of ASNG
        _delta = _deltaInit / _bigDelta;
        _deltaIsNumpy = _bigDeltaIsNumpy;  // float / np.float64 is numpy once Delta is
        double beta = _delta / Math.Pow(_paramSum, 0.5);
        double sCoef = Math.Sqrt(beta * (2 - beta));
        var sNew = new double[_s.Length];
        for (int j = 0; j < sNew.Length; j++)
            sNew[j] = (1 - beta) * _s[j] + sCoef * ngradSqF[j] / pnorm;
        _s = sNew;
        _gamma = Math.Pow(1 - beta, 2) * _gamma + beta * (2 - beta);
        _gammaIsNumpy = true;
        _bigDelta *= Math.Exp(beta * (_gamma - LinAlg.Dot(_s, _s) / _alphaSnr));
        _bigDeltaIsNumpy = true;
        // min(Delta, Delta_max): Python keeps Delta unless the bound is strictly smaller (never, Delta_max is inf).
        if (_bigDeltaMax < _bigDelta)
        {
            _bigDelta = _bigDeltaMax;
            _bigDeltaIsNumpy = false;
        }

        // margin correction for categorical distribution
        for (int i = 0; i < _nca; i++)
        {
            int ki = _k[i];
            var row = new double[ki];
            for (int j = 0; j < ki; j++)
                row[j] = NpMaximum(_q[i, j], _qmin[i]);
            double qSum = MathUtil.PairwiseSum(row);
            double tmp = qSum - _qmin[i] * ki;
            for (int j = 0; j < ki; j++)
                row[j] -= (qSum - 1) * (row[j] - _qmin[i]) / tmp;
            double rowSum = MathUtil.PairwiseSum(row);
            for (int j = 0; j < ki; j++)
                _q[i, j] = row[j] / rowSum;
        }
    }

    // =====================================================================================================
    //  Small numpy / Python helpers (each keeps the exact semantics the Python code relies on)
    // =====================================================================================================

    /// <summary>Squares of a slice into a new array (numpy's <c>a ** 2</c>: its square fast path, a product).</summary>
    /// <param name="a">The source.</param>
    /// <param name="offset">The slice's start.</param>
    /// <param name="n">The slice's length.</param>
    /// <returns>The squares.</returns>
    private static double[] Squares(double[] a, int offset, int n)
    {
        var r = new double[n];
        for (int i = 0; i < n; i++) r[i] = a[offset + i] * a[offset + i];
        return r;
    }

    /// <summary>Python's two-argument <c>min</c>: the first argument unless the second is strictly smaller.</summary>
    /// <param name="a">The first argument.</param>
    /// <param name="b">The second argument.</param>
    /// <returns>The minimum by Python's rule.</returns>
    private static double PyMin(double a, double b) => b < a ? b : a;

    /// <summary>Python's <c>max(1, v)</c>: v when it exceeds 1, else 1 (NaN gives 1).</summary>
    /// <param name="v">The value.</param>
    /// <returns>The maximum by Python's rule.</returns>
    private static double PyMaxOne(double v) => v > 1 ? v : 1.0;

    /// <summary>Python's <c>max(list)</c>: the first element no later element exceeds (the element itself, not a copy).</summary>
    /// <param name="values">A non-empty list.</param>
    /// <returns>The maximal element by Python's rule.</returns>
    private static IqValue PyMax(List<IqValue> values)
    {
        IqValue m = values[0];
        for (int i = 1; i < values.Count; i++)
            if (values[i].Value > m.Value) m = values[i];
        return m;
    }

    /// <summary><c>np.minimum</c> on two scalars: NaN propagates, otherwise the smaller.</summary>
    /// <param name="a">The first value.</param>
    /// <param name="b">The second value.</param>
    /// <returns>numpy's minimum.</returns>
    private static double NpMinimum(double a, double b) => double.IsNaN(a) || double.IsNaN(b) ? double.NaN : (a <= b ? a : b);

    /// <summary><c>np.maximum</c> on two scalars: NaN propagates, otherwise the larger.</summary>
    /// <param name="a">The first value.</param>
    /// <param name="b">The second value.</param>
    /// <returns>numpy's maximum.</returns>
    private static double NpMaximum(double a, double b) => double.IsNaN(a) || double.IsNaN(b) ? double.NaN : (a >= b ? a : b);

    /// <summary><c>np.clip(v, lo, hi)</c> on a scalar: <c>minimum(maximum(v, lo), hi)</c>, NaN propagating.</summary>
    /// <param name="v">The value.</param>
    /// <param name="lo">The lower bound.</param>
    /// <param name="hi">The upper bound.</param>
    /// <returns>The clipped value.</returns>
    private static double NpClip(double v, double lo, double hi) => NpMinimum(NpMaximum(v, lo), hi);

    /// <summary><c>np.sign</c>: -1, 0 or 1, NaN for NaN.</summary>
    /// <param name="v">The value.</param>
    /// <returns>The sign.</returns>
    private static double NpSign(double v) => double.IsNaN(v) ? double.NaN : v > 0 ? 1.0 : v < 0 ? -1.0 : 0.0;

    /// <summary>
    ///     <c>np.median</c> of the interquartile history: NaN when empty or when a value is NaN, the middle value for
    ///     an odd count, the mean of the two middle values for an even count (<c>(a + b) / 2</c>).
    /// </summary>
    /// <param name="values">The history.</param>
    /// <returns>The median.</returns>
    private static double Median(List<double> values)
    {
        int n = values.Count;
        if (n == 0 || values.Any(double.IsNaN))
            return double.NaN;
        var sorted = values.OrderBy(v => v).ToArray();
        if (n % 2 == 1)
            return sorted[n / 2] / 1.0;
        return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    /// <summary>Gathers <c>v[idx]</c> into a new array (numpy fancy indexing copies).</summary>
    /// <param name="v">The source.</param>
    /// <param name="idx">The indices.</param>
    /// <returns>The gathered values.</returns>
    private static double[] Gather(double[] v, int[] idx)
    {
        var r = new double[idx.Length];
        for (int i = 0; i < idx.Length; i++) r[i] = v[idx[i]];
        return r;
    }

    /// <summary>Gathers <c>m[row, idx]</c> into a new array.</summary>
    /// <param name="m">The matrix.</param>
    /// <param name="row">The row.</param>
    /// <param name="idx">The column indices.</param>
    /// <returns>The gathered values.</returns>
    private static double[] Row(double[,] m, int row, int[] idx)
    {
        var r = new double[idx.Length];
        for (int i = 0; i < idx.Length; i++) r[i] = m[row, idx[i]];
        return r;
    }

    /// <summary>A diagonal matrix of a vector.</summary>
    /// <param name="v">The diagonal.</param>
    /// <returns>The matrix.</returns>
    private static double[,] Diag(double[] v)
    {
        int n = v.Length;
        var m = new double[n, n];
        for (int i = 0; i < n; i++) m[i, i] = v[i];
        return m;
    }

    /// <summary>A matrix's transpose (a copy).</summary>
    /// <param name="a">The matrix.</param>
    /// <returns>The transpose.</returns>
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
