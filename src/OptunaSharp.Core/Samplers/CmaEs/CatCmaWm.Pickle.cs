using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.CmaEs;

/// <summary>
///     CatCMAwM's pickled state: cmaes 0.13.1 defines no <c>__getstate__</c> for <c>CatCMAwM</c>, so Python pickles its
///     whole <c>__dict__</c> in assignment order, the <c>RandomState</c> included. <see cref="CmaEsSampler" /> stores that
///     pickle as <see cref="CmaEsSampler" /> stores the other cmaes optimizers (Optuna's convention), so a stored state
///     is byte-identical to the one cmaes writes for the same optimizer.
/// </summary>
/// <remarks>
///     <para>
///         <b>Which attributes exist</b> depends on the space: the integer block (<c>_z_space</c> … <c>_int_succ</c>) only
///         with integer variables, the Gaussian block (<c>_x_space</c> only with continuous ones, then <c>_mean</c> …
///         <c>_funhist_values</c>) with continuous or integer ones, the categorical block (<c>_K</c> … <c>_eps</c>) with
///         categorical ones.
///     </para>
///     <para>
///         <b>Types.</b> <c>_mu_eff</c>, <c>_c1</c>, <c>_cmu</c>, <c>_c_sigma</c>, <c>_d_sigma</c> and <c>_cc</c> are numpy
///         scalars; <c>_Kmax</c> and <c>_param_sum</c> numpy int64 scalars; <c>_sigma</c>, <c>_Delta</c>, <c>_gamma</c>,
///         <c>_delta</c> and <c>_eps</c> start as Python floats and turn numpy as tells compute them (tracked per
///         attribute); every other real is a Python float.
///     </para>
///     <para>
///         <b>dtype objects.</b> Every tell rebuilds <c>_C</c>, <c>_D</c>, <c>_B</c>, <c>_p_sigma</c>, <c>_pc</c>, <c>_s</c>
///         and <c>_int_succ</c>; it updates <c>_mean</c>, <c>_A</c>, <c>_pmut</c>, <c>_q</c> and <c>_funhist_values</c> in
///         place and never touches the grids, bounds, weights, indices and category counts, so in a restored optimizer
///         those keep the dtype object unpickling created (<see cref="CmaPickleLayout" />). Measured against cmaes 0.13.1
///         and numpy 2.4 by <c>gen_catcmawm_oracle.py</c>'s stored states.
///     </para>
/// </remarks>
internal sealed partial class CatCmaWm
{
    /// <summary>The optimizer as cmaes 0.13.1's pickle describes it: <c>cmaes._catcmawm.CatCMAwM</c> and its <c>__dict__</c>.</summary>
    /// <param name="layout">The dtype objects of the pickle being written (fresh or restored).</param>
    /// <returns>The instance for <see cref="PythonPickle.Dumps" />.</returns>
    internal PyInstance ToPyInstance(CmaPickleLayout layout)
    {
        var state = new List<KeyValuePair<string, object?>>();
        void Add(string key, object? value) => state.Add(new(key, value));

        Add("_Nco", (long)_nco);
        Add("_Nin", (long)_nin);
        Add("_Nca", (long)_nca);
        Add("_Nmi", (long)_nmi);
        Add("_use_continuous", _useContinuous);
        Add("_use_integer", _useInteger);
        Add("_use_gaussian", _useGaussian);
        Add("_use_categorical", _useCategorical);
        Add("_continuous_idx", layout.KeptInt64Vector(_continuousIdx));
        Add("_discrete_idx", layout.KeptInt64Vector(_discreteIdx));
        Add("_popsize", (long)_popsize);
        Add("_mu", (long)_mu);
        Add("_mu_eff", layout.Scalar(_muEff));
        Add("_c1", layout.Scalar(_c1));
        Add("_cmu", layout.Scalar(_cmu));
        Add("_weights", layout.Vector(_weights, rebuiltByTell: false));
        Add("_g", (long)_g);
        NativeRandomState rng = _rng.get_state();
        Add("_rng", new NpRandomState((uint[])rng.Key.Clone(), rng.Pos, rng.HasGauss, rng.CachedGaussian, layout.UInt32));

        if (_useInteger)
        {
            Add("_z_space", layout.Matrix(_zSpace, rebuiltByTell: false));
            Add("_z_lim", layout.Matrix(_zLim, rebuiltByTell: false));
            Add("_alpha", _alpha);
            Add("_pmut", layout.Vector(_pmut, rebuiltByTell: false));
            Add("_int_succ", layout.BoolVector(_intSucc));
        }

        if (_useGaussian)
        {
            if (_xSpace is not null)
                Add("_x_space", layout.Matrix(_xSpace, rebuiltByTell: false));
            Add("_mean", layout.Vector(_mean, rebuiltByTell: false));
            Add("_sigma", layout.Float(_sigma, _sigmaIsNumpy));
            Add("_C", layout.Matrix(_c, rebuiltByTell: true));
            // A state stored after a tell holds numpy's eigh results; an untold one holds None.
            Add("_D", _d is null ? null : layout.Vector(_d, rebuiltByTell: true));
            Add("_B", _b is null ? null : layout.Matrix(_b, rebuiltByTell: true));
            Add("_cm", _cm);
            Add("_c_sigma", layout.Scalar(_cSigma));
            Add("_d_sigma", layout.Scalar(_dSigma));
            Add("_cc", layout.Scalar(_cc));
            Add("_chi_n", _chiN);
            Add("_p_sigma", layout.Vector(_pSigma, rebuiltByTell: true));
            Add("_pc", layout.Vector(_pc, rebuiltByTell: true));
            Add("_A", layout.Vector(_a, rebuiltByTell: false));
            Add("_min_eigenvalue", _minEigenvalue);
            Add("_iqhist_term", (long)_iqhistTerm);
            // One numpy scalar per element object: an element inserted twice is one scalar written twice (a memo
            // reference the second time), as Python's list holds the same object twice.
            var scalars = new Dictionary<IqValue, NpFloat64>();
            Add("_iqhist_values", _iqhistValues
                .Select(v => (object?)(scalars.TryGetValue(v, out var sc) ? sc : scalars[v] = layout.Scalar(v.Value)))
                .ToList());
            Add("_tolx", _tolx);
            Add("_tolxup", _tolxup);
            Add("_tolfun", _tolfun);
            Add("_tolconditioncov", _tolconditioncov);
            Add("_funhist_term", (long)_funhistTerm);
            Add("_funhist_values", layout.Vector(_funhistValues, rebuiltByTell: false));
        }

        if (_useCategorical)
        {
            Add("_K", layout.KeptInt64Vector(_k));
            Add("_Kmax", layout.IntScalar(_kmax));
            Add("_q", layout.Matrix(_q, rebuiltByTell: false));
            Add("_qmin", layout.Vector(_qmin, rebuiltByTell: false));
            Add("_param_sum", layout.IntScalar(_paramSum));
            Add("_alpha_snr", _alphaSnr);
            Add("_delta_init", _deltaInit);
            Add("_Delta", layout.Float(_bigDelta, _bigDeltaIsNumpy));
            Add("_Delta_max", _bigDeltaMax);
            Add("_gamma", layout.Float(_gamma, _gammaIsNumpy));
            Add("_s", layout.Vector(_s, rebuiltByTell: true));
            Add("_delta", layout.Float(_delta, _deltaIsNumpy));
            Add("_eps", layout.Float(_eps, _epsIsNumpy));
        }
        return new PyInstance("cmaes._catcmawm", "CatCMAwM", state);
    }

    /// <summary>
    ///     Restores an optimizer from an unpickled cmaes <c>CatCMAwM</c>, every value (configuration included) taken from
    ///     the state, so a state Python wrote continues exactly as Python would continue it.
    /// </summary>
    /// <param name="state">The unpickled <c>cmaes._catcmawm.CatCMAwM</c> instance.</param>
    /// <returns>The restored optimizer, its generator in the pickled state.</returns>
    /// <exception cref="ValueError">An attribute of cmaes 0.13.1's CatCMAwM is missing, mistyped or misshapen.</exception>
    internal static CatCmaWm FromPyInstance(PyInstance state) => new(state);

    /// <summary>The constructor behind <see cref="FromPyInstance" />: assigns every field from the pickled state.</summary>
    /// <param name="s">The unpickled instance.</param>
    /// <exception cref="ValueError">An attribute is missing, mistyped or misshapen.</exception>
    private CatCmaWm(PyInstance s)
    {
        _nco = NonNegative(s, "_Nco");
        _nin = NonNegative(s, "_Nin");
        _nca = NonNegative(s, "_Nca");
        _nmi = CmaPickle.Int(s, "_Nmi");
        if (_nmi != _nco + _nin || _nmi + _nca <= 0)
            throw CmaPickle.Mistyped(s, "_Nmi", "_Nco + _Nin, with at least one variable");
        _useContinuous = CmaPickle.Bool(s, "_use_continuous");
        _useInteger = CmaPickle.Bool(s, "_use_integer");
        _useGaussian = CmaPickle.Bool(s, "_use_gaussian");
        _useCategorical = CmaPickle.Bool(s, "_use_categorical");
        if (_useContinuous != _nco > 0 || _useInteger != _nin > 0 || _useGaussian != _nmi > 0 || _useCategorical != _nca > 0)
            throw CmaPickle.Mistyped(s, "_use_gaussian", "consistent with the variable counts");
        _continuousIdx = Indices(s, "_continuous_idx", _nco, 0);
        _discreteIdx = Indices(s, "_discrete_idx", _nin, _nco);
        _popsize = CmaPickle.Int(s, "_popsize");
        if (_popsize <= 0)
            throw CmaPickle.Mistyped(s, "_popsize", "a positive int");
        _mu = CmaPickle.Int(s, "_mu");
        _muEff = CmaPickle.Float(s, "_mu_eff");
        _c1 = CmaPickle.Float(s, "_c1");
        _cmu = CmaPickle.Float(s, "_cmu");
        _weights = CmaPickle.Vector(s, "_weights", _popsize);
        _g = CmaPickle.Int(s, "_g");
        if (s.Get("_rng") is not NpRandomState rs)
            throw CmaPickle.Mistyped(s, "_rng", "a numpy RandomState");
        _rng = np.random.RandomState();
        // numpy refuses a position outside 0..624 and a has_gauss other than 0/1 on unpickling; so does this reader,
        // since a wrong position would index the key out of range on the next draw.
        if (rs.Pos is < 0 or > 624 || rs.HasGauss is not (0 or 1))
            throw CmaPickle.Mistyped(s, "_rng", "an MT19937 state with pos in 0..624 and has_gauss 0 or 1");
        _rng.set_state(new NativeRandomState((uint[])rs.Key.Clone(), (int)rs.Pos, (int)rs.HasGauss, rs.Gauss));
        _rngAtLoad = _rng.get_state();

        if (_useInteger)
        {
            int width = s.Get("_z_space") is NpArray { Shape: { Length: 2 } zShape } ? zShape[1] : 0;
            if (width < 2)
                throw CmaPickle.Mistyped(s, "_z_space", "a float64 grid of at least two values a row");
            _zSpace = CmaPickle.Matrix(s, "_z_space", _nin, width);
            _zLim = CmaPickle.Matrix(s, "_z_lim", _nin, width - 1);
            _alpha = CmaPickle.Float(s, "_alpha");
            _pmut = CmaPickle.Vector(s, "_pmut", _nin);
            _intSucc = s.Get("_int_succ") is NpArray { Bools: { } succ, Shape: { Length: 1 } succShape } && succShape[0] == _nin
                ? (bool[])succ.Clone()
                : throw CmaPickle.Mistyped(s, "_int_succ", string.Create(CultureInfo.InvariantCulture,
                    $"a bool array of shape ({_nin},)"));
        }

        if (_useGaussian)
        {
            _xSpace = _useContinuous ? CmaPickle.Matrix(s, "_x_space", _nco, 2) : null;
            _mean = CmaPickle.Vector(s, "_mean", _nmi);
            _sigma = CmaPickle.Float(s, "_sigma");
            _sigmaIsNumpy = CmaPickle.IsNumpy(s, "_sigma");
            _c = CmaPickle.Matrix(s, "_C", _nmi, _nmi);
            _d = CmaPickle.OptionalVector(s, "_D", _nmi);
            _b = CmaPickle.OptionalMatrix(s, "_B", _nmi, _nmi);
            // Both halves of the eigendecomposition cache or neither: EigenDecomposition trusts it only whole.
            if (_d is null || _b is null)
            {
                _d = null;
                _b = null;
            }
            _cm = CmaPickle.Float(s, "_cm");
            _cSigma = CmaPickle.Float(s, "_c_sigma");
            _dSigma = CmaPickle.Float(s, "_d_sigma");
            _cc = CmaPickle.Float(s, "_cc");
            _chiN = CmaPickle.Float(s, "_chi_n");
            _pSigma = CmaPickle.Vector(s, "_p_sigma", _nmi);
            _pc = CmaPickle.Vector(s, "_pc", _nmi);
            _a = CmaPickle.Vector(s, "_A", _nmi);
            _minEigenvalue = CmaPickle.Float(s, "_min_eigenvalue");
            _iqhistTerm = CmaPickle.Int(s, "_iqhist_term");
            if (s.Get("_iqhist_values") is not List<object?> history)
                throw CmaPickle.Mistyped(s, "_iqhist_values", "a list");
            // One box per scalar object: a scalar the pickle references twice (one object in Python) stays one box.
            var boxes = new Dictionary<object, IqValue>(ReferenceEqualityComparer.Instance);
            foreach (object? item in history)
            {
                if (item is not NpFloat64 scalar)
                    throw CmaPickle.Mistyped(s, "_iqhist_values", "a list of numpy float64 scalars");
                if (!boxes.TryGetValue(scalar, out IqValue? box))
                    boxes[scalar] = box = new IqValue(scalar.Value);
                _iqhistValues.Add(box);
            }
            _tolx = CmaPickle.Float(s, "_tolx");
            _tolxup = CmaPickle.Float(s, "_tolxup");
            _tolfun = CmaPickle.Float(s, "_tolfun");
            _tolconditioncov = CmaPickle.Float(s, "_tolconditioncov");
            _funhistTerm = CmaPickle.Int(s, "_funhist_term");
            _funhistValues = CmaPickle.Vector(s, "_funhist_values", 2 * _funhistTerm);
        }

        if (_useCategorical)
        {
            long[] k = CmaPickle.Int64Vector(s, "_K", _nca);
            _k = k.Select(v => v >= 2 && v <= int.MaxValue ? (int)v : throw CmaPickle.Mistyped(s, "_K", "category counts of at least 2")).ToArray();
            _kmax = (int)IntScalar(s, "_Kmax");
            if (_kmax != _k.Max())
                throw CmaPickle.Mistyped(s, "_Kmax", "the largest category count");
            _q = CmaPickle.Matrix(s, "_q", _nca, _kmax);
            _qmin = CmaPickle.Vector(s, "_qmin", _nca);
            _paramSum = IntScalar(s, "_param_sum");
            _alphaSnr = CmaPickle.Float(s, "_alpha_snr");
            _deltaInit = CmaPickle.Float(s, "_delta_init");
            _bigDelta = CmaPickle.Float(s, "_Delta");
            _bigDeltaIsNumpy = CmaPickle.IsNumpy(s, "_Delta");
            _bigDeltaMax = CmaPickle.Float(s, "_Delta_max");
            _gamma = CmaPickle.Float(s, "_gamma");
            _gammaIsNumpy = CmaPickle.IsNumpy(s, "_gamma");
            _s = CmaPickle.Vector(s, "_s", checked((int)_paramSum));
            _delta = CmaPickle.Float(s, "_delta");
            _deltaIsNumpy = CmaPickle.IsNumpy(s, "_delta");
            _eps = CmaPickle.Float(s, "_eps");
            _epsIsNumpy = CmaPickle.IsNumpy(s, "_eps");
        }
    }

    /// <summary>Reads a non-negative Python int attribute (a variable count).</summary>
    /// <param name="s">The unpickled instance.</param>
    /// <param name="key">The attribute name.</param>
    /// <returns>The value.</returns>
    /// <exception cref="ValueError">The attribute is missing, not an int, or negative.</exception>
    private static int NonNegative(PyInstance s, string key)
    {
        int v = CmaPickle.Int(s, key);
        return v >= 0 ? v : throw CmaPickle.Mistyped(s, key, "a non-negative int");
    }

    /// <summary>Reads an int64 index array that must be <c>np.arange(offset, offset + length)</c>, as cmaes builds it.</summary>
    /// <param name="s">The unpickled instance.</param>
    /// <param name="key">The attribute name.</param>
    /// <param name="length">The number of indices.</param>
    /// <param name="offset">The first index.</param>
    /// <returns>The indices.</returns>
    /// <exception cref="ValueError">The attribute is missing, misshapen, or not that range.</exception>
    private static int[] Indices(PyInstance s, string key, int length, int offset)
    {
        long[] raw = CmaPickle.Int64Vector(s, key, length);
        var idx = new int[length];
        for (int i = 0; i < length; i++)
            idx[i] = raw[i] == offset + i
                ? offset + i
                : throw CmaPickle.Mistyped(s, key,
                    string.Create(CultureInfo.InvariantCulture, $"np.arange({offset}, {offset + length})"));
        return idx;
    }

    /// <summary>Reads a numpy int64 scalar attribute (the reader gives it as a Python int).</summary>
    /// <param name="s">The unpickled instance.</param>
    /// <param name="key">The attribute name.</param>
    /// <returns>The value.</returns>
    /// <exception cref="ValueError">The attribute is missing or not an integer.</exception>
    private static long IntScalar(PyInstance s, string key) => s.Get(key) switch
    {
        long v => v,
        NpInt64 v => v.Value,
        _ => throw CmaPickle.Mistyped(s, key, "an int64"),
    };
}
