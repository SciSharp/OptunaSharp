using System;
using System.Collections.Generic;
using System.Threading;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;

namespace OptunaSharp.Internal;

/// <summary>
///     Transform a search space and parameter configurations to continuous space.
///     Port of <c>optuna/_transform.py: _SearchSpaceTransform</c> — the numeric boundary of the
///     whole system.
///
///     The search space bounds and parameter configurations are represented as float64 arrays
///     and transformed into continuous space. Bounds and parameters associated with categorical
///     distributions are one-hot encoded. Parameter configurations in this space can additionally
///     be untransformed, or mapped back to the original space.
/// </summary>
/// <remarks>
///     <c>transformLog</c> and <c>transformStep</c> are useful for constructing bounds and
///     parameters without any actual transformations by setting those arguments to <c>false</c>.
///     This is needed for e.g. the hyperparameter importance assessments.
///     Parameter values are not scaled to the unit cube unless <c>transform01</c> is set.
/// </remarks>
internal sealed class SearchSpaceTransform
{
    private readonly double[,] _rawBounds;
    private readonly int[]? _widths;
    private long[][]? _columnToEncodedColumns;
    private long[]? _encodedColumnToColumn;
    private readonly OrderedDict<string, BaseDistribution> _searchSpace;
    private readonly bool _transformLog;
    private readonly bool _transform01;

    /// <summary>Builds the encoded parameter-column layout and transformed bounds for one ordered search space.</summary>
    /// <param name="searchSpace">The parameter distributions in the column order used by the transform or model.</param>
    /// <param name="transformLog">Whether logarithmic distributions are mapped through their natural logarithm.</param>
    /// <param name="transformStep">Whether discrete bounds are expanded by half a step before normalization.</param>
    /// <param name="transform01">Whether transformed numerical coordinates are rescaled to the unit interval.</param>
    public SearchSpaceTransform(
        OrderedDict<string, BaseDistribution> searchSpace,
        bool transformLog = true,
        bool transformStep = true,
        bool transform01 = false)
    {
        (_rawBounds, _widths) = TransformSearchSpace(searchSpace, transformLog, transformStep);
        _searchSpace = searchSpace;
        _transformLog = transformLog;
        _transform01 = transform01;
    }

    /// <summary>Constructed bounds from the given search space, shape <c>(n_bounds, 2)</c>, float64.</summary>
    public NDArray Bounds => np.array(BoundsValues());

    /// <summary>Fresh managed bounds for optimizers that retain their own box.</summary>
    /// <returns>
    ///     A new matrix with one lower and upper bound per encoded coordinate, using the unit interval when
    ///     normalization is enabled.
    /// </returns>
    internal double[,] BoundsValues()
    {
        if (!_transform01)
            return (double[,])_rawBounds.Clone();

        int n = _rawBounds.GetLength(0);
        var bounds = new double[n, 2];
        for (int i = 0; i < n; i++)
            bounds[i, 1] = 1.0;
        return bounds;
    }

    /// <summary>Coordinate-wise bounds for optimizers that clamp their own candidates.</summary>
    /// <returns>Separate lower and upper arrays in encoded coordinate order, including any one-hot columns.</returns>
    internal (double[] Lower, double[] Upper) BoundsVectors()
    {
        int n = _rawBounds.GetLength(0);
        var lower = new double[n];
        var upper = new double[n];
        if (_transform01)
            Array.Fill(upper, 1.0);
        else
            for (int i = 0; i < n; i++)
            {
                lower[i] = _rawBounds[i, 0];
                upper[i] = _rawBounds[i, 1];
            }
        return (lower, upper);
    }
    /// <summary>Raw (untransformed-to-unit-cube) bounds, shape <c>(n_bounds, 2)</c>.</summary>
    internal double[,] RawBounds => _rawBounds;

    // Samplers walk consecutive encoded columns directly. Importance evaluators ask for one
    // of these maps. Build only the map requested, from the layout at construction time.
    /// <summary>Mapping from original parameter column index to encoded column indices.</summary>
    public IReadOnlyList<long[]> ColumnToEncodedColumns =>
        LazyInitializer.EnsureInitialized(ref _columnToEncodedColumns, BuildColumnGroups);

    /// <summary>Mapping from encoded column index to original parameter column index.</summary>
    public long[] EncodedColumnToColumn =>
        LazyInitializer.EnsureInitialized(ref _encodedColumnToColumn, BuildColumnIndices);

    /// <summary>Groups the encoded coordinates belonging to each original parameter.</summary>
    /// <returns>
    ///     One array per parameter in search-space order, with consecutive indices for categorical choices.
    /// </returns>
    private long[][] BuildColumnGroups()
    {
        var groups = new long[_widths?.Length ?? _rawBounds.GetLength(0)][];
        int index = 0;
        for (int column = 0; column < groups.Length; column++)
        {
            var group = new long[_widths?[column] ?? 1];
            for (int i = 0; i < group.Length; i++)
                group[i] = index++;
            groups[column] = group;
        }
        return groups;
    }

    /// <summary>Builds the reverse mapping from encoded coordinates to original parameters.</summary>
    /// <returns>
    ///     An original column index for every encoded coordinate. One-hot choices share their parameter's index.
    /// </returns>
    private long[] BuildColumnIndices()
    {
        var indices = new long[_rawBounds.GetLength(0)];
        int index = 0;
        for (int column = 0; index < indices.Length; column++)
        {
            int width = _widths?[column] ?? 1;
            for (int i = 0; i < width; i++)
                indices[index++] = column;
        }
        return indices;
    }

    /// <summary>
    ///     Transform a parameter configuration from actual values to continuous space.
    /// </summary>
    /// <param name="parameters">A parameter configuration to transform.</param>
    /// <returns>A 1-dimensional float64 array holding the transformed parameters; the caller owns it and should dispose it.</returns>
    /// <remarks>
    ///     A caller that only needs the values should call <see cref="TransformValues" />: this overload wraps the same
    ///     values in a NumSharp array, which waits for the finalizer when it is not disposed (plan 14).
    /// </remarks>
    /// <exception cref="NumSharp.TypeError">A numerical parameter value is not a real number.</exception>
    /// <exception cref="ArgumentException">A parameter of the search space is missing from <paramref name="parameters" /> (Optuna's assertion message).</exception>
    public NDArray Transform(IReadOnlyDictionary<string, object?> parameters)
        => np.array(TransformValues(parameters));

    /// <summary>
    ///     Transform a parameter configuration from actual values to continuous space, as a managed array: the values
    ///     <see cref="Transform" /> returns, without the NumSharp array around them.
    /// </summary>
    /// <param name="parameters">A parameter configuration holding every parameter of the search space.</param>
    /// <returns>A new array of the transformed parameters, one entry per encoded column (one-hot columns for categoricals).</returns>
    /// <exception cref="NumSharp.TypeError">A numerical parameter value is not a real number.</exception>
    /// <exception cref="ArgumentException">
    ///     A parameter of the search space is missing from <paramref name="parameters" />: "Parameter configuration must
    ///     contain all distributions.", Optuna's assertion message (its <c>AssertionError</c> maps to this type here, as
    ///     cmaes' assertions do). CMA-ES with an <c>x0</c> that lacks a parameter reaches it (QA-83).
    /// </exception>
    internal double[] TransformValues(IReadOnlyDictionary<string, object?> parameters)
    {
        var transParams = new double[_rawBounds.GetLength(0)];
        TransformInto(parameters, transParams);
        return transParams;
    }

    /// <summary>Fill a row of encoded coordinates in the same order as <see cref="TransformValues"/>.</summary>
    /// <param name="parameters">External values for every parameter in the search space.</param>
    /// <param name="transParams">
    ///     Destination with exactly one slot per encoded coordinate, including every categorical choice.
    /// </param>
    /// <exception cref="System.ArgumentException">A parameter required by the search space is missing.</exception>
    internal void TransformInto(IReadOnlyDictionary<string, object?> parameters, Span<double> transParams)
    {
        int n = _rawBounds.GetLength(0);
        System.Diagnostics.Debug.Assert(transParams.Length == n);
        if (_widths is not null)
            transParams.Clear();

        int boundIdx = 0;
        foreach (var (name, distribution) in _searchSpace)
        {
            // Optuna's `assert name in params, ...` as a real check: Debug.Assert vanished from Release builds, so a missing
            // parameter escaped as KeyNotFoundException, which names the key but not the cause (QA-83).
            if (!parameters.TryGetValue(name, out var param))
                throw new ArgumentException("Parameter configuration must contain all distributions.");

            if (distribution is CategoricalDistribution categorical)
            {
                int choiceIdx = (int)categorical.ToInternalRepr(param);
                transParams[boundIdx + choiceIdx] = 1;
                boundIdx += categorical.Choices.Count;
            }
            else
            {
                transParams[boundIdx] = TransformNumericalParam(
                    PyFloatValue(param), distribution, _transformLog);
                boundIdx += 1;
            }
        }

        if (_transform01)
        {
            for (int i = 0; i < n; i++)
            {
                bool single = _rawBounds[i, 0] == _rawBounds[i, 1];
                if (single)
                    transParams[i] = 0.5;
                else
                    transParams[i] = (transParams[i] - _rawBounds[i, 0]) / (_rawBounds[i, 1] - _rawBounds[i, 0]);
            }
        }

    }

    /// <summary>
    ///     Untransform a parameter configuration from continuous space to actual values.
    /// </summary>
    /// <param name="transParams">A 1-dimensional array in the transformed space; any numeric dtype, read as float64.</param>
    /// <returns>An untransformed parameter configuration keyed by parameter name.</returns>
    /// <remarks>
    ///     Reads the values through NumPy's <c>astype(float64)</c> copy, which is disposed here, then untransforms them as
    ///     <see cref="UntransformValues" /> does. A caller holding a managed float64 array should call that
    ///     overload directly and skip the NumSharp copy.
    /// </remarks>
    public OrderedDict<string, object?> Untransform(NDArray transParams)
    {
        System.Diagnostics.Debug.Assert(transParams.shape.Length == 1 && transParams.shape[0] == _rawBounds.GetLength(0));

        // astype copies by default, so the copy is this method's to dispose; left alone it would survive a collection on
        // the finalization queue (plan 14).
        double[] values;
        using (NDArray asFloat64 = transParams.astype(np.float64))
            values = asFloat64.ToArray<double>();
        return UntransformValues(values);
    }

    /// <summary>
    ///     Untransform a parameter configuration from continuous space to actual values, reading float64 values directly:
    ///     the result <see cref="Untransform(NDArray)" /> gives for the same values, without a NumSharp array.
    /// </summary>
    /// <param name="transParams">One value per encoded column, in the transformed space; not modified.</param>
    /// <returns>An untransformed parameter configuration keyed by parameter name, in search-space order.</returns>
    /// <exception cref="System.InvalidOperationException">A distribution of the search space is not supported (cannot happen for a transform this class built).</exception>
    internal OrderedDict<string, object?> UntransformValues(ReadOnlySpan<double> transParams)
    {
        var parameters = new OrderedDict<string, object?>(_searchSpace.Count);
        UntransformInto(transParams, parameters);
        return parameters;
    }

    /// <summary>Append the decoded columns to a child that may already hold its categorical parameters.</summary>
    /// <param name="transParams">One encoded coordinate per bound, including any one-hot columns.</param>
    /// <param name="parameters">Destination for decoded values keyed by the original parameter names.</param>
    internal void UntransformInto(ReadOnlySpan<double> transParams, OrderedDict<string, object?> parameters)
    {
        System.Diagnostics.Debug.Assert(transParams.Length == _rawBounds.GetLength(0));
        int index = 0;
        foreach (var (name, distribution) in _searchSpace)
        {
            // Strict comparison keeps the first maximum of each one-hot group. Scale
            // each coordinate only when read, in the same order as the old scaled array.
            double value = Unscale(transParams[index], index);
            if (distribution is CategoricalDistribution categorical)
            {
                int width = categorical.Choices.Count;
                int argmax = 0;
                for (int i = 1; i < width; i++)
                {
                    double candidate = Unscale(transParams[index + i], index + i);
                    if (candidate > value)
                    {
                        value = candidate;
                        argmax = i;
                    }
                }
                parameters[name] = categorical.ToExternalRepr(argmax);
                index += width;
            }
            else
            {
                parameters[name] = UntransformNumericalParam(value, distribution, _transformLog);
                index++;
            }
        }
    }

    /// <summary>Reverses unit-interval normalization for one encoded coordinate.</summary>
    /// <param name="value">Coordinate before decoding the distribution.</param>
    /// <param name="index">Row of the original bounds matrix.</param>
    /// <returns>
    ///     The coordinate mapped back to its bounds, or the input unchanged if normalization is disabled.
    /// </returns>
    private double Unscale(double value, int index) => _transform01
        ? _rawBounds[index, 0] + value * (_rawBounds[index, 1] - _rawBounds[index, 0])
        : value;

    /// <summary>Python <c>_transform_search_space</c>. All widths are one unless a categorical expands.</summary>
    /// <param name="searchSpace">Distributions in the order in which the optimizer will see their coordinates.</param>
    /// <param name="transformLog">Whether to express logarithmic distributions in log space.</param>
    /// <param name="transformStep">Whether to extend discrete bounds by the corresponding half steps.</param>
    /// <returns>
    ///     Encoded lower and upper bounds and the width of each parameter, with null widths when all parameters
    ///     use one column.
    /// </returns>
    private static (double[,] Bounds, int[]? Widths) TransformSearchSpace(
        OrderedDict<string, BaseDistribution> searchSpace, bool transformLog, bool transformStep)
    {
        System.Diagnostics.Debug.Assert(searchSpace.Count > 0, "Cannot transform if no distributions are given.");

        int nBounds = 0;
        foreach (var (_, d) in searchSpace)
            nBounds += d is CategoricalDistribution c ? c.Choices.Count : 1;

        var bounds = new double[nBounds, 2];
        int[]? widths = nBounds == searchSpace.Count ? null : new int[searchSpace.Count];
        int index = 0, column = 0;
        foreach (var (_, distribution) in searchSpace)
        {
            int width = 1;
            if (distribution is CategoricalDistribution categorical)
            {
                width = categorical.Choices.Count;
                for (int i = 0; i < width; i++)
                    bounds[index + i, 1] = 1;
            }
            else
            {
                (bounds[index, 0], bounds[index, 1]) = NumericalBounds(distribution, transformLog, transformStep);
            }
            if (widths is not null)
                widths[column] = width;
            index += width;
            column++;
        }
        return (bounds, widths);
    }

    /// <summary>
    ///     The transformed bounds row of one numerical distribution, exactly as <c>_transform_search_space</c> builds it: a
    ///     float's (log-transformed) ends, widened by half a step when it has one; an int's ends widened by half a step,
    ///     before the logarithm on the log kind and after it otherwise.
    /// </summary>
    /// <param name="distribution">A <see cref="FloatDistribution" /> or an <see cref="IntDistribution" />.</param>
    /// <param name="transformLog">Whether logarithmic distributions are mapped through their natural logarithm.</param>
    /// <param name="transformStep">Whether discrete bounds are expanded by half a step.</param>
    /// <returns>The row's lower and upper bound.</returns>
    /// <exception cref="System.InvalidOperationException">The distribution is categorical (one-hot encoded instead) or of an unsupported type.</exception>
    /// <remarks>
    ///     Shared by the transform's own layout and by <see cref="OptunaSharp.Samplers.RandomSampler" />'s one-parameter draw,
    ///     which skips building a transform per suggestion: one expression, so both get the same bits by construction.
    /// </remarks>
    internal static (double Low, double High) NumericalBounds(BaseDistribution distribution, bool transformLog, bool transformStep)
    {
        switch (distribution)
        {
            case FloatDistribution floatDist:
                if (floatDist.Step is not null)
                {
                    double halfStep = transformStep ? 0.5 * floatDist.Step.Value : 0.0;
                    return (TransformNumericalParam(floatDist.Low, floatDist, transformLog) - halfStep,
                        TransformNumericalParam(floatDist.High, floatDist, transformLog) + halfStep);
                }
                return (TransformNumericalParam(floatDist.Low, floatDist, transformLog),
                    TransformNumericalParam(floatDist.High, floatDist, transformLog));
            case IntDistribution intDist:
            {
                double halfStep = transformStep ? 0.5 * intDist.Step : 0.0;
                if (intDist.Log)
                    return (TransformNumericalParam(intDist.Low - halfStep, intDist, transformLog),
                        TransformNumericalParam(intDist.High + halfStep, intDist, transformLog));
                return (TransformNumericalParam(intDist.Low, intDist, transformLog) - halfStep,
                    TransformNumericalParam(intDist.High, intDist, transformLog) + halfStep);
            }
            case CategoricalDistribution:
                throw new InvalidOperationException("Should not reach. Should be one-hot encoded.");
            default:
                throw new InvalidOperationException("Should not reach. Unexpected distribution.");
        }
    }

    /// <summary>Python <c>_transform_numerical_param</c>.</summary>
    /// <param name="param">The parameter name to look up in trial data.</param>
    /// <param name="distribution">The distribution defining the external value's numeric support and scale.</param>
    /// <param name="transformLog">Whether logarithmic distributions are mapped through their natural logarithm.</param>
    /// <returns>The external numerical value in linear or log-transformed coordinates.</returns>
    /// <exception cref="System.InvalidOperationException">The distribution is categorical or is not a supported numerical distribution.</exception>
    internal static double TransformNumericalParam(double param, BaseDistribution distribution, bool transformLog)
        => distribution switch
        {
            CategoricalDistribution => throw new InvalidOperationException("Should not reach. Should be one-hot encoded."),
            FloatDistribution f => f.Log && transformLog ? Math.Log(param) : param,
            IntDistribution i => i.Log && transformLog ? Math.Log(param) : param,
            _ => throw new InvalidOperationException("Should not reach. Unexpected distribution."),
        };

    /// <summary>
    ///     Maps one transformed numerical coordinate back to the external value a sampler hands to the
    ///     trial (Python <c>_untransform_numerical_param</c>): a boxed <see cref="double" /> for float
    ///     distributions or a boxed <see cref="long" /> for int distributions, always inside the
    ///     distribution's bounds so the suggested value passes the distribution's own containment check.
    /// </summary>
    /// <remarks>
    ///     The clamping is deliberately asymmetric, exactly as in Optuna 5.0.0: a log float is clipped to
    ///     <c>[low, nextafter(high, high - 1)]</c> (both ends), a plain float only has its upper end pulled
    ///     below <c>high</c>, a stepped float snaps to the grid inside <c>[low, high]</c>, and ints round
    ///     half-up (linear) or half-to-even (log) before clamping to <c>[low, high]</c>. A NaN coordinate
    ///     stays NaN on the float branches, matching <c>np.clip</c>/<c>min</c> in Python.
    /// </remarks>
    /// <param name="transParam">The scalar coordinate in the transformed numerical space.</param>
    /// <param name="distribution">The distribution defining the external value's numeric support and scale.</param>
    /// <param name="transformLog">Whether logarithmic distributions are mapped through their natural logarithm.</param>
    /// <returns>The external numeric value after inverse scaling, clipping, and grid rounding.</returns>
    /// <exception cref="System.InvalidOperationException">The distribution is categorical or is not a supported numerical distribution.</exception>
    internal static object UntransformNumericalParam(double transParam, BaseDistribution distribution, bool transformLog)
    {
        switch (distribution)
        {
            case CategoricalDistribution:
                throw new InvalidOperationException("Should not reach. Should be one-hot encoded.");
            case FloatDistribution f:
            {
                double param;
                if (f.Log)
                {
                    param = transformLog ? Math.Exp(transParam) : transParam;
                    // Optuna 5.0.0 (#6799) clamps BOTH ends here: exp(log(low)) rounds to one ULP below
                    // low for roughly a third of possible bounds (exp(log(1e-7)) == 9.999999999999994e-08),
                    // so a sample on the lower edge of the box — QMC's first Sobol point, a CMA-ES bound
                    // repair, a GA clip — would otherwise leave the distribution. Clip propagates NaN the
                    // way np.clip does, so a NaN coordinate still reaches the caller unchanged.
                    if (!f.Single())
                        param = MathUtil.Clip(param, f.Low, MathUtil.NextAfter(f.High, f.High - 1));
                }
                else if (f.Step is not null)
                {
                    // np.round: banker's rounding — Math.Round's default mode.
                    param = MathUtil.Clip(
                        Math.Round((transParam - f.Low) / f.Step.Value) * f.Step.Value + f.Low, f.Low, f.High);
                }
                else
                {
                    // Avoid computing the predecessor for interior values.
                    param = f.Single() || transParam < f.High
                        ? transParam
                        : Math.Min(transParam, MathUtil.NextAfter(f.High, f.High - 1));
                }
                return param;
            }
            case IntDistribution i:
            {
                long param;
                if (i.Log)
                {
                    if (transformLog)
                    {
                        // Python round(): banker's rounding to int.
                        param = (long)Math.Round(Math.Exp(transParam), MidpointRounding.ToEven);
                        param = Math.Min(Math.Max(param, i.Low), i.High);
                    }
                    else
                    {
                        param = (long)transParam;
                    }
                }
                else
                {
                    // Python: math.floor((t - low) / step + 0.5) — round half up.
                    long stepIndex = (long)Math.Floor((transParam - i.Low) / i.Step + 0.5);
                    param = stepIndex * i.Step + i.Low;
                    param = Math.Min(Math.Max(param, i.Low), i.High);
                }
                return param;
            }
            default:
                throw new InvalidOperationException("Should not reach. Unexpected distribution.");
        }
    }

    /// <summary>Returns the Python-compatible floating-point conversion of the external scalar.</summary>
    /// <param name="param">The parameter name to look up in trial data.</param>
    /// <returns>The Python-compatible floating-point conversion of the external scalar.</returns>
    /// <exception cref="NumSharp.TypeError">The external parameter cannot be converted with Python-compatible floating-point semantics.</exception>
    internal static double PyFloatValue(object? param)
    {
        if (!PyFloat.TryConvert(param, out double value))
            throw new NumSharp.TypeError($"must be real number, not {(param is null ? "NoneType" : param.GetType().Name)}");
        return value;
    }
}
