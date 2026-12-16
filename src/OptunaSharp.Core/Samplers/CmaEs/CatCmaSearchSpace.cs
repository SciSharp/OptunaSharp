using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;

namespace OptunaSharp.Samplers.CmaEs;

/// <summary>
///     How <see cref="CmaEsSampler" /> hands a search space with categorical parameters to <see cref="CatCmaWm" />
///     and reads its solutions back: the mapping of OptunaHub's <c>samplers/catcmawm</c> CatCmawmSampler at registry
///     commit 403c2a27 (2026-10-07), which the sampler reproduces trial for trial.
/// </summary>
/// <remarks>
///     <para>
///         <b>The split.</b> A float without a step is continuous (<c>x_space</c>, its bounds in log space when
///         <c>log=True</c>); an integer, or a float with a step, is a grid of every value it can take (<c>z_space</c>,
///         log values for a log integer), which CatCMAwM's margin keeps from collapsing; a categorical parameter is one
///         categorical distribution over its choices (<c>c_space</c>). Each kind keeps the search space's order, which is
///         Optuna's intersection space sorted by name.
///     </para>
///     <para>
///         <b>Footgun: grids live in the stored state.</b> CatCMAwM pads every grid to the longest one and pickles the
///         padded grid and its thresholds, and the sampler stores that pickle once per generation (Optuna's scheme), so
///         a wide integer range costs memory and storage on every generation: about 16 bytes × integer parameters ×
///         the longest grid. A space whose padded grid would exceed <see cref="MaxGridCells" /> cells is refused here
///         (<see cref="TryCreate" />), and the sampler samples it as Optuna does instead; the reference sampler has no
///         such limit and runs out of memory on, for example, <c>suggest_int("seed", 0, 2**31)</c>.
///     </para>
/// </remarks>
internal sealed class CatCmaSearchSpace
{
    /// <summary>
    ///     The most padded grid cells (integer-like parameters × the longest grid) a learned space may have: 65,536
    ///     cells, about 1 MiB of pickled grid and thresholds in every stored generation.
    /// </summary>
    internal const long MaxGridCells = 1L << 16;

    /// <summary>The continuous parameters (floats without a step), in search-space order.</summary>
    private readonly (string Name, FloatDistribution Distribution)[] _continuous;

    /// <summary>The gridded parameters (integers and floats with a step), in search-space order.</summary>
    private readonly (string Name, BaseDistribution Distribution)[] _gridded;

    /// <summary>The categorical parameters, in search-space order.</summary>
    private readonly (string Name, CategoricalDistribution Distribution)[] _categorical;

    /// <summary>Holds a validated split; built only by <see cref="TryCreate" />.</summary>
    /// <param name="continuous">The continuous parameters.</param>
    /// <param name="gridded">The gridded parameters.</param>
    /// <param name="categorical">The categorical parameters.</param>
    private CatCmaSearchSpace(
        (string, FloatDistribution)[] continuous,
        (string, BaseDistribution)[] gridded,
        (string, CategoricalDistribution)[] categorical)
    {
        _continuous = continuous;
        _gridded = gridded;
        _categorical = categorical;

        if (_continuous.Length > 0)
        {
            XSpace = new double[_continuous.Length, 2];
            for (int i = 0; i < _continuous.Length; i++)
            {
                FloatDistribution d = _continuous[i].Distribution;
                // math.log of each bound for log=True, the bounds as they are otherwise (the reference's float_bounds).
                XSpace[i, 0] = d.Log ? Math.Log(d.Low) : d.Low;
                XSpace[i, 1] = d.Log ? Math.Log(d.High) : d.High;
            }
        }
        ZSpace = _gridded.Length > 0 ? _gridded.Select(g => GridOf(g.Distribution)).ToArray() : null;
        CSpace = _categorical.Select(c => c.Distribution.Choices.Count).ToArray();
    }

    /// <summary>The continuous bounds, one <c>[low, high]</c> row per continuous parameter; null without any.</summary>
    internal double[,]? XSpace { get; }

    /// <summary>The grids, one row of every value per gridded parameter; null without any.</summary>
    internal double[][]? ZSpace { get; }

    /// <summary>The number of choices of each categorical parameter.</summary>
    internal int[] CSpace { get; }

    /// <summary>
    ///     Splits a search space as the reference sampler does, unless its grids are too large for CatCMAwM's state.
    /// </summary>
    /// <param name="searchSpace">The relative search space: float, integer and categorical distributions, none single-valued.</param>
    /// <param name="space">The split, or null when refused.</param>
    /// <param name="refusal">Why the space was refused (the widest grid and the padded total), or null.</param>
    /// <returns>Whether the space can be learned.</returns>
    /// <exception cref="ArgumentException">A distribution is neither a float, an integer nor a categorical distribution.</exception>
    internal static bool TryCreate(
        OrderedDict<string, BaseDistribution> searchSpace, out CatCmaSearchSpace? space, out string? refusal)
    {
        var continuous = new List<(string, FloatDistribution)>();
        var gridded = new List<(string, BaseDistribution)>();
        var categorical = new List<(string, CategoricalDistribution)>();
        foreach (var (name, distribution) in searchSpace)
        {
            switch (distribution)
            {
                case FloatDistribution f when f.Step is null:
                    continuous.Add((name, f));
                    break;
                case FloatDistribution or IntDistribution:
                    gridded.Add((name, distribution));
                    break;
                case CategoricalDistribution c:
                    categorical.Add((name, c));
                    break;
                default:
                    throw new ArgumentException(
                        $"CmaEsSampler cannot learn the parameter `{name}`: {distribution.GetType().Name} is not a float, " +
                        "integer or categorical distribution.", nameof(searchSpace));
            }
        }

        // Measure the padded grid before building any row: a refused space must not allocate its grid (2**31 values).
        string widest = "";
        long longest = 0;
        foreach (var (name, distribution) in gridded)
        {
            long length = GridLength(distribution);
            if (length > longest)
            {
                longest = length;
                widest = name;
            }
        }
        // Double arithmetic: the product of two counts can exceed long's range, and only the comparison matters.
        double cells = (double)gridded.Count * longest;
        if (cells > MaxGridCells)
        {
            space = null;
            refusal = string.Create(CultureInfo.InvariantCulture,
                $"the integer-like parameter `{widest}` takes {longest:N0} values, and CatCMA with margin would " +
                $"store {cells:N0} padded grid cells ({gridded.Count} parameters × {longest:N0}) in every generation's " +
                $"state, more than its limit of {MaxGridCells:N0}");
            return false;
        }

        space = new CatCmaSearchSpace(continuous.ToArray(), gridded.ToArray(), categorical.ToArray());
        refusal = null;
        return true;
    }

    /// <summary>
    ///     Whether a restored optimizer was built for this space's shape (Optuna's dimension check, per kind): the same
    ///     numbers of continuous and gridded parameters and the same choice counts.
    /// </summary>
    /// <param name="optimizer">The optimizer restored from the latest stored state.</param>
    /// <returns>False after the space changed under the study (a dynamic search space).</returns>
    internal bool Fits(CatCmaWm optimizer)
        => optimizer.NContinuous == _continuous.Length
           && optimizer.NInteger == _gridded.Length
           && optimizer.Categories.SequenceEqual(CSpace);

    /// <summary>
    ///     The parameter values of one solution, as the reference sampler returns them: each continuous value mapped back
    ///     from log space and clamped, each grid value rounded onto its integer step grid (or clamped, for a stepped
    ///     float), each categorical sample's first selected choice.
    /// </summary>
    /// <param name="solution">An asked solution.</param>
    /// <returns>Parameter name → value: <see cref="double" /> for floats, <see cref="long" /> for integers, the choice for categoricals.</returns>
    internal OrderedDict<string, object?> Untransform(CatCmaWm.Solution solution)
    {
        var values = new OrderedDict<string, object?>();
        for (int i = 0; i < _continuous.Length; i++)
            values[_continuous[i].Name] = UntransformX(solution.X![i], _continuous[i].Distribution);
        for (int i = 0; i < _gridded.Length; i++)
            values[_gridded[i].Name] = UntransformZ(solution.Z![i], _gridded[i].Distribution);
        bool[,]? c = solution.C;  // null without categoricals (a numeric-only space under catCmaEverySpace): no row to read
        for (int i = 0; i < _categorical.Length; i++)
        {
            // numpy's argmax of a bool row: the first true column, or 0 when the row has none (a draw that the
            // rounded cumulative probabilities left unselected).
            int argmax = 0;
            for (int j = 0; j < c.GetLength(1); j++)
                if (c[i, j])
                {
                    argmax = j;
                    break;
                }
            values[_categorical[i].Name] = _categorical[i].Distribution.ToExternalRepr(argmax);
        }
        return values;
    }

    /// <summary>
    ///     The reference's <c>_grid_of</c>: every value an integer takes (<c>range(low, high + step, step)</c>, as
    ///     <c>math.log</c> of each for a log integer), or every value a stepped float takes
    ///     (<c>low + i * step</c> for <c>i</c> up to <c>round((high - low) / step)</c>).
    /// </summary>
    /// <param name="distribution">An integer distribution, or a float distribution with a step.</param>
    /// <returns>The grid, ascending.</returns>
    /// <exception cref="ArgumentException">The distribution is neither.</exception>
    internal static double[] GridOf(BaseDistribution distribution)
    {
        long length = GridLength(distribution);
        var grid = new double[length];
        switch (distribution)
        {
            case IntDistribution d:
                for (long i = 0; i < length; i++)
                {
                    long v = d.Low + i * d.Step;
                    // Optuna allows log only with step 1, so the log grid is ln of consecutive integers.
                    grid[i] = d.Log ? Math.Log(v) : v;
                }
                break;
            case FloatDistribution { Step: { } step } f:
                for (long i = 0; i < length; i++)
                    grid[i] = f.Low + i * step;  // Python: low + i * step, the int i promoted to float first
                break;
        }
        return grid;
    }

    /// <summary>The number of values in a parameter's grid, computed without building it.</summary>
    /// <param name="distribution">An integer distribution, or a float distribution with a step.</param>
    /// <returns>The grid's length.</returns>
    /// <exception cref="ArgumentException">The distribution is neither.</exception>
    private static long GridLength(BaseDistribution distribution) => distribution switch
    {
        // Optuna snaps high onto the step grid at construction, so range(low, high + step, step) ends at high.
        IntDistribution d => (d.High - d.Low) / d.Step + 1,
        // int(round(x)): Python's round is half-to-even, as Math.Round's default.
        FloatDistribution { Step: { } step } f => (long)Math.Round((f.High - f.Low) / step) + 1,
        _ => throw new ArgumentException($"{distribution.GetType().Name} has no grid.", nameof(distribution)),
    };

    /// <summary>
    ///     The reference's <c>_untransform_x</c>: <c>math.exp</c> back from log space, then
    ///     <c>min(max(value, low), high)</c> with Python's argument order (NaN passes through both).
    /// </summary>
    /// <param name="value">The continuous coordinate (already clipped to its bounds by CatCMAwM).</param>
    /// <param name="distribution">The float distribution.</param>
    /// <returns>The parameter value.</returns>
    private static double UntransformX(double value, FloatDistribution distribution)
    {
        double external = distribution.Log ? Math.Exp(value) : value;
        double above = distribution.Low > external ? distribution.Low : external;  // max(external, low)
        return distribution.High < above ? distribution.High : above;              // min(..., high)
    }

    /// <summary>
    ///     The reference's <c>_untransform_z</c>: an integer is rounded half to even (after <c>math.exp</c> for a log
    ///     integer), moved down onto its step grid with Python's floor modulo, and clamped; a stepped float is clamped.
    /// </summary>
    /// <param name="value">The grid value CatCMAwM chose.</param>
    /// <param name="distribution">An integer distribution, or a float distribution with a step.</param>
    /// <returns>A <see cref="long" /> for an integer, a <see cref="double" /> for a stepped float.</returns>
    /// <exception cref="ArgumentException">The distribution is neither.</exception>
    private static object UntransformZ(double value, BaseDistribution distribution)
    {
        switch (distribution)
        {
            case IntDistribution d:
            {
                long external = (long)Math.Round(d.Log ? Math.Exp(value) : value);
                // Python's % takes the divisor's sign; the step is positive, so this is a floor modulo.
                long offset = (external - d.Low) % d.Step;
                if (offset < 0)
                    offset += d.Step;
                external -= offset;
                long above = d.Low > external ? d.Low : external;
                return d.High < above ? d.High : above;
            }
            case FloatDistribution f:
            {
                double above = f.Low > value ? f.Low : value;
                return f.High < above ? f.High : above;
            }
            default:
                throw new ArgumentException($"{distribution.GetType().Name} has no grid.", nameof(distribution));
        }
    }
}
