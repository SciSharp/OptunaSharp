#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript

// xNES with and without the box: the test behind paper audit PA-6 (docs/qa/PAPER_AUDIT.md).
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: xNES, §3.4, Algorithm 5; the paper's search space is unbounded)
//
// XnesSampler stalls on ill-conditioned ellipsoids in the box [-5, 5]^10 (examples/methods/snes/SnesRuns.cs). This
// file drives the internal XnesOptimizer directly, with the sampler's own start (the box centre, σ = 0.3, B = I, the
// Table 1 rates and population) in the unit box the sampler works in, on the two ellipsoids of SnesRuns.cs, seeds
// 0-9, 20,000 evaluations, three ways:
//   - "no box": candidates are evaluated where they are drawn, as in the paper;
//   - "clamp, tell drawn": each candidate is clamped to [0, 1]^10 for the evaluation and the optimizer is told the
//     drawn point with that value (what XnesSampler does since QA-91);
//   - "clamp, tell clamped": the same, but the optimizer is told the clamped point (XnesSampler before QA-91).
// It prints, as Markdown tables, the median best value [interquartile range] after 2,000, 5,000 and 20,000
// evaluations and the steps each mode dropped as non-finite, and writes the best-so-far curves (thinned to about 400
// points per run) to a CSV for draw_xnes.py. A dropped step is the optimizer's QA-91 warning ("dropped the update of
// generation ..."); the warnings are counted by a log handler of this file, not printed. The optimizer is internal,
// so the file builds as OptunaSharp's declared friend assembly (OptunaSharp.DotNetRunScript); it is a diagnostic,
// not an example of the public API. About 10 seconds.
//
//   Run:  dotnet run -c Release examples/methods/xnes/XnesBoxCheck.cs -- [out.csv]

using System.Globalization;
using OptunaSharp.Logging;
using OptunaSharp.Samplers.EvolutionStrategy;

// The dropped-update warnings are the last column: emitted (Warning), kept off the console (no default handler) and
// counted by DropCounter at the end of this file.
OptunaLogging.SetVerbosity(LogLevel.Warning);
OptunaLogging.DisableDefaultHandler();
var drops = new DropCounter();
OptunaLogging.AddHandler(drops);
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "xnes-box.csv");
var csvRows = new System.Collections.Concurrent.ConcurrentBag<string>();

const int Dim = 10, Seeds = 10, Evaluations = 20_000;
int[] budgets = { 2_000, 5_000, 20_000 };
double[,] rotation = RandomRotation(Dim, seed: 12345);   // SnesRuns.cs's rotation: the same problem

var problems = new (string Name, Func<double[], double> F)[]
{
    ("Separable ellipsoid", x => Ellipsoid(x)),
    ("Rotated ellipsoid", x => Ellipsoid(Rotate(rotation, x))),
};
string[] modes = { "no box", "clamp, tell drawn", "clamp, tell clamped" };
// the steps a mode takes over all seeds: whole generations of λ candidates, the last one run past the budget
int lambdaAtDim = XnesOptimizer.DefaultPopulationSize(Dim);
int stepsPerMode = Seeds * ((Evaluations + lambdaAtDim - 1) / lambdaAtDim);

foreach (var (name, f) in problems)
{
    Console.WriteLine($"**{name}**, d = {Dim}, {Seeds} seeds, XnesOptimizer: median best value [interquartile range]");
    Console.WriteLine();
    Console.WriteLine("| Mode | " + string.Join(" | ", budgets.Select(b =>
        string.Create(CultureInfo.InvariantCulture, $"{b:N0} evaluations"))) + " | Steps dropped |");
    Console.WriteLine("|---|" + string.Concat(budgets.Select(_ => "---|")) + "---|");
    foreach (string mode in modes)
    {
        // the modes run one after another, so the counter holds only this mode's drops once its seeds finish
        drops.Reset();
        // every seed's best value at each budget, in parallel: the runs are independent
        var at = new double[Seeds][];
        Parallel.For(0, Seeds, seed =>
        {
            double[] curve = Run(f, mode, (uint)seed, Evaluations);
            at[seed] = budgets.Select(b => curve[b - 1]).ToArray();
            // the curve, thinned: every evaluation to 100, every 10th to 2,000, every 100th to the end
            for (int n = 1; n <= Evaluations; n++)
                if (n <= 100 || (n <= 2_000 && n % 10 == 0) || n % 100 == 0)
                    // the mode names hold commas ("clamp, tell drawn"), so the field is quoted as CSV requires
                    csvRows.Add(string.Create(CultureInfo.InvariantCulture, $"{name},\"{mode}\",{seed},{n},{curve[n - 1]:R}"));
        });
        var cells = budgets.Select((_, k) =>
        {
            double[] v = at.Select(r => r[k]).Order().ToArray();
            return $"{Short(Quantile(v, 0.5))} [{Short(Quantile(v, 0.25))}, {Short(Quantile(v, 0.75))}]";
        });
        Console.WriteLine($"| {mode} | " + string.Join(" | ", cells) +
            string.Create(CultureInfo.InvariantCulture, $" | {drops.Count:N0} of {stepsPerMode:N0} |"));
    }
    Console.WriteLine();
}
File.WriteAllLines(csvPath, new[] { "problem,mode,seed,evaluation,best" }.Concat(csvRows.Order(StringComparer.Ordinal)));
Console.WriteLine($"curves: {csvPath}");

// one xNES run with XnesSampler's start, returning the best value so far after every evaluation
static double[] Run(Func<double[], double> f, string mode, uint seed, int evaluations)
{
    int lambda = XnesOptimizer.DefaultPopulationSize(Dim);
    double eta = XnesOptimizer.DefaultEtaSigma(Dim);
    var centre = Enumerable.Repeat(0.5, Dim).ToArray();
    var opt = new XnesOptimizer(centre, 0.3, XnesOptimizer.Identity(Dim), 1.0, eta, eta, lambda, seed);
    var curve = new double[evaluations];
    double best = double.PositiveInfinity;
    int done = 0;
    while (done < evaluations)
    {
        var told = new List<(double[] X, double Value)>(lambda);
        for (int i = 0; i < lambda; i++)
        {
            double[] u = opt.Ask(i);
            double[] clamped = u.Select(v => Math.Clamp(v, 0.0, 1.0)).ToArray();
            double[] evaluated = mode == "no box" ? u : clamped;
            // the sampler's transform: u in [0, 1] is x = 10u - 5 in the box [-5, 5]
            double value = f(evaluated.Select(v => 10 * v - 5).ToArray());
            told.Add((mode == "clamp, tell clamped" ? clamped : u, value));
            best = Math.Min(best, value);
            if (done < evaluations) curve[done] = best;
            done++;
        }
        opt.Tell(told);   // a whole generation is told even when it runs past the last evaluation kept
    }
    return curve;
}

// axis-aligned ellipsoid: axis i weighs 10^(6i/(d-1)), so the condition number is 1e6
static double Ellipsoid(double[] x)
{
    double s = 0;
    for (int i = 0; i < x.Length; i++) s += Math.Pow(10, 6.0 * i / (x.Length - 1)) * x[i] * x[i];
    return s;
}

// y = R x for an orthogonal R
static double[] Rotate(double[,] r, double[] x)
{
    var y = new double[x.Length];
    for (int i = 0; i < x.Length; i++)
        for (int j = 0; j < x.Length; j++) y[i] += r[i, j] * x[j];
    return y;
}

// SnesRuns.cs's seeded random orthogonal matrix (Gram-Schmidt over Box-Muller normals; a test problem, not a
// sampler, so System.Random is allowed)
static double[,] RandomRotation(int d, int seed)
{
    var rnd = new Random(seed);
    var m = new double[d, d];
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
            m[i, j] = Math.Sqrt(-2 * Math.Log(1 - rnd.NextDouble())) * Math.Cos(2 * Math.PI * rnd.NextDouble());
    for (int i = 0; i < d; i++)
    {
        for (int k = 0; k < i; k++)
        {
            double dot = 0;
            for (int j = 0; j < d; j++) dot += m[i, j] * m[k, j];
            for (int j = 0; j < d; j++) m[i, j] -= dot * m[k, j];
        }
        double norm = 0;
        for (int j = 0; j < d; j++) norm += m[i, j] * m[i, j];
        norm = Math.Sqrt(norm);
        for (int j = 0; j < d; j++) m[i, j] /= norm;
    }
    return m;
}

// numpy's default "linear" percentile of an ascending array
static double Quantile(double[] sorted, double q)
{
    double pos = q * (sorted.Length - 1);
    int lo = (int)Math.Floor(pos), hi = (int)Math.Ceiling(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// SnesRuns.cs's number format: three significant digits, powers of ten as e with the U+2212 minus
static string Short(double v)
{
    if (v == 0) return "0";
    double a = Math.Abs(v);
    if (a >= 0.01 && a < 1_000) return v.ToString("G3", CultureInfo.InvariantCulture);
    int exp = (int)Math.Floor(Math.Log10(a));
    double mantissa = v / Math.Pow(10, exp);
    if (Math.Abs(Math.Round(mantissa, 2)) >= 10) { mantissa /= 10; exp++; }
    string power = exp < 0 ? "−" + (-exp).ToString(CultureInfo.InvariantCulture)
                           : exp.ToString(CultureInfo.InvariantCulture);
    return mantissa.ToString("0.##", CultureInfo.InvariantCulture) + "e" + power;
}

/// <summary>
///     Counts the optimizer's dropped-update warnings (QA-91: a step whose new mean, step size or shape is not finite is
///     skipped with "`XnesSampler` dropped the update of generation ..."), so the table can say how many steps a mode
///     lost instead of printing every warning.
/// </summary>
/// <remarks>
///     The library delivers records synchronously on the logging thread, and the seeds of a mode run in parallel, so the
///     count is kept with <see cref="Interlocked" />. It counts every such record in the process: read it only while one
///     mode runs, after <see cref="Reset" />.
/// </remarks>
sealed class DropCounter : ILogHandler
{
    private int _count;

    /// <summary>The dropped-update warnings received since the last <see cref="Reset" />.</summary>
    public int Count => Volatile.Read(ref _count);

    /// <summary>Starts a new count, for the next mode.</summary>
    public void Reset() => Interlocked.Exchange(ref _count, 0);

    /// <summary>Counts the record when it is the optimizer's dropped-update warning; ignores any other.</summary>
    /// <param name="record">The record the library emits.</param>
    public void Emit(in LogRecord record)
    {
        // the text DropUpdate writes (XnesOptimizer.cs); nothing else in a run of the bare optimizer logs a warning
        if (record.Message.Contains("dropped the update", StringComparison.Ordinal))
            Interlocked.Increment(ref _count);
    }
}
