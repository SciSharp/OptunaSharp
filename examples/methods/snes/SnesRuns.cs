#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// SNES method page — "What our runs show": the paper's and the page's claims, measured on OptunaSharp.
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: §5.3 expects SNES at least as good as xNES on separable problems and considerably worse when the
//         variables depend on each other)
//         https://scisharp.github.io/OptunaSharp/docs/methods/snes.html (the page)
//
// Four samplers (SNES, OpenAI-ES, xNES, CmaEsSampler) run three 10-dimensional problems on the box [-5, 5]^10, each
// with seeds 0-9 and 20,000 trials: an axis-aligned ellipsoid with condition number 1e6 (separable), the same
// ellipsoid behind a fixed random rotation (every pair of variables coupled), and Rosenbrock (a curved valley).
// Each study is sequential, so every seeded run replays; the 120 studies run in parallel across cores. The program
// prints, as Markdown tables the page pastes unchanged, the median and interquartile range of the best value after
// 2,000, 5,000 and 20,000 trials, and writes the best-so-far curves, thinned to about 400 points per run, to a CSV
// that draw_snes.py turns into the page's pictures.
//
// Cost: about 2.4 million trials, 7 minutes with 32 parallel studies on a desktop. Every running study keeps its
// 20,000 trials with the optimizer state stored per trial (as Optuna does), so 32 parallel studies take about 13 GB
// of memory; pass a smaller parallelism as the second argument to trade time for memory.
//
//   Run:      dotnet run -c Release examples/methods/snes/SnesRuns.cs -- [out.csv] [parallel studies]
//   Reprint:  dotnet run -c Release examples/methods/snes/SnesRuns.cs -- --from-csv <out.csv>

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // 2.4 million INFO lines would drown the summary

const int Dim = 10, Seeds = 10, Trials = 20_000;
int[] budgets = { 2_000, 5_000, 20_000 };   // where the summary reads the best value

double[,] rotation = RandomRotation(Dim, seed: 12345);   // one fixed rotation, the same for every run
var problems = new (string Name, Func<double[], double> F)[]
{
    ("ellipsoid", x => Ellipsoid(x)),                         // separable: one scale per axis is all it needs
    ("rotated-ellipsoid", x => Ellipsoid(Rotate(rotation, x))),   // the same landscape, every axis coupled
    ("rosenbrock", Rosenbrock),                               // a curved valley couples neighbours
};
var samplers = new (string Name, Func<int, BaseSampler> Make)[]
{
    ("SNES", s => new SnesSampler(seed: s)),
    ("OpenAI-ES", s => new OpenAiEsSampler(seed: s)),
    ("xNES", s => new XnesSampler(seed: s)),
    ("CMA-ES", s => new CmaEsSampler(seed: s)),
};

// the best value after each budget, per run: filled by running the studies, or with --from-csv by re-reading the
// curves an earlier run wrote (the CSV keeps every budget's trial at full precision), which reprints the same tables
// in seconds instead of minutes
var atBudget = new Dictionary<(string Problem, string Sampler, int Seed), Dictionary<int, double>>();
string csvPath;
if (args.Length > 1 && args[0] == "--from-csv")
{
    csvPath = args[1];
    foreach (string line in File.ReadLines(csvPath).Skip(1))   // skip the header row
    {
        string[] f = line.Split(',');
        int trial = int.Parse(f[3], CultureInfo.InvariantCulture);
        if (!budgets.Contains(trial)) continue;
        var key = (f[0], f[1], int.Parse(f[2], CultureInfo.InvariantCulture));
        if (!atBudget.TryGetValue(key, out var row)) atBudget[key] = row = new Dictionary<int, double>();
        row[trial] = double.Parse(f[4], CultureInfo.InvariantCulture);
    }
}
else
{
    // the temp folder by default, so a run from the repository root leaves no file in the working tree
    csvPath = args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "snes-runs.csv");
    // how many studies run at once: each holds up to 20,000 trials, so this is the memory knob
    int parallel = args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : Environment.ProcessorCount;

    var runs = (from p in problems from m in samplers from s in Enumerable.Range(0, Seeds) select (p, m, s)).ToList();
    var curves = new ConcurrentDictionary<(string Problem, string Sampler, int Seed), double[]>();
    Parallel.ForEach(runs, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
    {
        // a fresh sampler per run: no optimizer state leaks between seeds
        var study = Optuna.CreateStudy(sampler: run.m.Make(run.s));
        study.Optimize(t =>
        {
            var x = new double[Dim];
            for (int i = 0; i < Dim; i++) x[i] = t.SuggestFloat($"x{i}", -5, 5);
            return run.p.F(x);
        }, nTrials: Trials);

        // best value so far after each trial, in trial order
        var best = new double[Trials];
        double sofar = double.PositiveInfinity;
        foreach (var trial in study.Trials.OrderBy(t => t.Number))
        {
            sofar = Math.Min(sofar, trial.Value!.Value);
            best[trial.Number] = sofar;
        }
        curves[(run.p.Name, run.m.Name, run.s)] = best;
    });

    // the curves, thinned: every trial to 100, every 10th to 2,000, every 100th to the end (every budget is kept)
    var kept = Enumerable.Range(1, Trials).Where(n => n <= 100 || (n <= 2_000 && n % 10 == 0) || n % 100 == 0).ToArray();
    using (var csv = new StreamWriter(csvPath))
    {
        csv.WriteLine("problem,sampler,seed,trial,best");
        foreach (var ((problem, sampler, seed), best) in curves.OrderBy(kv => kv.Key))
            foreach (int n in kept)
                csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{problem},{sampler},{seed},{n},{best[n - 1]:R}"));
    }
    foreach (var (key, best) in curves) atBudget[key] = budgets.ToDictionary(b => b, b => best[b - 1]);
}

// the summary the page quotes, as Markdown tables it pastes unchanged: per problem, the median best value over the
// seeds after each budget, with the interquartile range (first to third quartile) in brackets
var titles = new Dictionary<string, string>
{
    ["ellipsoid"] = "Separable ellipsoid",
    ["rotated-ellipsoid"] = "Rotated ellipsoid",
    ["rosenbrock"] = "Rosenbrock",
};
foreach (var (problem, _) in problems)
{
    Console.WriteLine($"**{titles[problem]}**, d = {Dim}, {Seeds} seeds: median best value [interquartile range]");
    Console.WriteLine();
    Console.WriteLine("| Sampler | " + string.Join(" | ", budgets.Select(b =>
        string.Create(CultureInfo.InvariantCulture, $"{b:N0} trials"))) + " |");
    Console.WriteLine("|---|" + string.Concat(budgets.Select(_ => "---|")));
    foreach (var (sampler, _) in samplers)
    {
        var cells = budgets.Select(b =>
        {
            var at = atBudget.Where(kv => kv.Key.Problem == problem && kv.Key.Sampler == sampler)
                             .Select(kv => kv.Value[b]).OrderBy(v => v).ToArray();
            return $"{Short(Quantile(at, 0.5))} [{Short(Quantile(at, 0.25))}, {Short(Quantile(at, 0.75))}]";
        });
        // U+2011 (non-breaking hyphen): a narrow column would otherwise break "OpenAI-ES" after its hyphen
        Console.WriteLine($"| {sampler.Replace('-', '‑')} | " + string.Join(" | ", cells) + " |");
    }
    Console.WriteLine();
}
Console.WriteLine($"curves: {csvPath}");

// three significant digits, and a power of ten as "e" with no plus sign or leading zeros below 0.01 and from 1,000
// on (4.3e−3, 8.98e3, 5.73e4): .NET's G3 would print 8980 as "8.98E+03", and a table cell stays short whether the
// value is a ten-thousand or a rounding error. A negative exponent takes the minus sign U+2212, which browsers do not
// break a line at; an ASCII hyphen let a narrow table column split "1.22e-14" into "1.22e-" and "14".
static string Short(double v)
{
    if (v == 0) return "0";
    double a = Math.Abs(v);
    if (a >= 0.01 && a < 1_000) return v.ToString("G3", CultureInfo.InvariantCulture);
    int exp = (int)Math.Floor(Math.Log10(a));
    double mantissa = v / Math.Pow(10, exp);
    if (Math.Abs(Math.Round(mantissa, 2)) >= 10) { mantissa /= 10; exp++; }   // 9.996e4 rounds to 10.0: renormalize
    string power = exp < 0 ? "−" + (-exp).ToString(CultureInfo.InvariantCulture)
                           : exp.ToString(CultureInfo.InvariantCulture);
    return mantissa.ToString("0.##", CultureInfo.InvariantCulture) + "e" + power;
}

// axis-aligned ellipsoid: axis i weighs 10^(6i/(d-1)), so the condition number is 1e6
static double Ellipsoid(double[] x)
{
    double s = 0;
    for (int i = 0; i < x.Length; i++) s += Math.Pow(10, 6.0 * i / (x.Length - 1)) * x[i] * x[i];
    return s;
}

// Rosenbrock's sum over neighbouring pairs; its minimum is 0 at (1, ..., 1)
static double Rosenbrock(double[] x)
{
    double s = 0;
    for (int i = 0; i + 1 < x.Length; i++)
        s += 100 * Math.Pow(x[i + 1] - x[i] * x[i], 2) + Math.Pow(1 - x[i], 2);
    return s;
}

// y = R x for an orthogonal R: the ellipsoid keeps its shape but no axis lines up with a variable any more
static double[] Rotate(double[,] r, double[] x)
{
    var y = new double[x.Length];
    for (int i = 0; i < x.Length; i++)
        for (int j = 0; j < x.Length; j++) y[i] += r[i, j] * x[j];
    return y;
}

// a seeded random orthogonal matrix: Gram-Schmidt over Box-Muller normals. System.Random is fine here: it builds a
// test problem, not a sampler (the RNG-discipline rule covers samplers), and a fixed seed gives a fixed rotation.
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

// numpy's default "linear" percentile of an ascending array, so the summary matches the chart script's numbers
static double Quantile(double[] sorted, double q)
{
    double pos = q * (sorted.Length - 1);
    int lo = (int)Math.Floor(pos), hi = (int)Math.Ceiling(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}
