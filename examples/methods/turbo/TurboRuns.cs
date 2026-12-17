#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property ServerGarbageCollection=true

// TuRBO method page — "What our runs show": the paper's Appendix A experiment (Figure 8), rerun in a study.
//
// source: https://arxiv.org/abs/1910.01739 (Eriksson, Pearce, Gardner, Turner and Poloczek, "Scalable Global
//         Optimization via Local Bayesian Optimization", NeurIPS 2019: Appendix A (10-D Ackley on [−5, 10]^10, 10-D
//         Levy on [−5, 10]^10, 10-D Rastrigin on [−3, 4]^10 and the 6-D Hartmann function on [0, 1]^6, 500 evaluations,
//         20 initial points, TuRBO-5 with 10 per trust region, 30 runs, Figure 8), Appendix D (TuRBO's settings))
//         https://www.sfu.ca/~ssurjano/optimization.html (the four test functions as the benchmark library defines them)
//         https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html (the page)
//
// Seven ways, 30 runs each (seeds 0-29, as the paper's 30), 500 trials each, one trial at a time (the paper asked
// batches of q = 10; a study here asks one, so TuRBO's failure tolerance is d, the paper's ⌈d/q⌉ for q = 1):
//   - "TuRBO-1": TurboSampler with the paper's 20 initial points;
//   - "TuRBO-1, best observation as centre": deterministicObjective: true, the paper's centre for a noise-free
//     objective (§2); the sampler's default centres the region on the best posterior mean, the paper's rule for a
//     noisy one, though all four functions are noise-free;
//   - "TuRBO-5": numTrustRegions: 5 with 10 initial points per region, the paper's TuRBO-5;
//   - "GP-BO": GPSampler with 20 initial points, the global Gaussian-process baseline;
//   - "CMA-ES", "TPE" and "Random": CmaEsSampler, TPESampler and RandomSampler with their defaults.
// The program prints each way's regret (the best value found minus the function's minimum) after 100, 250 and 500
// trials: the median and interquartile range of the 30 runs, marked ↑ / ↓ (better / worse than TuRBO-1 by the
// two-sided rank-sum test at α = 0.05) or ≈. It writes every run's regrets to a CSV, and each run's best-so-far regret
// every 10 trials to a second CSV beside it (<name>-curves.csv) for the page's picture.
//
// Cost: 840 runs, about 3 h 15 min with 16 parallel runs on a 32-thread desktop; the Gaussian-process ways dominate,
// TuRBO-5 most (five local models a trial). Nothing is written until the end. --from-csv reprints the tables from an earlier run's CSV. OPENBLAS_NUM_THREADS=1 keeps the 16
// parallel runs from oversubscribing the cores.
//
//   Run:  OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/turbo/TurboRuns.cs -- [out.csv] [parallel runs]
//         dotnet run -c Release examples/methods/turbo/TurboRuns.cs -- --from-csv turbo-runs.csv

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // hundreds of thousands of INFO lines would drown the tables

const int Seeds = 30, Trials = 500, Every = 10;
int[] checkpoints = { 100, 250, 500 };

// --from-csv <runs.csv>: reprint the tables from an earlier run's numbers instead of running
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
string[] rest = fromCsv ? args[2..] : args;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv ? args[1] : rest.Length > 0 ? rest[0] : Path.Combine(Path.GetTempPath(), "turbo-runs.csv");
// at most 16 runs at once by default, as the other Methods runs (paper audit PA-9)
int parallel = !fromCsv && rest.Length > 1 ? int.Parse(rest[1], CultureInfo.InvariantCulture)
    : Math.Min(Environment.ProcessorCount, 16);

var problems = new[]
{
    new Problem("Ackley, d = 10", Enumerable.Repeat((-5.0, 10.0), 10).ToArray(), Functions.Ackley, 0),
    new Problem("Levy, d = 10", Enumerable.Repeat((-5.0, 10.0), 10).ToArray(), Functions.Levy, 0),
    new Problem("Rastrigin, d = 10", Enumerable.Repeat((-3.0, 4.0), 10).ToArray(), Functions.Rastrigin, 0),
    new Problem("Hartmann, d = 6", Enumerable.Repeat((0.0, 1.0), 6).ToArray(), Functions.Hartmann6, -3.32236801141551),
};
var ways = new (string Name, Func<int, BaseSampler> Make)[]
{
    ("TuRBO-1", s => new TurboSampler(seed: s, nInit: 20)),
    ("TuRBO-1, best observation as centre", s => new TurboSampler(seed: s, nInit: 20, deterministicObjective: true)),
    ("TuRBO-5", s => new TurboSampler(seed: s, nInit: 10, numTrustRegions: 5)),
    ("GP-BO", s => new GPSampler(seed: s, nStartupTrials: 20)),
    ("CMA-ES", s => new CmaEsSampler(seed: s)),
    ("TPE", s => new TPESampler(seed: s)),
    ("Random", s => new RandomSampler(seed: s)),
};

// regret after every Every trials, per (problem, way, seed): index k holds trial (k + 1) · Every
var curves = new ConcurrentDictionary<(string Problem, string Way, int Seed), double[]>();
if (fromCsv)
{
    // "problem","way",seed,regret@10,regret@20,...: the curves CSV holds everything the tables need
    foreach (string line in File.ReadLines(CurvesPath(csvPath)).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["", problem, ",", way, ",seed,r10,r20,..."]
        string[] numbers = quoted[4].TrimStart(',').Split(',');
        curves[(quoted[1], quoted[3], int.Parse(numbers[0], CultureInfo.InvariantCulture))] =
            numbers.Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
    }
}
var work = fromCsv ? new List<(Problem p, int w, int s)>()
    : (from p in problems from w in Enumerable.Range(0, ways.Length) from s in Enumerable.Range(0, Seeds) select (p, w, s))
        .OrderBy(r => r.w == 2 ? 0 : r.w is 0 or 1 or 3 ? 1 : 2).ToList();   // the slowest ways first
Parallel.ForEach(work, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (problem, w, seed) = run;
    var study = Optuna.CreateStudy(sampler: ways[w].Make(seed));
    var curve = new double[Trials / Every];
    double best = double.PositiveInfinity;
    int done = 0;
    study.Optimize(t =>
    {
        var x = new double[problem.Bounds.Length];
        for (int i = 0; i < x.Length; i++) x[i] = t.SuggestFloat($"x{i}", problem.Bounds[i].Low, problem.Bounds[i].High);
        double value = problem.F(x);
        // the objective runs once per trial, in order (a single worker), so the running best is this run's curve
        best = Math.Min(best, value);
        if (++done % Every == 0) curve[done / Every - 1] = best - problem.Minimum;
        return value;
    }, nTrials: Trials);
    curves[(problem.Name, ways[w].Name, seed)] = curve;
});

double[] At(Problem p, string way, int trials) =>
    Enumerable.Range(0, Seeds).Select(s => curves[(p.Name, way, s)][trials / Every - 1]).ToArray();

foreach (int n in checkpoints)
{
    Console.WriteLine($"**Regret after {n} trials**, median (interquartile range) of {Seeds} runs; lower is better. ↑ / ↓: better /");
    Console.WriteLine("worse than TuRBO-1 by the rank-sum test (α = 0.05), ≈: no significant difference");
    Console.WriteLine();
    Console.WriteLine("| Problem | " + string.Join(" | ", ways.Select(w => w.Name)) + " |");
    Console.WriteLine("|---|" + string.Concat(Enumerable.Repeat("---|", ways.Length)));
    foreach (Problem p in problems)
    {
        double[] reference = At(p, ways[0].Name, n);
        var cells = ways.Select((w, i) =>
        {
            double[] v = At(p, w.Name, n);
            double[] q = Quartiles(v);
            string cell = $"{Short(q[1])} ({Short(q[2] - q[0])})";
            return i == 0 ? cell : $"{cell} {Mark(v, reference)}";
        });
        Console.WriteLine($"| {Label(p.Name)} | " + string.Join(" | ", cells) + " |");
    }
    Console.WriteLine();
}
if (fromCsv) return;   // the numbers came from this CSV; there is nothing new to write

using (var csv = new StreamWriter(CurvesPath(csvPath)))
{
    csv.WriteLine("problem,way,seed," + string.Join(",", Enumerable.Range(1, Trials / Every).Select(k => $"regret@{k * Every}")));
    foreach (var ((problem, way, seed), curve) in curves.OrderBy(kv => kv.Key))
        csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{problem}\",\"{way}\",{seed},") +
                      string.Join(",", curve.Select(v => v.ToString("R", CultureInfo.InvariantCulture))));
}
using (var csv = new StreamWriter(csvPath))
{
    csv.WriteLine("problem,way,seed," + string.Join(",", checkpoints.Select(n => $"regret@{n}")));
    foreach (var ((problem, way, seed), curve) in curves.OrderBy(kv => kv.Key))
        csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{problem}\",\"{way}\",{seed},") +
                      string.Join(",", checkpoints.Select(n => curve[n / Every - 1].ToString("R", CultureInfo.InvariantCulture))));
}
Console.WriteLine($"runs: {csvPath}");

// the curves CSV's path beside the runs CSV: <name>-curves.csv
static string CurvesPath(string runs) =>
    Path.Combine(Path.GetDirectoryName(Path.GetFullPath(runs))!, Path.GetFileNameWithoutExtension(runs) + "-curves.csv");

// a label that never breaks over two lines in the table's narrow first column: no-break spaces
static string Label(string name) => name.Replace(' ', (char)0xA0);

// the two-sided Wilcoxon rank-sum test at α = 0.05 as MATLAB's ranksum computes it for samples this size (the normal
// approximation with the tie and continuity corrections); a lower regret is better
static string Mark(double[] other, double[] reference)
{
    var all = other.Select(v => (v, g: 0)).Concat(reference.Select(v => (v, g: 1))).OrderBy(t => t.v).ToArray();
    var ranks = new double[all.Length];
    double tieSum = 0;
    for (int i = 0; i < all.Length;)
    {
        int j = i;
        while (j + 1 < all.Length && all[j + 1].v == all[i].v) j++;
        double rank = (i + j) / 2.0 + 1;
        for (int k = i; k <= j; k++) ranks[k] = rank;
        double t = j - i + 1;
        tieSum += t * t * t - t;
        i = j + 1;
    }
    double n1 = other.Length, n2 = reference.Length, n = n1 + n2;
    double w = Enumerable.Range(0, all.Length).Where(k => all[k].g == 0).Sum(k => ranks[k]);
    double mean = n1 * (n + 1) / 2;
    double sd = Math.Sqrt(n1 * n2 / 12 * ((n + 1) - tieSum / (n * (n - 1))));
    if (sd == 0) return "≈";   // every value tied: no difference to test
    double z = (w - mean - 0.5 * Math.Sign(w - mean)) / sd;
    if (Math.Abs(z) < 1.959963984540054) return "≈";
    return z < 0 ? "↑" : "↓";   // a smaller rank sum means lower regrets, better than the reference
}

// the 25th, 50th and 75th percentiles, linear between order statistics (numpy's default)
static double[] Quartiles(IEnumerable<double> values)
{
    double[] v = values.Order().ToArray();
    double At(double q)
    {
        double h = (v.Length - 1) * q;
        int lo = (int)Math.Floor(h);
        return lo + 1 < v.Length ? v[lo] + (h - lo) * (v[lo + 1] - v[lo]) : v[lo];
    }
    return new[] { At(0.25), At(0.5), At(0.75) };
}

// three significant digits, and a power of ten as "e" below 0.01 and from 1,000 on, with the U+2212 minus
static string Short(double v)
{
    if (v == 0) return "0";
    double a = Math.Abs(v);
    if (a >= 0.01 && a < 1_000) return v.ToString("G3", CultureInfo.InvariantCulture);
    int exp = (int)Math.Floor(Math.Log10(a));
    double mantissa = v / Math.Pow(10, exp);
    if (Math.Abs(Math.Round(mantissa, 2)) >= 10) { mantissa /= 10; exp++; }
    string power = exp < 0 ? "−" + (-exp).ToString(CultureInfo.InvariantCulture) : exp.ToString(CultureInfo.InvariantCulture);
    return mantissa.ToString("0.##", CultureInfo.InvariantCulture) + "e" + power;
}

/// <summary>One test function: its name in the tables, its box, the function and its minimum value.</summary>
/// <param name="Name">The label in the tables and the CSVs.</param>
/// <param name="Bounds">The box, one (low, high) pair per variable.</param>
/// <param name="F">The function to minimize.</param>
/// <param name="Minimum">The global minimum, subtracted to give the regret.</param>
record Problem(string Name, (double Low, double High)[] Bounds, Func<double[], double> F, double Minimum);

/// <summary>
///     The four test functions of the paper's Appendix A, as the Virtual Library of Simulation Experiments defines
///     them (Surjanovic and Bingham): Ackley with a = 20, b = 0.2, c = 2π; Levy; Rastrigin; and the 6-D Hartmann
///     function. All are minimized; the first three have their minimum 0 inside the paper's boxes.
/// </summary>
static class Functions
{
    /// <summary>Ackley: a nearly flat outer region around a deep hole at the origin, many small local minima.</summary>
    /// <param name="x">The point.</param>
    /// <returns>The value; 0 at the origin.</returns>
    public static double Ackley(double[] x)
    {
        double squares = 0, cosines = 0;
        foreach (double v in x)
        {
            squares += v * v;
            cosines += Math.Cos(2 * Math.PI * v);
        }
        return -20 * Math.Exp(-0.2 * Math.Sqrt(squares / x.Length)) - Math.Exp(cosines / x.Length) + 20 + Math.E;
    }

    /// <summary>Levy: many local minima on a broad valley, with w = 1 + (x − 1) / 4.</summary>
    /// <param name="x">The point.</param>
    /// <returns>The value; 0 at x = (1, …, 1).</returns>
    public static double Levy(double[] x)
    {
        int d = x.Length;
        double W(int i) => 1 + (x[i] - 1) / 4;
        double sum = Math.Pow(Math.Sin(Math.PI * W(0)), 2);
        for (int i = 0; i < d - 1; i++)
            sum += Math.Pow(W(i) - 1, 2) * (1 + 10 * Math.Pow(Math.Sin(Math.PI * W(i) + 1), 2));
        return sum + Math.Pow(W(d - 1) - 1, 2) * (1 + Math.Pow(Math.Sin(2 * Math.PI * W(d - 1)), 2));
    }

    /// <summary>Rastrigin: a regular grid of local minima over a bowl.</summary>
    /// <param name="x">The point.</param>
    /// <returns>The value; 0 at the origin.</returns>
    public static double Rastrigin(double[] x)
    {
        double sum = 10 * x.Length;
        foreach (double v in x) sum += v * v - 10 * Math.Cos(2 * Math.PI * v);
        return sum;
    }

    /// <summary>The 6-D Hartmann function: four Gaussian-like wells in the unit cube, smooth and low-dimensional.</summary>
    /// <param name="x">The point in [0, 1]^6.</param>
    /// <returns>The value; about −3.32237 at its global minimum.</returns>
    public static double Hartmann6(double[] x)
    {
        double[] alpha = { 1.0, 1.2, 3.0, 3.2 };
        double[,] a =
        {
            { 10, 3, 17, 3.5, 1.7, 8 },
            { 0.05, 10, 17, 0.1, 8, 14 },
            { 3, 3.5, 1.7, 10, 17, 8 },
            { 17, 8, 0.05, 10, 0.1, 14 },
        };
        double[,] p =
        {
            { 0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886 },
            { 0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991 },
            { 0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650 },
            { 0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381 },
        };
        double sum = 0;
        for (int i = 0; i < 4; i++)
        {
            double inner = 0;
            for (int j = 0; j < 6; j++) inner += a[i, j] * Math.Pow(x[j] - p[i, j], 2);
            sum += alpha[i] * Math.Exp(-inner);
        }
        return -sum;
    }
}
