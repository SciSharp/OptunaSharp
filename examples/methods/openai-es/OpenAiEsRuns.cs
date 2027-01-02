#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// OpenAI-ES method page — "What our runs show": the paper's §2.1 choices, measured on OpenAiEsSampler.
//
// source: https://arxiv.org/abs/1703.03864 (Salimans, Ho, Chen, Sidor and Sutskever, "Evolution Strategies as a
//         Scalable Alternative to Reinforcement Learning", 2017: §2.1 samples antithetic pairs "to reduce variance",
//         and keeps σ "a fixed hyperparameter", having seen no "benefit from adapting σ during training")
//         https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html (the page)
//
// Five samplers run three 10-dimensional problems on the box [-5, 5]^10, each with seeds 0-9 and 10,000 trials:
//   - "OpenAI-ES": OpenAiEsSampler with its defaults (antithetic pairs; σ = 0.1 of the box width, multiplied by
//     0.999 every generation down to a floor of 0.01, as estool does);
//   - "OpenAI-ES (σ fixed)": the same with sigmaDecay = 1.0, the paper's fixed σ;
//   - "OpenAI-ES (unmirrored)": the same with mirrored = false, without §2.1's antithetic pairs;
//   - "SNES" and "CMA-ES": SnesSampler and CmaEsSampler with their defaults, for reference.
// The problems: a sphere whose optimum, c_i = 3 sin(i + 1), lies away from where every sampler starts (the box
// centre); Rosenbrock (a curved valley, its optimum at 1, ..., 1); and the shifted sphere with Gaussian noise of
// standard deviation 1 on every value. On the noisy sphere a run's curve is the noise-free value of the trial with
// the best noisy value so far: what a user who takes study.BestParams gets.
// Each study is sequential, so every seeded run replays (the noise comes from a System.Random seeded per run; it is
// the objective's noise, not the sampler's randomness). The program prints, as Markdown tables the page pastes
// unchanged, the median and interquartile range after 100, 1,000, 3,000 and 10,000 trials, and writes the curves, thinned
// to about 280 points per run, to a CSV that draw_openai_es.py turns into the page's pictures.
//
// Cost: 1.5 million trials, a few minutes with 16 parallel studies. At most 16 by default: CMA-ES calls OpenBLAS, and
// with one study per hardware thread the bundled OpenBLAS prints "precompiled NUM_THREADS exceeded" (paper audit
// PA-9). The cap changes the time, never a number.
//
//   Run:      dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- [out.csv] [parallel studies]
//   Reprint:  dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- --from-csv <out.csv>

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // 1.5 million INFO lines would drown the summary

const int Dim = 10, Seeds = 10, Trials = 10_000;
int[] budgets = { 100, 1_000, 3_000, 10_000 };   // where the summary reads the best value; 100 shows the start

// the shifted optimum: c_i = 3 sin(i + 1), spread over [-3, 3] and nowhere near the box centre all samplers start at
double[] centre = Enumerable.Range(0, Dim).Select(i => 3 * Math.Sin(i + 1)).ToArray();
var problems = new (string Name, Func<double[], double> F, bool Noisy)[]
{
    ("sphere", x => ShiftedSphere(x, centre), false),
    ("rosenbrock", Rosenbrock, false),
    ("noisy-sphere", x => ShiftedSphere(x, centre), true),   // the same sphere; noise is added in the objective
};
var samplers = new (string Name, Func<int, BaseSampler> Make)[]
{
    ("OpenAI-ES", s => new OpenAiEsSampler(seed: s)),
    ("OpenAI-ES (σ fixed)", s => new OpenAiEsSampler(seed: s, sigmaDecay: 1.0)),
    ("OpenAI-ES (unmirrored)", s => new OpenAiEsSampler(seed: s, mirrored: false)),
    ("SNES", s => new SnesSampler(seed: s)),
    ("CMA-ES", s => new CmaEsSampler(seed: s)),
};

// the value after each budget, per run: filled by running the studies, or with --from-csv by re-reading the curves
// an earlier run wrote (the CSV keeps every budget's trial at full precision), which reprints the tables in seconds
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
    csvPath = args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "openai-es-runs.csv");
    // at most 16 studies at once by default (see the header: OpenBLAS and PA-9); the second argument overrides it
    int parallel = args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture)
                                   : Math.Min(Environment.ProcessorCount, 16);

    var runs = (from p in problems from m in samplers from s in Enumerable.Range(0, Seeds) select (p, m, s)).ToList();
    var curves = new ConcurrentDictionary<(string Problem, string Sampler, int Seed), double[]>();
    Parallel.ForEach(runs, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
    {
        // a fresh sampler per run: no optimizer state leaks between seeds
        var study = Optuna.CreateStudy(sampler: run.m.Make(run.s));
        // the noise of this run's objective, seeded so the run replays; null on the noise-free problems
        Random? noise = run.p.Noisy ? new Random(1_000 + run.s) : null;
        var curve = new double[Trials];
        double bestSeen = double.PositiveInfinity, bestClean = double.PositiveInfinity;
        int calls = 0;
        study.Optimize(t =>
        {
            var x = new double[Dim];
            for (int i = 0; i < Dim; i++) x[i] = t.SuggestFloat($"x{i}", -5, 5);
            double clean = run.p.F(x);
            double seen = noise is null ? clean : clean + Gaussian(noise);
            // the trial the study would report as best is the one with the lowest value it was given (the noisy
            // one); the curve records that trial's noise-free value. Without noise the two are the same number.
            if (seen < bestSeen) { bestSeen = seen; bestClean = clean; }
            // the study is sequential, so the objective runs once per trial, in trial order
            curve[calls++] = bestClean;
            return seen;
        }, nTrials: Trials);
        curves[(run.p.Name, run.m.Name, run.s)] = curve;
    });

    // the curves, thinned: every trial to 100, every 10th to 1,000, every 100th to the end (every budget is kept)
    var kept = Enumerable.Range(1, Trials).Where(n => n <= 100 || (n <= 1_000 && n % 10 == 0) || n % 100 == 0).ToArray();
    using (var csv = new StreamWriter(csvPath))
    {
        csv.WriteLine("problem,sampler,seed,trial,best");
        foreach (var ((problem, sampler, seed), curve) in curves.OrderBy(kv => kv.Key))
            foreach (int n in kept)
                csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{problem},{sampler},{seed},{n},{curve[n - 1]:R}"));
    }
    foreach (var (key, curve) in curves) atBudget[key] = budgets.ToDictionary(b => b, b => curve[b - 1]);
}

// the summary the page quotes, as Markdown tables it pastes unchanged: per problem, the median over the seeds after
// each budget, with the interquartile range (first to third quartile) in brackets
var titles = new Dictionary<string, string>
{
    ["sphere"] = "Shifted sphere",
    ["rosenbrock"] = "Rosenbrock",
    ["noisy-sphere"] = "Noisy shifted sphere",
};
foreach (var (problem, _, noisy) in problems)
{
    string what = noisy ? "noise-free value of the best trial" : "best value";
    Console.WriteLine($"**{titles[problem]}**, d = {Dim}, {Seeds} seeds: median {what} [interquartile range]");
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
// on (4.3e−3, 8.98e3): the format of every table on the Methods pages. A negative exponent takes the minus sign
// U+2212, which browsers do not break a line at.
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

// numpy's default "linear" percentile of an ascending array
static double Quantile(double[] sorted, double q)
{
    double pos = q * (sorted.Length - 1);
    int lo = (int)Math.Floor(pos), hi = (int)Math.Ceiling(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// Σ (x_i - c_i)²: a sphere with its minimum 0 at c
static double ShiftedSphere(double[] x, double[] c)
{
    double s = 0;
    for (int i = 0; i < x.Length; i++) s += (x[i] - c[i]) * (x[i] - c[i]);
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

// one standard normal draw (Box-Muller) from the run's noise generator; 1 - NextDouble() keeps the logarithm finite
static double Gaussian(Random r)
    => Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());
