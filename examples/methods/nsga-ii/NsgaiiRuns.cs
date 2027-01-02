#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// NSGA-II method page — "What our runs show": the paper's Tables II and III, rerun on NSGAIISampler.
//
// source: https://doi.org/10.1109/4235.996017 (Deb, Pratap, Agarwal and Meyarivan, "A Fast and Elitist
//         Multiobjective Genetic Algorithm: NSGA-II", IEEE TEC 6(2), 2002: §IV, Tables I-III, the parameters of
//         §IV-A (population 100, 250 generations, 25,000 evaluations, SBX with ηc = 20, polynomial mutation with
//         ηm = 20, crossover probability 0.9, mutation probability 1/n) and §IV-D (ZDT4 with ηm = 10))
//         https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html (the page)
//
// The five ZDT problems of Table I (ZDT1-3 with 30 variables, ZDT4 and ZDT6 with 10), each with seeds 0-9 (the paper
// made ten runs) and 25,000 trials, three ways:
//   - "paper settings": NSGAIISampler(populationSize: 100, SBXCrossover(eta: 20), crossoverProb: 0.9,
//     PolynomialMutation(eta: 20), mutation probability 1/n), the paper's real-coded NSGA-II;
//   - "defaults": NSGAIISampler() with Optuna's defaults (population 50, uniform crossover, a mutated parameter
//     redrawn at random);
//   - "defaults, population 100": the defaults with the paper's population, to tell the operators' effect from the
//     population's;
//   - on ZDT4 only, "paper settings, ηm = 10": the variant of §IV-D.
// After the last generation the program takes the population the paper measures, "the population after
// elite-preserving operator is applied", from the sampler itself (GetParentPopulation of the next generation), and
// computes the paper's two metrics:
//   - the convergence metric Υ: the mean, over the population, of each member's smallest Euclidean distance to 500
//     points of the true Pareto front, spaced uniformly in f1 (on ZDT3, the nondominated part of a dense grid,
//     thinned to 500 evenly by index);
//   - the diversity metric Δ = (d_f + d_l + Σ|d_i − d̄|) / (d_f + d_l + (N − 1) d̄), over the population's
//     nondominated members sorted by f1: d_i the distances between neighbours, d̄ their mean, d_f and d_l the
//     distances from the true front's two extreme points to the set's boundary members.
// It prints, as Markdown tables the page pastes unchanged, the mean and variance over the ten runs (the statistics
// the paper reports) next to the paper's real-coded NSGA-II rows of Tables II and III, and writes every measured
// population and the sampled fronts to a CSV that draw_nsga_ii.py turns into the page's picture.
//
// Cost: 4 million trials, about a minute with 16 parallel studies.
//
//   Run:  dotnet run -c Release examples/methods/nsga-ii/NsgaiiRuns.cs -- [out.csv] [parallel studies]

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // 2.75 million INFO lines would drown the tables

const int Seeds = 10, Trials = 25_000;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "nsga-ii-runs.csv");
// at most 16 studies at once by default, as the other Methods runs (paper audit PA-9); the second argument overrides
int parallel = args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : Math.Min(Environment.ProcessorCount, 16);

var problems = new[]
{
    new Problem("ZDT1", 30, i => (0.0, 1.0), Zdt1, Front(f1 => 1 - Math.Sqrt(f1), 0, 1)),
    new Problem("ZDT2", 30, i => (0.0, 1.0), Zdt2, Front(f1 => 1 - f1 * f1, 0, 1)),
    new Problem("ZDT3", 30, i => (0.0, 1.0), Zdt3, Zdt3Front()),
    new Problem("ZDT4", 10, i => i == 0 ? (0.0, 1.0) : (-5.0, 5.0), Zdt4, Front(f1 => 1 - Math.Sqrt(f1), 0, 1)),
    new Problem("ZDT6", 10, i => (0.0, 1.0), Zdt6, Front(f1 => 1 - f1 * f1, 0.2807753191, 1)),
};
// the ways to run, each with the population it uses (the final generation's number follows from it)
var ways = new (string Name, int Population, Func<int, NSGAIISampler> Make, Func<string, bool> RunsOn)[]
{
    ("paper settings", 100, s => new NSGAIISampler(populationSize: 100, crossover: new SBXCrossover(eta: 20),
        crossoverProb: 0.9, mutation: new PolynomialMutation(eta: 20), seed: s), _ => true),
    ("paper settings, ηm = 10", 100, s => new NSGAIISampler(populationSize: 100, crossover: new SBXCrossover(eta: 20),
        crossoverProb: 0.9, mutation: new PolynomialMutation(eta: 10), seed: s), p => p == "ZDT4"),
    ("defaults", 50, s => new NSGAIISampler(seed: s), _ => true),
    ("defaults, population 100", 100, s => new NSGAIISampler(populationSize: 100, seed: s), _ => true),
};

var runs = (from p in problems from w in ways where w.RunsOn(p.Name) from s in Enumerable.Range(0, Seeds)
            select (p, w, s)).ToList();
var metrics = new ConcurrentDictionary<(string Problem, string Way, int Seed), (double Upsilon, double Delta)>();
var populations = new ConcurrentDictionary<(string Problem, string Way, int Seed), (double F1, double F2)[]>();
Parallel.ForEach(runs, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var sampler = run.w.Make(run.s);
    var study = Optuna.CreateStudy(
        directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize }, sampler: sampler);
    study.Optimize(t =>
    {
        var x = new double[run.p.N];
        for (int i = 0; i < x.Length; i++)
        {
            var (low, high) = run.p.Bounds(i);
            x[i] = t.SuggestFloat($"x{i}", low, high);
        }
        var (f1, f2) = run.p.F(x);
        return new[] { f1, f2 };
    }, nTrials: Trials);

    // the paper's measured population: the elite set chosen from the last generation and its parents, which is
    // the parent population of the generation that would come next
    int nextGeneration = Trials / run.w.Population;
    var population = sampler.GetParentPopulation(study, nextGeneration)
                            .Select(t => (t.Values![0], t.Values![1])).ToArray();
    metrics[(run.p.Name, run.w.Name, run.s)] = (Upsilon(population, run.p.Front), Delta(population, run.p.Front));
    populations[(run.p.Name, run.w.Name, run.s)] = population;
});

// the measured populations and the sampled fronts, for the picture; the way names hold commas, so they are quoted
using (var csv = new StreamWriter(csvPath))
{
    csv.WriteLine("problem,way,seed,f1,f2");
    foreach (var ((problem, way, seed), population) in populations.OrderBy(kv => kv.Key))
        foreach (var (f1, f2) in population)
            csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{problem},\"{way}\",{seed},{f1:R},{f2:R}"));
    foreach (var p in problems)
        foreach (var (f1, f2) in p.Front)
            csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{p.Name},front,-1,{f1:R},{f2:R}"));
}

// the paper's real-coded NSGA-II rows: Table II (Υ) and Table III (Δ), mean and variance over its ten runs
var paper = new Dictionary<string, ((double M, double V) Upsilon, (double M, double V) Delta)>
{
    ["ZDT1"] = ((0.033482, 0.004750), (0.390307, 0.001876)),
    ["ZDT2"] = ((0.072391, 0.031689), (0.430776, 0.004721)),
    ["ZDT3"] = ((0.114500, 0.007940), (0.738540, 0.019706)),
    ["ZDT4"] = ((0.513053, 0.118460), (0.702612, 0.064648)),
    ["ZDT6"] = ((0.296564, 0.013135), (0.668025, 0.009923)),
};
foreach (var (title, pick, fromPaper) in new (string, Func<(double, double), double>, Func<string, (double, double)>)[]
{
    ("**Convergence metric Υ**", m => m.Item1, p => paper[p].Upsilon),
    ("**Diversity metric Δ**", m => m.Item2, p => paper[p].Delta),
})
{
    Console.WriteLine($"{title}, 25,000 evaluations, 10 runs: mean (variance); lower is better");
    Console.WriteLine();
    Console.WriteLine("| Run | " + string.Join(" | ", problems.Select(p => p.Name)) + " |");
    Console.WriteLine("|---|" + string.Concat(problems.Select(_ => "---|")));
    Console.WriteLine("| The paper (real-coded) | " + string.Join(" | ", problems.Select(p =>
    {
        var (m, v) = fromPaper(p.Name);
        return $"{Short(m)} ({Short(v)})";
    })) + " |");
    foreach (var (way, _, _, runsOn) in ways)
    {
        Console.WriteLine($"| NSGAIISampler, {way} | " + string.Join(" | ", problems.Select(p =>
        {
            if (!runsOn(p.Name)) return "—";
            double[] v = Enumerable.Range(0, Seeds).Select(s => pick(metrics[(p.Name, way, s)])).ToArray();
            double mean = v.Average();
            double variance = v.Sum(x => (x - mean) * (x - mean)) / (v.Length - 1);   // n − 1: a sample of runs
            return $"{Short(mean)} ({Short(variance)})";
        })) + " |");
    }
    Console.WriteLine();
}
Console.WriteLine($"populations: {csvPath}");

// Υ: the mean over the population of each member's distance to the nearest of the sampled front points
static double Upsilon((double F1, double F2)[] population, (double F1, double F2)[] front)
    => population.Average(p => front.Min(q => Math.Sqrt((p.F1 - q.F1) * (p.F1 - q.F1) + (p.F2 - q.F2) * (p.F2 - q.F2))));

// Δ over the population's nondominated members, sorted by f1, against the front's two extreme points
static double Delta((double F1, double F2)[] population, (double F1, double F2)[] front)
{
    var set = population.Where(p => !population.Any(q => q.F1 <= p.F1 && q.F2 <= p.F2 && (q.F1 < p.F1 || q.F2 < p.F2)))
                        .OrderBy(p => p.F1).ThenBy(p => p.F2).ToArray();
    static double Dist((double F1, double F2) a, (double F1, double F2) b)
        => Math.Sqrt((a.F1 - b.F1) * (a.F1 - b.F1) + (a.F2 - b.F2) * (a.F2 - b.F2));
    double df = Dist(front[0], set[0]), dl = Dist(front[^1], set[^1]);
    if (set.Length < 2) return 1.0;   // one point spans nothing: the formula's worst case (numerator = denominator)
    double[] d = Enumerable.Range(0, set.Length - 1).Select(i => Dist(set[i], set[i + 1])).ToArray();
    double mean = d.Average();
    return (df + dl + d.Sum(x => Math.Abs(x - mean))) / (df + dl + (set.Length - 1) * mean);
}

// FrontPoints points of a front f2 = g(f1) (g = 1 on the optimal set), spaced uniformly in f1 over [low, high]
static (double F1, double F2)[] Front(Func<double, double> f2, double low, double high)
    => Enumerable.Range(0, 500).Select(i => low + (high - low) * i / 499.0).Select(f1 => (f1, f2(f1))).ToArray();

// ZDT3's front is disconnected: the nondominated part of a dense f1 grid, thinned evenly by index to 500 points
static (double F1, double F2)[] Zdt3Front()
{
    var kept = new List<(double, double)>();
    double best = double.PositiveInfinity;
    for (int i = 0; i <= 1_000_000; i++)
    {
        double f1 = i / 1_000_000.0;
        double f2 = 1 - Math.Sqrt(f1) - f1 * Math.Sin(10 * Math.PI * f1);
        // ascending f1: a point is nondominated exactly when its f2 is below every f2 to its left
        if (f2 < best) { best = f2; kept.Add((f1, f2)); }
    }
    return Enumerable.Range(0, 500).Select(i => kept[(int)Math.Round(i * (kept.Count - 1) / 499.0)]).ToArray();
}

// the ZDT problems of Table I; g's sum runs over x_2 ... x_n
static (double, double) Zdt1(double[] x) { double g = 1 + 9 * x.Skip(1).Sum() / (x.Length - 1); return (x[0], g * (1 - Math.Sqrt(x[0] / g))); }
static (double, double) Zdt2(double[] x) { double g = 1 + 9 * x.Skip(1).Sum() / (x.Length - 1); return (x[0], g * (1 - Math.Pow(x[0] / g, 2))); }
static (double, double) Zdt3(double[] x)
{
    double g = 1 + 9 * x.Skip(1).Sum() / (x.Length - 1);
    return (x[0], g * (1 - Math.Sqrt(x[0] / g) - x[0] / g * Math.Sin(10 * Math.PI * x[0])));
}
static (double, double) Zdt4(double[] x)
{
    double g = 1 + 10 * (x.Length - 1) + x.Skip(1).Sum(v => v * v - 10 * Math.Cos(4 * Math.PI * v));
    return (x[0], g * (1 - Math.Sqrt(x[0] / g)));
}
static (double, double) Zdt6(double[] x)
{
    double f1 = 1 - Math.Exp(-4 * x[0]) * Math.Pow(Math.Sin(6 * Math.PI * x[0]), 6);
    double g = 1 + 9 * Math.Pow(x.Skip(1).Sum() / (x.Length - 1), 0.25);
    return (f1, g * (1 - Math.Pow(f1 / g, 2)));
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

/// <summary>One ZDT problem of the paper's Table I, with its sampled true front.</summary>
/// <param name="Name">The paper's name for it.</param>
/// <param name="N">The number of variables.</param>
/// <param name="Bounds">Each variable's bounds, by index.</param>
/// <param name="F">The two objectives, both minimized.</param>
/// <param name="Front">500 points of the true Pareto front, ascending in f1.</param>
record Problem(string Name, int N, Func<int, (double, double)> Bounds, Func<double[], (double, double)> F,
               (double F1, double F2)[] Front);
