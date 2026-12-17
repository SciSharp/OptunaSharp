#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript

// SMS-EMOA method page — "What our runs show": the paper's Table 1 and §3.1, rerun on SmsEmoaSampler.
//
// source: https://doi.org/10.1016/j.ejor.2006.08.008 (Beume, Naujoks and Emmerich, "SMS-EMOA: Multiobjective
//         selection based on dominated hypervolume", EJOR 181(3), 2007: Algorithms 1-2, §3.1 (the EBN family and how
//         the population spreads on fronts of different curvature), §3.2 (ZDT1-4 and ZDT6, 20,000 evaluations,
//         population 100) and Table 1)
//         https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html (the page)
//
// Part 1, Table 1: SmsEmoaSampler(populationSize: 100) and, as the table's NSGA-II row, NSGAIISampler with its paper's
// settings (population 100, SBX ηc = 20, polynomial mutation ηm = 20), on ZDT1-4 and ZDT6, seeds 0-9 (the paper made
// five runs), 20,000 trials. Both are measured on their final population:
//   - SMS-EMOA keeps its μ survivors in memory, so the file replays the sampler's own survival over the finished
//     trials (the first μ trials, then one offspring at a time through SmsEmoaSurvival.Select with the survivors'
//     ideal and nadir points, as SmsEmoaSampler.ReconstructPopulation does); this is why the file builds as
//     OptunaSharp's declared friend assembly (OptunaSharp.DotNetRunScript);
//   - NSGA-II's is its parent population of the generation after the last (GetParentPopulation).
// The metrics are Table 1's: the convergence measure (the mean distance from each member to the nearest point of the
// true front, here a dense sampling of 200,000 points or more, close to exact), and the S metric (the hypervolume of
// the final nondominated members up to the reference point (1.1, 1.1); the paper does not state its reference point,
// but every value in its Table 1 lies just below the true front's hypervolume for this one, which the file prints).
// It prints the mean and standard deviation over the ten runs (the statistics of Table 1) next to the paper's
// SMS-EMOA and NSGA-II rows. The paper averages "successful" runs only, those "distributed over the whole true Pareto
// front" (§3.2); a third table therefore counts the runs that cover the front, our reading of that phrase: no point of
// the true front lies farther than 0.05 from a nondominated member of the final population (a missing piece or end of
// the front leaves a larger gap), and gives their mean S metric.
//
// Part 2, §3.1: both samplers on the EBN problems with γ = 4 (a convex front with a knee) and γ = 0.5 (concave),
// 20 variables, 20,000 trials, seed 0. Every final population and the EBN fronts go to a CSV, for draw_sms_emoa.py and
// for --from-csv, which reprints the tables from it in seconds.
//
// Cost: 1 million trials, about 7 minutes with 16 parallel studies (most of it SMS-EMOA's hypervolume contributions,
// computed by the sampler and again by the replay above).
//
//   Run:      dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- [out.csv] [parallel studies]
//   Reprint:  dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- --from-csv <out.csv>

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.Samplers.SmsEmoa;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // a million INFO lines would drown the tables

const int Seeds = 10, Trials = 20_000, Mu = 100;
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv ? args[1] : args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "sms-emoa-runs.csv");
// at most 16 studies at once by default, as the other Methods runs (paper audit PA-9)
int parallel = !fromCsv && args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : Math.Min(Environment.ProcessorCount, 16);

var zdt = new[]
{
    new Problem("ZDT1", 30, i => (0.0, 1.0), Zdt1, Curve(t => (t * t, 1 - t), 0, 1)),
    new Problem("ZDT2", 30, i => (0.0, 1.0), Zdt2, Curve(t => (t, 1 - t * t), 0, 1)),
    new Problem("ZDT3", 30, i => (0.0, 1.0), Zdt3, Zdt3Front()),
    new Problem("ZDT4", 10, i => i == 0 ? (0.0, 1.0) : (-5.0, 5.0), Zdt4, Curve(t => (t * t, 1 - t), 0, 1)),
    new Problem("ZDT6", 10, i => (0.0, 1.0), Zdt6, Curve(t => (t, 1 - t * t), 0.2807753191, 1)),
};
var ebn = new[]
{
    new Problem("EBN, γ = 4", 20, i => (0.0, 1.0), x => Ebn(x, 4), Curve(t => (t, Math.Pow(1 - Math.Pow(t, 1 / 4.0), 4)), 0, 1)),
    new Problem("EBN, γ = 0.5", 20, i => (0.0, 1.0), x => Ebn(x, 0.5), Curve(t => (t, Math.Pow(1 - Math.Pow(t, 1 / 0.5), 0.5)), 0, 1)),
};
var ways = new (string Name, Func<int, BaseSampler> Make)[]
{
    ("SMS-EMOA", s => new SmsEmoaSampler(populationSize: Mu, seed: s)),
    ("NSGA-II", s => new NSGAIISampler(populationSize: Mu, crossover: new SBXCrossover(eta: 20),
        mutation: new PolynomialMutation(eta: 20), seed: s)),
};

var runs = (from p in zdt from w in ways from s in Enumerable.Range(0, Seeds) select (p, w, s))
    .Concat(from p in ebn from w in ways select (p, w, s: 0)).ToList();
var populations = new ConcurrentDictionary<(string Problem, string Way, int Seed), (double F1, double F2)[]>();
if (fromCsv)
{
    // the final populations an earlier run wrote (the front rows, seed -1, are only for the picture)
    foreach (var group in File.ReadLines(csvPath).Skip(1).Select(ParseRow).Where(r => r.Way != "front")
                              .GroupBy(r => (r.Problem, r.Way, r.Seed)))
        populations[group.Key] = group.Select(r => (r.F1, r.F2)).ToArray();
    runs.Clear();   // nothing left to run
}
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

    var trials = study.Trials.OrderBy(t => t.Number).ToList();
    (double, double)[] final = sampler is NSGAIISampler nsga
        ? nsga.GetParentPopulation(study, Trials / Mu).Select(t => (t.Values![0], t.Values![1])).ToArray()
        : Survivors(trials);
    populations[(run.p.Name, run.w.Name, run.s)] = final;
});

// Table 1's rows for SMS-EMOA and NSGA-II: (convergence average, σ), (S metric average, σ)
var paper = new Dictionary<(string, string), ((double, double) Conv, (double, double) S)>
{
    [("ZDT1", "SMS-EMOA")] = ((0.00044394, 2.88e-5), (0.8721, 2.26e-5)),
    [("ZDT1", "NSGA-II")] = ((0.00054898, 6.62e-5), (0.8701, 3.85e-4)),
    [("ZDT2", "SMS-EMOA")] = ((0.00041004, 2.34e-5), (0.5388, 3.60e-5)),
    [("ZDT2", "NSGA-II")] = ((0.00037851, 1.88e-5), (0.5372, 3.01e-4)),
    [("ZDT3", "SMS-EMOA")] = ((0.00057233, 5.81e-5), (1.3295, 2.11e-5)),
    [("ZDT3", "NSGA-II")] = ((0.00232321, 13.95e-5), (1.3285, 1.72e-4)),
    [("ZDT4", "SMS-EMOA")] = ((0.00251878, 0.0014), (0.8677, 0.00258)),
    [("ZDT4", "NSGA-II")] = ((0.00639002, 0.0043), (0.8613, 0.00640)),
    [("ZDT6", "SMS-EMOA")] = ((0.05043192, 0.0217), (0.4354, 0.02957)),
    [("ZDT6", "NSGA-II")] = ((0.07896111, 0.0067), (0.3959, 0.00894)),
};
var reference = (1.1, 1.1);
foreach (var (title, measure, fromPaper, higherIsBetter) in new (string, Func<(double, double)[], Problem, double>, Func<(string, string), (double, double)>, bool)[]
{
    ("**Convergence measure**", (pop, p) => Convergence(pop, p.Front), k => paper[k].Conv, false),
    ("**S metric** (reference point (1.1, 1.1))", (pop, p) => Hypervolume(pop, reference), k => paper[k].S, true),
})
{
    Console.WriteLine($"{title}, 20,000 evaluations, final population of 100: mean (standard deviation); " +
                      (higherIsBetter ? "higher is better" : "lower is better"));
    Console.WriteLine();
    Console.WriteLine("| Run | " + string.Join(" | ", zdt.Select(p => p.Name)) + " |");
    Console.WriteLine("|---|" + string.Concat(zdt.Select(_ => "---|")));
    foreach (var (way, _) in ways)
        Console.WriteLine($"| The paper: {way.Replace('-', '‑')} | " + string.Join(" | ", zdt.Select(p =>
        {
            var (m, sd) = fromPaper((p.Name, way));
            return $"{Short(m)} ({Short(sd)})";
        })) + " |");
    foreach (var (way, _) in ways)
        Console.WriteLine($"| {(way == "SMS-EMOA" ? "SmsEmoaSampler" : "NSGAIISampler, paper settings")} | " +
            string.Join(" | ", zdt.Select(p =>
            {
                double[] v = Enumerable.Range(0, Seeds).Select(s => measure(populations[(p.Name, way, s)], p)).ToArray();
                double mean = v.Average();
                double sd = Math.Sqrt(v.Sum(x => (x - mean) * (x - mean)) / (v.Length - 1));   // n − 1: a sample of runs
                return $"{Short(mean)} ({Short(sd)})";
            })) + " |");
    if (higherIsBetter)
        Console.WriteLine("| The true front | " + string.Join(" | ", zdt.Select(p => Short(Hypervolume(p.Front, reference)))) + " |");
    Console.WriteLine();
}

// the paper's protocol (§3.2): only runs "distributed over the whole true Pareto front" count. Here a run counts when
// no point of the true front lies farther than 0.05 from its final nondominated members; the cell gives how many of
// the ten do and their mean S metric.
Console.WriteLine("**Runs that cover the front** (every point of the true front within 0.05 of the final population): " +
                  "count, and their mean S metric");
Console.WriteLine();
Console.WriteLine("| Run | " + string.Join(" | ", zdt.Select(p => p.Name)) + " |");
Console.WriteLine("|---|" + string.Concat(zdt.Select(_ => "---|")));
foreach (var (way, _) in ways)
    Console.WriteLine($"| {(way == "SMS-EMOA" ? "SmsEmoaSampler" : "NSGAIISampler, paper settings")} | " +
        string.Join(" | ", zdt.Select(p =>
        {
            var covered = Enumerable.Range(0, Seeds).Select(s => populations[(p.Name, way, s)])
                                    .Where(pop => CoverageGap(pop, p.Front) <= 0.05).ToArray();
            return covered.Length == 0
                ? "0 of 10"
                : $"{covered.Length} of 10: {Short(covered.Average(pop => Hypervolume(pop, reference)))}";
        })) + " |");
Console.WriteLine();

// the largest distance from a point of the true front (every 100th of the dense sampling) to the nearest nondominated
// member of the population: small when the population spans the whole front, large when a piece or an end is missing
static double CoverageGap((double F1, double F2)[] population, (double F1, double F2)[] front)
{
    var set = population.Where(p => !population.Any(q => q.F1 <= p.F1 && q.F2 <= p.F2 && (q.F1 < p.F1 || q.F2 < p.F2)))
                        .ToArray();
    double gap = 0;
    for (int i = 0; i < front.Length; i += 100)
    {
        var f = front[i];
        gap = Math.Max(gap, Math.Sqrt(set.Min(q => (q.F1 - f.F1) * (q.F1 - f.F1) + (q.F2 - f.F2) * (q.F2 - f.F2))));
    }
    return gap;
}

// every final population, and the EBN fronts for the picture (way "front", seed -1); the EBN names hold commas, so
// every problem name is quoted. A --from-csv reprint reads this file and writes nothing.
if (!fromCsv)
{
    using var csv = new StreamWriter(csvPath);
    csv.WriteLine("problem,way,seed,f1,f2");
    foreach (var ((problem, way, seed), population) in populations.OrderBy(kv => kv.Key))
        foreach (var (f1, f2) in population)
            csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{problem}\",{way},{seed},{f1:R},{f2:R}"));
    foreach (var p in ebn)
        for (int i = 0; i < p.Front.Length; i += 200)   // every 200th point of the dense front draws the line
            csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{p.Name}\",front,-1,{p.Front[i].F1:R},{p.Front[i].F2:R}"));
}
Console.WriteLine($"populations: {csvPath}");

// one row of the CSV this file writes: "problem",way,seed,f1,f2, the problem name quoted (it may hold a comma)
static (string Problem, string Way, int Seed, double F1, double F2) ParseRow(string line)
{
    int close = line.IndexOf('"', 1);
    string[] rest = line[(close + 2)..].Split(',');
    return (line[1..close], rest[0], int.Parse(rest[1], CultureInfo.InvariantCulture),
            double.Parse(rest[2], CultureInfo.InvariantCulture), double.Parse(rest[3], CultureInfo.InvariantCulture));
}

// SmsEmoaSampler's survivors after every trial, replayed as its ReconstructPopulation does: the first μ trials, then
// each offspring merged with the survivors and one member dropped by SmsEmoaSurvival.Select, the box set by the
// survivors' own ideal and nadir points (the nadir nudged by 1e-32, as the sampler and pymoo do)
static (double, double)[] Survivors(List<FrozenTrial> trials)
{
    var survivors = trials.Take(Mu).Select(t => new[] { t.Values![0], t.Values![1] }).ToList();
    foreach (var offspring in trials.Skip(Mu))
    {
        var merged = new List<double[]>(survivors) { new[] { offspring.Values![0], offspring.Values![1] } };
        var ideal = new[] { survivors.Min(v => v[0]), survivors.Min(v => v[1]) };
        var nadir = new[] { survivors.Max(v => v[0]) + 1e-32, survivors.Max(v => v[1]) + 1e-32 };
        int[] keep = SmsEmoaSurvival.Select(merged.ToArray(), Mu, ideal, nadir, SmsEmoaSurvival.DefaultEps);
        survivors = keep.Select(i => merged[i]).ToList();
    }
    return survivors.Select(v => (v[0], v[1])).ToArray();
}

// Table 1's convergence measure: the mean distance from each member to the nearest point of the sampled front
static double Convergence((double F1, double F2)[] population, (double F1, double F2)[] front)
    => population.Average(p => Math.Sqrt(front.Min(q => (p.F1 - q.F1) * (p.F1 - q.F1) + (p.F2 - q.F2) * (p.F2 - q.F2))));

// the hypervolume of a set's nondominated members up to the reference point (two objectives: a sweep over f1)
static double Hypervolume((double F1, double F2)[] points, (double R1, double R2) reference)
{
    double hv = 0, lastF2 = reference.R2;
    foreach (var (f1, f2) in points.Where(p => p.F1 < reference.R1 && p.F2 < reference.R2).OrderBy(p => p.F1).ThenBy(p => p.F2))
    {
        if (f2 >= lastF2) continue;   // dominated by a point to its left
        hv += (reference.R1 - f1) * (lastF2 - f2);
        lastF2 = f2;
    }
    return hv;
}

// a front as 200,001 points of a parametric curve t -> (f1, f2), t uniform in [low, high]; the parametrizations are
// chosen so the points are spread fairly evenly along the curve (ZDT1's steep start is sampled in t = √f1)
static (double F1, double F2)[] Curve(Func<double, (double, double)> at, double low, double high)
    => Enumerable.Range(0, 200_001).Select(i => at(low + (high - low) * i / 200_000.0)).ToArray();

// ZDT3's disconnected front: the nondominated part of a dense f1 grid
static (double F1, double F2)[] Zdt3Front()
{
    var kept = new List<(double, double)>();
    double best = double.PositiveInfinity;
    for (int i = 0; i <= 1_000_000; i++)
    {
        double f1 = i / 1_000_000.0;
        double f2 = 1 - Math.Sqrt(f1) - f1 * Math.Sin(10 * Math.PI * f1);
        if (f2 < best) { best = f2; kept.Add((f1, f2)); }   // ascending f1: nondominated when below all to the left
    }
    return kept.ToArray();
}

// the ZDT problems (as on the NSGA-II page) and the EBN family of the paper's Eq. (7)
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
static (double, double) Ebn(double[] x, double gamma)
    => (Math.Pow(x.Sum(v => Math.Abs(v)) / x.Length, gamma), Math.Pow(x.Sum(v => Math.Abs(v - 1)) / x.Length, gamma));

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

/// <summary>One two-objective test problem with its densely sampled true front.</summary>
/// <param name="Name">The paper's name for it.</param>
/// <param name="N">The number of variables.</param>
/// <param name="Bounds">Each variable's bounds, by index.</param>
/// <param name="F">The two objectives, both minimized.</param>
/// <param name="Front">Points of the true Pareto front, ascending in f1.</param>
record Problem(string Name, int N, Func<int, (double, double)> Bounds, Func<double[], (double, double)> F,
               (double F1, double F2)[] Front);
