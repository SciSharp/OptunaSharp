#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// NSGA-III method page — "What our runs show": part of the paper's Tables III and VII, rerun on NSGAIIISampler.
//
// source: https://doi.org/10.1109/TEVC.2013.2281535 (Deb and Jain, "An Evolutionary Many-Objective Optimization
//         Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I", IEEE TEC 18(4), 2014: §V,
//         Tables I-III (DTLZ1 and DTLZ2, population, generations, IGD), Table II (SBX ηc = 30 with probability 1,
//         polynomial mutation ηm = 20 with probability 1/n) and §V-C, Table VII (DTLZ1 with objective i scaled by
//         10^i))
//         https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html (the page)
//
// Five cases, 20 runs each (seeds 0-19, as the paper's 20 runs), two ways:
//   - "paper settings": NSGAIIISampler with the paper's population (92 for 3 objectives, 212 for 5), its reference
//     points (dividingParameter 12 for 3 objectives: 91 points; 6 for 5: 210 points), SBXCrossover(eta: 30) with
//     crossoverProb 1.0 and PolynomialMutation(eta: 20);
//   - "defaults": NSGAIIISampler() with Optuna's defaults (population 50, dividingParameter 3, uniform crossover,
//     mutation by redrawing).
// The cases and the paper's budgets: DTLZ1 with 3 objectives (400 generations of 92) and 5 (600 of 212); DTLZ2 with 3
// (250 of 92) and 5 (350 of 212); and DTLZ1 with 3 objectives scaled by 10^0, 10^1, 10^2 (400 of 92). Both ways get
// the same number of trials. The measured set is the paper's: the nondominated members of the final population (the
// sampler's parent population of the generation after the last, GetParentPopulation). The metric is the paper's IGD
// (Eq. 6): the mean, over the targeted points Z, of the distance to the nearest member, where Z are the paper's
// reference points placed on the true front (DTLZ1: scaled to the plane where the objectives sum to 0.5; DTLZ2:
// projected onto the unit sphere); on the scaled problem the objectives are divided back by 10^i first, as the paper
// normalizes them by the true front's ideal and nadir points. The program prints the best, median and worst IGD of
// the 20 runs, the paper's statistics, next to the paper's NSGA-III values, and writes the final populations of seed
// 0 to a CSV for draw_nsga_iii.py.
//
// Cost: about 12 million trials, about 5 minutes with 16 parallel studies.
//
//   Run:  dotnet run -c Release examples/methods/nsga-iii/NsgaiiiRuns.cs -- [out.csv] [parallel studies]

using System.Collections.Concurrent;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // millions of INFO lines would drown the tables

const int Seeds = 20;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = args.Length > 0 ? args[0] : Path.Combine(Path.GetTempPath(), "nsga-iii-runs.csv");
// at most 16 studies at once by default, as the other Methods runs (paper audit PA-9)
int parallel = args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : Math.Min(Environment.ProcessorCount, 16);

// name, objectives M, DTLZ number, divisions p, population N, generations, scaled; and the paper's best/median/worst
var cases = new[]
{
    new Case("DTLZ1, M = 3", 3, 1, 12, 92, 400, false, (4.880e-4, 1.308e-3, 4.880e-3)),
    new Case("DTLZ1, M = 5", 5, 1, 6, 212, 600, false, (5.116e-4, 9.799e-4, 1.979e-3)),
    new Case("DTLZ2, M = 3", 3, 2, 12, 92, 250, false, (1.262e-3, 1.357e-3, 2.114e-3)),
    new Case("DTLZ2, M = 5", 5, 2, 6, 212, 350, false, (4.254e-3, 4.982e-3, 5.862e-3)),
    new Case("Scaled DTLZ1, M = 3", 3, 1, 12, 92, 400, true, (3.853e-4, 1.214e-3, 1.103e-2)),
};
var ways = new (string Name, Func<Case, int, NSGAIIISampler> Make, Func<Case, int> Population)[]
{
    ("paper settings", (c, s) => new NSGAIIISampler(populationSize: c.Population, dividingParameter: c.Divisions,
        crossover: new SBXCrossover(eta: 30), crossoverProb: 1.0, mutation: new PolynomialMutation(eta: 20), seed: s),
        c => c.Population),
    ("defaults", (c, s) => new NSGAIIISampler(seed: s), c => 50),
};

var runs = (from c in cases from w in ways from s in Enumerable.Range(0, Seeds) select (c, w, s)).ToList();
var igd = new ConcurrentDictionary<(string Case, string Way, int Seed), double>();
var seed0 = new ConcurrentDictionary<(string Case, string Way), double[][]>();
Parallel.ForEach(runs, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (c, w, s) = run;
    int trials = c.Population * c.Generations;   // the paper's budget, the same for both ways
    var sampler = w.Make(c, s);
    var study = Optuna.CreateStudy(directions: Enumerable.Repeat(StudyDirection.Minimize, c.M).ToArray(), sampler: sampler);
    int n = c.M + (c.Dtlz == 1 ? 5 : 10) - 1;   // the paper's n = M + k − 1, k = 5 for DTLZ1 and 10 for DTLZ2
    study.Optimize(t =>
    {
        var x = new double[n];
        for (int i = 0; i < n; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
        double[] f = c.Dtlz == 1 ? Dtlz1(x, c.M) : Dtlz2(x, c.M);
        if (c.Scaled) for (int i = 0; i < c.M; i++) f[i] *= Math.Pow(10, i);
        return f;
    }, nTrials: trials);

    // the final population after the last elite selection, its nondominated members, back on the unscaled front
    int nextGeneration = trials / w.Population(c);
    var final = sampler.GetParentPopulation(study, nextGeneration)
        .Select(t => t.Values!.Select((v, i) => c.Scaled ? v / Math.Pow(10, i) : v).ToArray()).ToArray();
    var front = final.Where(p => !final.Any(q => Dominates(q, p))).ToArray();
    igd[(c.Name, w.Name, s)] = Igd(Targets(c), front);
    if (s == 0) seed0[(c.Name, w.Name)] = final;
});

Console.WriteLine("**IGD**, the paper's budgets, 20 runs: best, median and worst; lower is better");
Console.WriteLine();
Console.WriteLine("| Case | Generations | The paper (NSGA-III) | NSGAIIISampler, paper settings | NSGAIIISampler, defaults |");
Console.WriteLine("|---|---|---|---|---|");
foreach (var c in cases)
{
    string Cell(string way)
    {
        double[] v = Enumerable.Range(0, Seeds).Select(s => igd[(c.Name, way, s)]).Order().ToArray();
        double median = (v[Seeds / 2 - 1] + v[Seeds / 2]) / 2;   // 20 runs: the mean of the two middle values
        return $"{Short(v[0])}, {Short(median)}, {Short(v[^1])}";
    }
    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
        $"| {c.Name} | {c.Generations} × {c.Population} | {Short(c.Paper.Best)}, {Short(c.Paper.Median)}, {Short(c.Paper.Worst)} | ") +
        $"{Cell("paper settings")} | {Cell("defaults")} |");
}
Console.WriteLine();

// seed 0's final populations of the two 3-objective unscaled cases, for the picture
using (var csv = new StreamWriter(csvPath))
{
    csv.WriteLine("case,way,f1,f2,f3");
    foreach (var ((name, way), population) in seed0.Where(kv => kv.Key.Case is "DTLZ1, M = 3" or "DTLZ2, M = 3").OrderBy(kv => kv.Key))
        foreach (var p in population)
            csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{name}\",{way},{p[0]:R},{p[1]:R},{p[2]:R}"));
}
Console.WriteLine($"populations: {csvPath}");

// the paper's targeted points: its reference points (Das and Dennis, p divisions) placed on the true front
static double[][] Targets(Case c)
{
    var points = new List<double[]>();
    void Fill(int[] counts, int index, int left)
    {
        if (index == counts.Length - 1) { counts[index] = left; points.Add(counts.Select(k => k / (double)c.Divisions).ToArray()); return; }
        for (int k = 0; k <= left; k++) { counts[index] = k; Fill(counts, index + 1, left - k); }
    }
    Fill(new int[c.M], 0, c.Divisions);
    // DTLZ1's front is the plane Σ f = 0.5; DTLZ2's the unit sphere
    return points.Select(r => c.Dtlz == 1
        ? r.Select(v => 0.5 * v).ToArray()
        : r.Select(v => v / Math.Sqrt(r.Sum(u => u * u))).ToArray()).ToArray();
}

// the paper's Eq. (6): the mean over the targets of the distance to the nearest obtained point
static double Igd(double[][] targets, double[][] obtained)
    => targets.Average(z => obtained.Min(a => Math.Sqrt(z.Zip(a, (u, v) => (u - v) * (u - v)).Sum())));

static bool Dominates(double[] a, double[] b)
    => a.Zip(b, (u, v) => u <= v).All(le => le) && a.Zip(b, (u, v) => u < v).Any(lt => lt);

// DTLZ1 (k = 5): f_i = 0.5 (Π_{j<M-i} x_j)(1 − x_{M−i})(1 + g), g = 100 [k + Σ ((x − 0.5)² − cos(20π (x − 0.5)))]
static double[] Dtlz1(double[] x, int m)
{
    double g = 0;
    for (int i = m - 1; i < x.Length; i++) g += Math.Pow(x[i] - 0.5, 2) - Math.Cos(20 * Math.PI * (x[i] - 0.5));
    g = 100 * (x.Length - m + 1 + g);
    var f = new double[m];
    for (int i = 0; i < m; i++)
    {
        double v = 0.5 * (1 + g);
        for (int j = 0; j < m - 1 - i; j++) v *= x[j];
        if (i > 0) v *= 1 - x[m - 1 - i];
        f[i] = v;
    }
    return f;
}

// DTLZ2 (k = 10): f_i = (1 + g)(Π_{j<M-i} cos(x_j π/2)) sin(x_{M−i} π/2), g = Σ (x − 0.5)²
static double[] Dtlz2(double[] x, int m)
{
    double g = 0;
    for (int i = m - 1; i < x.Length; i++) g += Math.Pow(x[i] - 0.5, 2);
    var f = new double[m];
    for (int i = 0; i < m; i++)
    {
        double v = 1 + g;
        for (int j = 0; j < m - 1 - i; j++) v *= Math.Cos(x[j] * Math.PI / 2);
        if (i > 0) v *= Math.Sin(x[m - 1 - i] * Math.PI / 2);
        f[i] = v;
    }
    return f;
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

/// <summary>One of the paper's test cases with its budget and its reported NSGA-III result.</summary>
/// <param name="Name">The case's label.</param>
/// <param name="M">The number of objectives.</param>
/// <param name="Dtlz">1 or 2: which DTLZ problem.</param>
/// <param name="Divisions">The reference points' divisions p (Table I).</param>
/// <param name="Population">The paper's population N (Table I).</param>
/// <param name="Generations">The paper's generations (Tables III and VII).</param>
/// <param name="Scaled">Whether objective i is multiplied by 10^i (§V-C).</param>
/// <param name="Paper">The paper's best, median and worst IGD of NSGA-III over 20 runs.</param>
record Case(string Name, int M, int Dtlz, int Divisions, int Population, int Generations, bool Scaled,
            (double Best, double Median, double Worst) Paper);
