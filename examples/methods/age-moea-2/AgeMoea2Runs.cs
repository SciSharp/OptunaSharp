#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript
#:property ServerGarbageCollection=true

// AGE-MOEA-2 method page — "What our runs show": part of the paper's Table 2 (WFG1-9 with three objectives), rerun.
//
// source: https://doi.org/10.1145/3512290.3528732 (Panichella, "An Improved Pareto Front Modeling Algorithm for
//         Large-scale Many-Objective Optimization", GECCO 2022: §4.1, Table 1 (population 200 for three objectives,
//         200 generations, D = 100 variables, SBX with ηc = 30 always applied, polynomial mutation with ηm = 20 and
//         probability 1/n), Table 2 (HV median and interquartile range over 30 runs), §4.1.3 (the Wilcoxon rank-sum test
//         at α = 0.05))
//         https://github.com/BIMK/PlatEMO (Problems/.../WFG: WFG1.m … WFG9.m, the problems as the paper ran them, with
//         K = M − 1 position variables; Metrics/HV.m: the hypervolume as PlatEMO computes it; Algorithms/.../AGE-MOEA-II:
//         the author's own code; Utility functions/OperatorGA.m: the operator)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html (the page)
//
// OptunaSharp's AGE-MOEA-2 survival (AgeMoea2Survival, a port of pymoo 0.6.1.3's AGEMOEA2Survival) runs in two loops: the
// internal AgeMoea2Optimizer (pymoo's, bit for bit) and the public AgeMoea2Sampler (Optuna's). This file builds as the
// friend assembly OptunaSharp.DotNetRunScript to reach the internal pieces, and runs copies of pymoo's loop and of the
// survival, checked against AgeMoea2Optimizer bit for bit first, so that the operators and the two corrections found on
// the AGE-MOEA page can change (paper audit PA-32: the cut front scored; PA-33: the greedy score divided by the
// candidate's own proximity; PlatEMO's AGE-MOEA-II makes both). Nine ways, 30 runs each (seeds 0-29, as the paper's 30
// runs), the same budget of 200 × 200 = 40,000 evaluations:
//   - "AGE-MOEA-2": the survival as shipped in pymoo's loop with Table 1's operators;
//   - "AGE-MOEA-2 as the paper": with both corrections;
//   - "AGE-MOEA-2 as the paper, PlatEMO's operator": with both, in PlatEMO's loop and operator (paper audit PA-40);
//   - "AgeMoea2Sampler": the public sampler (Optuna's loop, SBXCrossover(eta: 30) with crossoverProb 1.0 and
//     PolynomialMutation(eta: 20), population 200);
//   - "AGE-MOEA" and "AGE-MOEA as the paper, PlatEMO's operator": the 2019 survival, the paper's first baseline;
//   - "NSGA-III": NSGAIIISampler with population 200 and 190 reference points (18 divisions), as §4.1.4;
//   - two ablations of "AGE-MOEA-2 as the paper, PlatEMO's operator", to see which of its two changes brings its gain
//     over AGE-MOEA: AGE-MOEA's Eq. 4 for p with AGE-MOEA-2's geodesic distances ("…, Eq. 4's p"), and Newton-Raphson
//     solved on the member nearest the bisector, Eq. 4's member, not the member nearest the origin ("…, p at the
//     bisector"; paper audit PA-43).
// The problems are WFG1-9 as PlatEMO defines them, with three objectives, D = 100 variables and K = 2 position
// variables. The metric is HV as PlatEMO's HV.m computes it, the paper's platform (the paper's numbers are above what
// the true front's nadir as reference point allows, so they are PlatEMO's): the nondominated members of the final
// population, minus min(their minimum, 0), divided by 1.1 × the range up to the true front's nadir point, rows with a
// value above 1 dropped, the volume up to (1, 1, 1), exact for three objectives. The program prints the median and
// interquartile range of the 30 runs, the paper's statistics, beside the paper's values, with the paper's marks (↑ / ↓:
// better / worse by the rank-sum test, ≈: no significant difference); and writes every run's HV and AGE-MOEA's last
// exponent p to a CSV.
//
// Cost: about 97 million evaluations (2,430 runs), about 33 minutes with 16 parallel runs on a 32-thread desktop (25 for
// the seven ways, 8 more for the two ablations, added later with --resume). --from-csv reprints the tables from
// an earlier run's CSV; --resume runs only the runs a CSV lacks (a way added later) and writes it back whole;
// --check-wfg compares the WFG port with pymoo's WFG on the points wfg_pymoo_reference.py writes.
//
//   Run:  dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- [out.csv] [parallel runs]
//         dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- --from-csv age-moea-2-runs.csv
//         dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- --resume age-moea-2-runs.csv [parallel]
//         dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- --check-wfg wfg-pymoo.json

using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json;
using NumSharp;
using OptunaSharp;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.AgeMoea;
using OptunaSharp.Storages;
using OptunaPM = OptunaSharp.Samplers.Nsgaii.PolynomialMutation;
using PymooPM = OptunaSharp.Samplers.AgeMoea.PolynomialMutation;
using SBXCrossover = OptunaSharp.Samplers.Nsgaii.SBXCrossover;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // millions of INFO lines would drown the tables

const int Seeds = 30, Generations = 200, M = 3, D = 100, N = 200;

// --check-wfg <json>: the WFG port against pymoo's WFG on wfg_pymoo_reference.py's points, then stop
if (args.Length > 1 && args[0] == "--check-wfg")
{
    CheckWfg(args[1]);
    return;
}
// --from-csv <runs.csv>: reprint the tables from an earlier run's numbers instead of running;
// --resume <runs.csv>: run only the (problem, way, seed) runs the CSV lacks, then write it back whole
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
bool resume = args.Length > 1 && args[0] == "--resume";
string[] rest = fromCsv || resume ? args[2..] : args;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv || resume ? args[1]
    : rest.Length > 0 ? rest[0] : Path.Combine(Path.GetTempPath(), "age-moea-2-runs.csv");
// at most 16 runs at once by default, as the other Methods runs (paper audit PA-9); the argument after the CSV's
int parallelAt = fromCsv || resume ? 0 : 1;
int parallel = rest.Length > parallelAt ? int.Parse(rest[parallelAt], CultureInfo.InvariantCulture)
    : Math.Min(Environment.ProcessorCount, 16);

var age2 = new Way("AGE-MOEA-2", Loop.Pymoo, Age2: true, AsThePaper: false);
var age2Paper = new Way("AGE-MOEA-2 as the paper", Loop.Pymoo, Age2: true, AsThePaper: true);
var age2PlatEmo = new Way("AGE-MOEA-2 as the paper, PlatEMO's operator", Loop.PlatEmo, Age2: true, AsThePaper: true);
var sampler2 = new Way("AgeMoea2Sampler", Loop.Sampler, Age2: true, AsThePaper: false);
var age1 = new Way("AGE-MOEA", Loop.Pymoo, Age2: false, AsThePaper: false);
var age1PlatEmo = new Way("AGE-MOEA as the paper, PlatEMO's operator", Loop.PlatEmo, Age2: false, AsThePaper: true);
var nsga3 = new Way("NSGA-III", Loop.Nsga3, Age2: false, AsThePaper: false);
// where AGE-MOEA-2's gain over AGE-MOEA comes from: its geodesic distances with Eq. 4's p, and Newton-Raphson solved on
// the member nearest the bisector (Eq. 4's member) instead of the member nearest the origin (paper audit PA-43)
var age2Eq4 = new Way("AGE-MOEA-2 as the paper, PlatEMO's operator, Eq. 4's p", Loop.PlatEmo, Age2: true,
    AsThePaper: true, Geometry.Eq4);
var age2Bisector = new Way("AGE-MOEA-2 as the paper, PlatEMO's operator, p at the bisector", Loop.PlatEmo, Age2: true,
    AsThePaper: true, Geometry.NewtonAtBisector);
var ways = new[] { age2, age2Paper, age2PlatEmo, sampler2, age1, age1PlatEmo, nsga3, age2Eq4, age2Bisector };

// the copies must be AgeMoea2Optimizer's loop and AgeMoea2Survival's selection: with pymoo's operators and both
// corrections off, 10 generations on WFG4 from seed 0 must end in the same population, bit for bit
{
    var problem = WfgProblem(4);
    var reference = new AgeMoea2Optimizer(problem, N, 10, 0).Run()[^1];
    var copy = RunPymoo(problem, new AgeMoea2Survival(), N, 10, 0, age2, new SimulatedBinaryCrossover(), new PymooPM());
    bool same = reference.F!.Length == copy.Final.F!.Length && reference.F.Zip(copy.Final.F).All(r =>
        r.First.Zip(r.Second).All(v => BitConverter.DoubleToInt64Bits(v.First) == BitConverter.DoubleToInt64Bits(v.Second)));
    Console.WriteLine(same ? "check: the copied loop and survival end where AgeMoea2Optimizer ends, bit for bit (WFG4, 10 generations)"
                           : "check FAILED: the copied loop or survival differs from AgeMoea2Optimizer");
    Console.WriteLine();
    if (!same) return;
}

// the paper's Table 2, three objectives: the median (IQR) of AGE-MOEA-II, AGE-MOEA and NSGA-III, WFG1 to WFG9
var paper = new (double Age2, double Age2Iqr, double Age1, double Age1Iqr, double Nsga3, double Nsga3Iqr)[]
{
    (4.6969e-1, 1.27e-2, 4.4376e-1, 1.56e-2, 3.8954e-1, 1.20e-2),
    (8.8293e-1, 9.80e-3, 8.7808e-1, 6.75e-3, 8.5378e-1, 6.59e-3),
    (3.3085e-1, 7.55e-3, 3.2793e-1, 4.03e-3, 3.2949e-1, 7.75e-3),
    (5.1827e-1, 2.82e-3, 5.1364e-1, 4.19e-3, 4.8723e-1, 2.88e-3),
    (5.0723e-1, 2.95e-3, 5.0431e-1, 2.70e-3, 4.7312e-1, 5.02e-3),
    (4.9923e-1, 5.31e-3, 4.9439e-1, 5.54e-3, 4.5648e-1, 7.10e-3),
    (5.3535e-1, 3.91e-3, 5.2730e-1, 4.16e-3, 4.9211e-1, 8.22e-3),
    (4.8645e-1, 6.75e-3, 4.8521e-1, 4.81e-3, 4.5709e-1, 4.49e-3),
    (4.8294e-1, 9.85e-3, 4.6916e-1, 1.48e-2, 4.4233e-1, 1.14e-2),
};

var results = new ConcurrentDictionary<(int Problem, string Way, int Seed), (double Hv, double P)>();
if (fromCsv || resume)
{
    // problem,"way",seed,hv,p: the way's name is quoted (it may hold a comma)
    foreach (string line in File.ReadLines(csvPath).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["WFGk,", way, ",seed,hv,p"]
        string[] numbers = quoted[2].TrimStart(',').Split(',');
        int problem = int.Parse(quoted[0].TrimEnd(',').Substring(3), CultureInfo.InvariantCulture);
        results[(problem, quoted[1], int.Parse(numbers[0], CultureInfo.InvariantCulture))] =
            (double.Parse(numbers[1], CultureInfo.InvariantCulture), double.Parse(numbers[2], CultureInfo.InvariantCulture));
    }
}
var work = fromCsv ? new List<(int p, Way w, int s)>()
    : (from p in Enumerable.Range(1, 9) from w in ways from s in Enumerable.Range(0, Seeds)
       where !results.ContainsKey((p, w.Name, s)) select (p, w, s))   // all of them, unless resuming
        .OrderBy(r => r.w.Loop == Loop.Nsga3 || r.w.Loop == Loop.Sampler ? 0 : 1).ToList();   // the slow loops first
Parallel.ForEach(work, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (p, w, s) = run;
    double[][] final;
    double exponent = double.NaN;
    if (w.Loop is Loop.Sampler or Loop.Nsga3)
    {
        BaseGASampler sampler = w.Loop == Loop.Sampler
            ? new AgeMoea2Sampler(populationSize: N, mutation: new OptunaPM(eta: 20), crossover: new SBXCrossover(eta: 30),
                crossoverProb: 1.0, seed: s)
            : new NSGAIIISampler(populationSize: N, dividingParameter: 18, crossover: new SBXCrossover(eta: 30),
                crossoverProb: 1.0, mutation: new OptunaPM(eta: 20), seed: s);
        // 40,000 trials of 100 parameters each: the compact finished-trial form keeps 16 such studies in memory at once,
        // and the samplers read it bit for bit as the plain form
        var study = Optuna.CreateStudy(storage: new InMemoryStorage(compactFinishedTrials: true), sampler: sampler,
            directions: Enumerable.Repeat(StudyDirection.Minimize, M).ToArray());
        study.Optimize(t =>
        {
            var z = new double[D];
            for (int i = 0; i < D; i++) z[i] = t.SuggestFloat($"x{i}", 0, 2.0 * (i + 1));
            return Wfg.Evaluate(p, M, z);
        }, nTrials: N * Generations);
        // the final population after the last elite selection
        final = sampler.GetParentPopulation(study, Generations).Select(t => t.Values!.ToArray()).ToArray();
    }
    else
    {
        AgeMoeaSurvival survival = w.Age2 ? new AgeMoea2Survival() : new AgeMoeaSurvival();
        // Table 1's operators: SBX always applied with ηc = 30, every individual mutated with probability 1/n per variable
        var outcome = w.Loop == Loop.PlatEmo
            ? RunPlatEmo(WfgProblem(p), survival, N, N * Generations, s, w)
            : RunPymoo(WfgProblem(p), survival, N, Generations, s, w,
                new SimulatedBinaryCrossover(prob: 1.0, eta: 30), new PymooPM(eta: 20, prob: 1.0));
        final = outcome.Final.F!;
        exponent = outcome.LastP;
    }
    results[(p, w.Name, s)] = (Hv(final, p), exponent);
});

double[] Hvs(int p, Way w) => Enumerable.Range(0, Seeds).Select(s => results[(p, w.Name, s)].Hv).ToArray();
string MedianIqr(double[] v)
{
    double[] q = Quartiles(v);
    return $"{Short(q[1])} ({Short(q[2] - q[0])})";
}

Console.WriteLine($"**AGE-MOEA-2's HV**, median (interquartile range) of {Seeds} runs, WFG1-9 with three objectives, {Generations}");
Console.WriteLine("generations of 200; higher is better. ↑ / ↓: better / worse than AGE-MOEA-2 as shipped by the rank-sum test");
Console.WriteLine("(α = 0.05), ≈: no significant difference");
Console.WriteLine();
Console.WriteLine("| Problem | The paper | AGE-MOEA-2 | As the paper | As the paper, PlatEMO's operator | AgeMoea2Sampler |");
Console.WriteLine("|---|---|---|---|---|---|");
for (int p = 1; p <= 9; p++)
{
    double[] reference = Hvs(p, age2);
    string Marked(Way w) => $"{MedianIqr(Hvs(p, w))} {Mark(Hvs(p, w), reference)}";
    Console.WriteLine($"| WFG{p} | {Short(paper[p - 1].Age2)} ({Short(paper[p - 1].Age2Iqr)}) | {MedianIqr(reference)} | " +
                      $"{Marked(age2Paper)} | {Marked(age2PlatEmo)} | {Marked(sampler2)} |");
}
Console.WriteLine();

Console.WriteLine("**The baselines' HV**, median (interquartile range); AGE-MOEA and NSGA-III marked against AGE-MOEA-2 as shipped,");
Console.WriteLine("AGE-MOEA as the paper against AGE-MOEA-2 as the paper (both with PlatEMO's operator)");
Console.WriteLine();
Console.WriteLine("| Problem | The paper: AGE-MOEA | AGE-MOEA | As the paper, PlatEMO's operator | The paper: NSGA-III | NSGA-III |");
Console.WriteLine("|---|---|---|---|---|---|");
for (int p = 1; p <= 9; p++)
{
    var row = paper[p - 1];
    Console.WriteLine($"| WFG{p} | {Short(row.Age1)} ({Short(row.Age1Iqr)}) | {MedianIqr(Hvs(p, age1))} {Mark(Hvs(p, age1), Hvs(p, age2))} | " +
                      $"{MedianIqr(Hvs(p, age1PlatEmo))} {Mark(Hvs(p, age1PlatEmo), Hvs(p, age2PlatEmo))} | " +
                      $"{Short(row.Nsga3)} ({Short(row.Nsga3Iqr)}) | {MedianIqr(Hvs(p, nsga3))} {Mark(Hvs(p, nsga3), Hvs(p, age2))} |");
}
Console.WriteLine();

// how far each way's medians are from the paper's medians for the same algorithm: the lowest and the highest ratio
Console.WriteLine("**Median HV over the paper's median** for the same algorithm (Table 2), the lowest and the highest of WFG1-9");
Console.WriteLine();
Console.WriteLine("| Way | Against | Lowest | Highest |");
Console.WriteLine("|---|---|---|---|");
void Ratios(Way w, string against, Func<int, double> paperMedian)
{
    var ratios = Enumerable.Range(1, 9).Select(p => (p, r: Quartiles(Hvs(p, w))[1] / paperMedian(p))).ToArray();
    var low = ratios.MinBy(x => x.r);
    var high = ratios.MaxBy(x => x.r);
    Console.WriteLine($"| {w.Name} | {against} | {Short(low.r)} (WFG{low.p}) | {Short(high.r)} (WFG{high.p}) |");
}
foreach (Way w in new[] { age2, age2Paper, age2PlatEmo, sampler2 })
    Ratios(w, "AGE-MOEA-II", p => paper[p - 1].Age2);
foreach (Way w in new[] { age1, age1PlatEmo })
    Ratios(w, "AGE-MOEA", p => paper[p - 1].Age1);
Ratios(nsga3, "NSGA-III", p => paper[p - 1].Nsga3);
Console.WriteLine();

// the paper's Table 3 for these nine problems: how often the first beats the second significantly, ties, or loses
string Tally(Way first, Way second)
{
    int wins = 0, losses = 0;
    for (int p = 1; p <= 9; p++)
    {
        string mark = Mark(Hvs(p, first), Hvs(p, second));
        if (mark == "↑") wins++;
        else if (mark == "↓") losses++;
    }
    return $"{wins} | {9 - wins - losses} | {losses}";
}
Console.WriteLine("**Significant wins, ties and losses on WFG1-9** by the rank-sum test (α = 0.05), and the paper's (Table 2's");
Console.WriteLine("marks for these nine problems with three objectives)");
Console.WriteLine();
Console.WriteLine("| Comparison | Wins | Ties | Losses | The paper |");
Console.WriteLine("|---|---|---|---|---|");
Console.WriteLine($"| AGE-MOEA-2 vs AGE-MOEA, both as shipped | {Tally(age2, age1)} | 7, 2, 0 |");
Console.WriteLine($"| AGE-MOEA-2 vs AGE-MOEA, both as the paper with PlatEMO's operator | {Tally(age2PlatEmo, age1PlatEmo)} | 7, 2, 0 |");
Console.WriteLine($"| AGE-MOEA-2 as shipped vs NSGA-III | {Tally(age2, nsga3)} | 8, 1, 0 |");
Console.WriteLine($"| AGE-MOEA-2 as the paper with PlatEMO's operator vs NSGA-III | {Tally(age2PlatEmo, nsga3)} | 8, 1, 0 |");
Console.WriteLine($"| AgeMoea2Sampler vs NSGA-III, both in Optuna's loop | {Tally(sampler2, nsga3)} | — |");
Console.WriteLine();

Console.WriteLine("**Where the gain over AGE-MOEA comes from**: the survival as the paper with PlatEMO's operator, HV median");
Console.WriteLine("(interquartile range), from AGE-MOEA's estimate and distances to AGE-MOEA-2's one change at a time, marked");
Console.WriteLine("against AGE-MOEA-2 (the last column)");
Console.WriteLine();
Console.WriteLine("| Problem | AGE-MOEA: Eq. 4, Lp distances | Eq. 4, geodesic distances | Newton-Raphson at the bisector, geodesic | AGE-MOEA-2: Newton-Raphson nearest the origin, geodesic |");
Console.WriteLine("|---|---|---|---|---|");
for (int p = 1; p <= 9; p++)
{
    double[] reference = Hvs(p, age2PlatEmo);
    string Marked(Way w) => $"{MedianIqr(Hvs(p, w))} {Mark(Hvs(p, w), reference)}";
    Console.WriteLine($"| WFG{p} | {Marked(age1PlatEmo)} | {Marked(age2Eq4)} | {Marked(age2Bisector)} | {MedianIqr(reference)} |");
}
Console.WriteLine();

Console.WriteLine("**The exponent p** estimated in the last generation, median (interquartile range) of the runs. WFG1 and WFG2");
Console.WriteLine("are convex, WFG3's front is a line, and WFG4-9's true front is the unit sphere after normalization: p = 2");
Console.WriteLine();
Console.WriteLine("| Problem | AGE-MOEA-2 | As the paper, PlatEMO's operator | Newton-Raphson at the bisector | AGE-MOEA as the paper (Eq. 4) |");
Console.WriteLine("|---|---|---|---|---|");
for (int p = 1; p <= 9; p++)
{
    string Pm(Way w)
    {
        double[] q = Quartiles(Enumerable.Range(0, Seeds).Select(s => results[(p, w.Name, s)].P));
        return $"{Short(q[1])} ({Short(q[2] - q[0])})";
    }
    Console.WriteLine($"| WFG{p} | {Pm(age2)} | {Pm(age2PlatEmo)} | {Pm(age2Bisector)} | {Pm(age1PlatEmo)} |");
}
Console.WriteLine();
if (fromCsv) return;   // the numbers came from this CSV; there is nothing new to write

using (var csv = new StreamWriter(csvPath))
{
    csv.WriteLine("problem,way,seed,hv,p");
    foreach (var ((p, way, seed), r) in results.OrderBy(kv => kv.Key))
        csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"WFG{p},\"{way}\",{seed},{r.Hv:R},{r.P:R}"));
}
Console.WriteLine($"runs: {csvPath}");

// a WFG problem as AGE-MOEA's loop evaluates it: z_i in [0, 2i], minimized, unconstrained
static AgeMoeaProblem WfgProblem(int problem)
    => new FunctionProblem(D, M, new double[D], Wfg.Upper(D), z => Wfg.Evaluate(problem, M, z));

// HV as PlatEMO's HV.m computes it, for three objectives: the nondominated members (Population.best), minus
// min(their minimum, 0), divided by 1.1 × the range up to the true front's nadir point (GetOptimum's maximum: 2, 4, 6;
// WFG3's degenerate line reaches only 1, 2, 6), rows with a value above 1 dropped, the exact volume up to (1, 1, 1)
static double Hv(double[][] population, int problem)
{
    double[][] front = population.Where(a => !population.Any(b => Dominates(b, a))).ToArray();
    double[] fmax = problem == 3 ? new[] { 1.0, 2.0, 6.0 } : new[] { 2.0, 4.0, 6.0 };
    double[] fmin = Enumerable.Range(0, M).Select(k => Math.Min(front.Min(a => a[k]), 0)).ToArray();
    double[][] scaled = front.Select(a => a.Select((v, k) => (v - fmin[k]) / ((fmax[k] - fmin[k]) * 1.1)).ToArray())
        .Where(a => a.All(v => v <= 1)).ToArray();
    return scaled.Length == 0 ? 0 : Hypervolume.ComputeHypervolume(scaled, new[] { 1.0, 1.0, 1.0 });
}

// the WFG port against pymoo's WFG on the points wfg_pymoo_reference.py wrote (k = 4 position variables, which pymoo
// requires at least; the measurement uses PlatEMO's K = M − 1 = 2): the largest relative difference per problem, over
// the random points and over the points whose distance variables sit at their optimum (0.35 of their range). WFG1 is
// the one that differs, by design: PlatEMO rounds b_flat to four decimals, pymoo does not, and at the optimum pymoo's
// leftover 1e-16 becomes 0.48 under WFG1's b_poly(·, 0.02), so pymoo's WFG1 optimum sits off the true front.
static void CheckWfg(string path)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(path));
    double[][] Rows(string name) => doc.RootElement.GetProperty(name).EnumerateArray()
        .Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
    double[][] x = Rows("x");
    int random = doc.RootElement.GetProperty("random").GetInt32();
    for (int p = 1; p <= 9; p++)
    {
        double[][] f = Rows($"wfg{p}");
        double Worst(int from, int to)
        {
            double worst = 0;
            for (int i = from; i < to; i++)
            {
                double[] ours = Wfg.Evaluate(p, 3, x[i], 4);
                for (int k = 0; k < 3; k++)
                    worst = Math.Max(worst, Math.Abs(ours[k] - f[i][k]) / Math.Max(1e-12, Math.Abs(f[i][k])));
            }
            return worst;
        }
        Console.WriteLine($"WFG{p}: largest relative difference {Short(Worst(0, random))} on {random} random points, " +
                          $"{Short(Worst(random, x.Length))} on {x.Length - random} at the optimum");
    }
}

// pymoo's generational loop as AgeMoea2Optimizer.Run runs it (initial sampling, duplicate elimination, survival of the
// whole first population, then mating, evaluation and survival of parents + offspring), with the survival and the
// operators passed in and the selection from Select
static Outcome RunPymoo(AgeMoeaProblem problem, AgeMoeaSurvival survival, int popSize, int generations, int seed, Way way,
                        SimulatedBinaryCrossover crossover, PymooPM mutation)
{
    NumPyRandom rng = new LazyRandomState(seed).Rng;
    var duplicates = new DuplicateElimination();
    var mating = new Mating(new TournamentSelection(), crossover, mutation, duplicates);
    var outcome = new Outcome();
    Population pop = duplicates.Do(Population.New(new FloatRandomSampling().Do(problem, popSize, rng)));
    Evaluate(problem, pop);
    pop = Select(survival, pop, pop.Count, way, outcome);
    for (int gen = 2; gen <= generations; gen++)
    {
        Population offspring = mating.Do(problem, pop, popSize, rng);
        if (offspring.Count == 0) break;   // pymoo stops when no unique offspring can be made
        Evaluate(problem, offspring);
        pop = Select(survival, Population.Merge(pop, offspring), popSize, way, outcome);
    }
    outcome.Final = pop;
    return outcome;
}

// PlatEMO's loop (AGEMOEAII.m, AGEMOEA.m) with its GA operator (OperatorGA.m, GAreal), for the same number of
// evaluations: a random first population scored by the survival; then binary tournaments on (front, −score) drawn with
// replacement (TournamentSelection.m), floor(N/2) pairs crossed by the original SBX (β from the spread distribution, a
// random sign, half of the variables left as they were) with Table 1's ηc = 30 and probability 1, the children clipped
// to the box, each variable mutated with probability 1/n by polynomial mutation with ηm = 20, and the survival of
// parents and children; no duplicate removal. The uniform numbers come from numpy's MT19937 stream.
static Outcome RunPlatEmo(AgeMoeaProblem problem, AgeMoeaSurvival survival, int popSize, int budget, int seed, Way way)
{
    NumPyRandom rng = new LazyRandomState(seed).Rng;
    double[] buffer = Array.Empty<double>();
    int next = 0;
    double U()   // one uniform number in [0, 1), drawn from the stream in blocks
    {
        if (next == buffer.Length) { buffer = NpRandom.Random(rng, 4096); next = 0; }
        return buffer[next++];
    }

    var outcome = new Outcome();
    int d = problem.NVar;
    const double EtaC = 30, EtaM = 20;
    var first = new double[popSize][];
    for (int i = 0; i < popSize; i++)
    {
        first[i] = new double[d];
        for (int j = 0; j < d; j++) first[i][j] = problem.Xl[j] + (problem.Xu[j] - problem.Xl[j]) * U();
    }
    Population pop = Population.New(first);
    Evaluate(problem, pop);
    int evaluations = popSize;
    pop = Select(survival, pop, popSize, way, outcome);
    while (evaluations < budget)
    {
        // tournament: the better rank by front, then by descending score, ties by position (MATLAB's sortrows)
        int[] order = Enumerable.Range(0, pop.Count)
            .OrderBy(i => pop.Rank![i]).ThenByDescending(i => pop.Crowding![i]).ThenBy(i => i).ToArray();
        var rank = new int[pop.Count];
        for (int k = 0; k < order.Length; k++) rank[order[k]] = k;
        var pool = new int[popSize];
        for (int i = 0; i < popSize; i++)
        {
            int a = (int)(U() * pop.Count), b = (int)(U() * pop.Count);
            pool[i] = rank[a] <= rank[b] ? a : b;
        }

        int pairs = popSize / 2;
        var children = new double[2 * pairs][];
        for (int pair = 0; pair < pairs; pair++)
        {
            double[] p1 = pop.X[pool[pair]], p2 = pop.X[pool[pairs + pair]];
            var c1 = new double[d];
            var c2 = new double[d];
            for (int j = 0; j < d; j++)
            {
                double mu = U();
                double beta = mu <= 0.5 ? Math.Pow(2 * mu, 1 / (EtaC + 1)) : Math.Pow(2 - 2 * mu, -1 / (EtaC + 1));
                if (U() < 0.5) beta = -beta;   // (−1)^randi([0, 1]): the children swap sides
                if (U() < 0.5) beta = 1;       // half of the variables stay as the parents have them
                c1[j] = (p1[j] + p2[j]) / 2 + beta * (p1[j] - p2[j]) / 2;
                c2[j] = (p1[j] + p2[j]) / 2 - beta * (p1[j] - p2[j]) / 2;
            }
            children[2 * pair] = c1;
            children[2 * pair + 1] = c2;
        }
        foreach (double[] child in children)
            for (int j = 0; j < d; j++)
            {
                double lo = problem.Xl[j], hi = problem.Xu[j];
                child[j] = Math.Min(Math.Max(child[j], lo), hi);   // the original SBX can leave the box: clip
                if (U() >= 1.0 / d) continue;
                double mu = U(), y = (child[j] - lo) / (hi - lo);
                double step = mu <= 0.5
                    ? Math.Pow(2 * mu + (1 - 2 * mu) * Math.Pow(1 - y, EtaM + 1), 1 / (EtaM + 1)) - 1
                    : 1 - Math.Pow(2 * (1 - mu) + 2 * (mu - 0.5) * Math.Pow(y, EtaM + 1), 1 / (EtaM + 1));
                child[j] += (hi - lo) * step;
            }

        Population offspring = Population.New(children);
        Evaluate(problem, offspring);
        evaluations += children.Length;
        pop = Select(survival, Population.Merge(pop, offspring), popSize, way, outcome);
    }
    outcome.Final = pop;
    return outcome;
}

static void Evaluate(AgeMoeaProblem problem, Population pop) => (pop.F, pop.CV) = problem.Evaluate(pop.X);

// the environmental selection: a copy of AgeMoeaSurvival.SelectMask (pymoo's AGEMOEASurvival._do, which AGE-MOEA-2
// inherits) with the cut-front switch of the AGE-MOEA page (paper audit PA-32): off, the front being cut keeps a score of
// 0 unless it is the first; on, it is scored by 1 / proximity as the paper and PlatEMO do. Records the exponent p.
static Population Select(AgeMoeaSurvival survival, Population pop, int nSurvive, Way way, Outcome outcome)
{
    double[][] f = pop.F!;
    int nInd = f.Length, nObj = f[0].Length;
    var frontNo = Enumerable.Repeat(int.MaxValue, nInd).ToArray();
    var fronts = NonDominatedSorting.Do(f, pop.CV, nSurvive);
    for (int i = 0; i < fronts.Count; i++)
        foreach (int index in fronts[i]) frontNo[index] = i;
    pop.Rank = (int[])frontNo.Clone();
    int maxFNo = frontNo.Where(v => v != int.MaxValue).Max();
    var selected = Enumerable.Range(0, nInd).Select(i => frontNo[i] < maxFNo).ToArray();
    var crowding = new double[nInd];

    // the first front: the greedy diversity / proximity score, which also estimates p and the normalization
    int[] first = Enumerable.Range(0, nInd).Where(i => frontNo[i] == 0).ToArray();
    double[][] front1 = first.Select(i => (double[])f[i].Clone()).ToArray();
    double[] ideal = Enumerable.Range(0, nObj).Select(j => front1.Min(row => row[j])).ToArray();
    var (scores, p, normalization) = Score(survival, front1, ideal, way);
    outcome.LastP = p;
    for (int k = 0; k < first.Length; k++) crowding[first[k]] = scores[k];

    // the later fronts: 1 / the Minkowski-p distance of f / normalization to the ideal point, as pymoo does
    for (int fi = 1; fi <= (way.AsThePaper ? maxFNo : maxFNo - 1); fi++)
    {
        int[] members = Enumerable.Range(0, nInd).Where(i => frontNo[i] == fi).ToArray();
        double[][] scaled = members.Select(i => f[i].Select((v, j) => v / normalization[j]).ToArray()).ToArray();
        double[] distance = AgeMoeaSurvival.MinkowskiDistancesToPoint(scaled, ideal, p);
        for (int k = 0; k < members.Length; k++) crowding[members[k]] = 1.0 / distance[k];
    }

    // fill up from the cut front by descending score (np.argsort ascending, ties by index, reversed)
    int[] last = Enumerable.Range(0, nInd).Where(i => frontNo[i] == maxFNo).ToArray();
    int[] order = Enumerable.Range(0, last.Length).OrderBy(k => crowding[last[k]]).ThenBy(k => k).Reverse().ToArray();
    int take = nSurvive - selected.Count(b => b);
    for (int k = 0; k < take && k < order.Length; k++) selected[last[order[k]]] = true;
    pop.Crowding = crowding;
    return pop.Subset(selected);
}

// the first front's greedy score: a copy of AgeMoeaSurvival.SurvivalScore (pymoo's survival_score) with the proximity
// switch of the AGE-MOEA page (paper audit PA-33): off, a candidate's distance to an already-scored member is divided by
// that member's norm (pymoo's transposed meshgrid); on (the way's AsThePaper), by the candidate's own norm, as the paper
// and PlatEMO do. The survival passed in supplies the distances (Lp or geodesic) and, unless the way says otherwise,
// the geometry (Eq. 4, or Newton-Raphson on the member nearest the origin).
static (double[] Scores, double P, double[] Normalization) Score(AgeMoeaSurvival survival, double[][] front,
                                                                 double[] ideal, Way way)
{
    bool ownProximity = way.AsThePaper;
    int m = front.Length, n = front[0].Length;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) front[i][j] = AgeMoeaSurvival.Round12(front[i][j]);   // np.round(front, 12)
    var scores = new double[m];
    if (m < n)   // fewer members than objectives: no geometry, all scores 0
        return (scores, 1.0, Enumerable.Range(0, n).Select(j => front.Max(row => row[j])).ToArray());

    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) front[i][j] -= ideal[j];
    int[] extreme = AgeMoeaSurvival.FindCornerSolutions(front);
    double[] normalization;
    (front, normalization) = AgeMoeaSurvival.Normalize(front, extreme);
    var selected = new bool[m];
    foreach (int e in extreme) { scores[e] = double.PositiveInfinity; selected[e] = true; }
    double p = way.Geometry switch
    {
        Geometry.Eq4 => new AgeMoeaSurvival().ComputeGeometry(front, extreme, n),   // AGE-MOEA's Eq. 4 at the bisector
        Geometry.NewtonAtBisector => NewtonAtBisector(front, extreme, n),
        _ => survival.ComputeGeometry(front, extreme, n),
    };
    double[] norm = AgeMoeaSurvival.RowNorms(front, p);
    double[][] distance = survival.PairwiseDistances(front, p);   // symmetric, bit for bit

    var remaining = Enumerable.Range(0, m).Where(i => !selected[i]).ToList();
    // the scored set, grown as members join (the library rebuilds it in index order every iteration; the sum of the two
    // smallest distances does not depend on the order, so the bits are the same)
    var scored = Enumerable.Range(0, m).Where(i => selected[i]).ToList();
    int alreadySelected = scored.Count;
    for (int iter = 0; iter < m - alreadySelected; iter++)
    {
        int bestPos = -1;
        double bestValue = double.NegativeInfinity;
        for (int r = 0; r < remaining.Count; r++)
        {
            int candidate = remaining[r];
            double value;
            if (scored.Count > 1)
            {
                double m1 = double.PositiveInfinity, m2 = double.PositiveInfinity;
                foreach (int c in scored)
                {
                    double v = ownProximity ? distance[candidate][c] / norm[candidate] : distance[c][candidate] / norm[c];
                    if (v < m1) { m2 = m1; m1 = v; }
                    else if (v < m2) m2 = v;
                }
                value = m1 + m2;
            }
            else
            {
                int c = scored[0];
                value = ownProximity ? distance[candidate][c] / norm[candidate] : distance[c][candidate] / norm[c];
            }
            if (bestPos == -1 || value > bestValue) { bestValue = value; bestPos = r; }   // np.argmax: the first maximum
        }
        int best = remaining[bestPos];
        remaining.RemoveAt(bestPos);
        selected[best] = true;
        scored.Add(best);
        scores[best] = bestValue;
    }
    return (scores, p, normalization);
}

// AGE-MOEA-2's Newton-Raphson (pymoo's find_zero, with its guards) solved on the member AGE-MOEA's Eq. 4 uses, the
// non-extreme member nearest the diagonal from the origin to (1, ..., 1), instead of the member nearest the origin
static double NewtonAtBisector(double[][] front, int[] extreme, int n)
{
    double[] d = AgeMoeaSurvival.PointToLineDistance(front, new double[n], Enumerable.Repeat(1.0, n).ToArray());
    foreach (int e in extreme) d[e] = double.PositiveInfinity;
    int index = 0;
    for (int i = 1; i < d.Length; i++)
        if (d[i] < d[index]) index = i;   // the first of equal distances, as np.argmin
    double p = AgeMoea2Survival.FindZero(front[index], n, 0.001);
    if (double.IsNaN(p) || p <= 0.1) p = 1.0;
    else if (p > 20) p = 20.0;
    return p;
}

// whether a dominates b: no worse in every objective and better in one
static bool Dominates(double[] a, double[] b)
{
    bool better = false;
    for (int k = 0; k < a.Length; k++)
    {
        if (a[k] > b[k]) return false;
        if (a[k] < b[k]) better = true;
    }
    return better;
}

// the paper's marks: the two-sided Wilcoxon rank-sum test at α = 0.05 as MATLAB's ranksum computes it for samples this
// size (the normal approximation with the tie and continuity corrections); higher HV is better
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
    double z = (w - mean - 0.5 * Math.Sign(w - mean)) / sd;
    if (Math.Abs(z) < 1.959963984540054) return "≈";
    return z > 0 ? "↑" : "↓";   // a larger rank sum means larger HV, better than the reference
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

/// <summary>Which generational loop a way runs in.</summary>
enum Loop
{
    /// <summary>pymoo's loop as AgeMoea2Optimizer runs it, with pymoo's bounded SBX.</summary>
    Pymoo,

    /// <summary>PlatEMO's loop with its operator (the original SBX, clipped to the box).</summary>
    PlatEmo,

    /// <summary>Optuna's loop through the public AgeMoea2Sampler.</summary>
    Sampler,

    /// <summary>Optuna's loop through NSGAIIISampler.</summary>
    Nsga3,
}

/// <summary>One way of running the comparison.</summary>
/// <param name="Name">The label in the tables and the CSV.</param>
/// <param name="Loop">The generational loop and its operators.</param>
/// <param name="Age2">Whether the survival is AGE-MOEA-2's (Newton-Raphson, geodesic) or AGE-MOEA's (Eq. 4, Lp).</param>
/// <param name="AsThePaper">Whether pymoo's two departures (paper audit PA-32, PA-33) are corrected, as PlatEMO does.</param>
/// <param name="Geometry">Where the exponent p comes from: the survival's own estimate unless an ablation says otherwise.</param>
record Way(string Name, Loop Loop, bool Age2, bool AsThePaper, Geometry Geometry = Geometry.Own);

/// <summary>How a way's survival estimates the exponent p of the first front's Lp surface.</summary>
enum Geometry
{
    /// <summary>The survival's own: Eq. 4 for AGE-MOEA, Newton-Raphson on the member nearest the origin for AGE-MOEA-2.</summary>
    Own,

    /// <summary>Newton-Raphson on the member nearest the bisector, the member Eq. 4 uses (paper audit PA-43).</summary>
    NewtonAtBisector,

    /// <summary>AGE-MOEA's Eq. 4, whatever the survival's distances.</summary>
    Eq4,
}

/// <summary>What a run of the copied loops leaves behind, filled in as it goes.</summary>
sealed class Outcome
{
    /// <summary>The population after the last generation's survival.</summary>
    public Population Final = Population.Empty();

    /// <summary>The exponent p the last survival estimated (1 when the first front had fewer points than objectives).</summary>
    public double LastP = double.NaN;
}

/// <summary>
///     WFG1-9 as PlatEMO defines them (Huband et al.'s toolkit; Problems/Multi-objective optimization/WFG): the decision
///     variables z_i in [0, 2i], K position variables (PlatEMO's default M − 1) and the rest distance variables; the
///     objectives f_m = x_M + 2m h_m(x). PlatEMO rounds b_flat to 1e-4, which pymoo's WFG does not.
/// </summary>
static class Wfg
{
    /// <summary>The upper bounds 2, 4, …, 2D of the decision variables.</summary>
    /// <param name="d">The number of decision variables.</param>
    /// <returns>The bounds, one per variable.</returns>
    public static double[] Upper(int d) => Enumerable.Range(1, d).Select(i => 2.0 * i).ToArray();

    /// <summary>The objective vector of one solution (PlatEMO's CalObj for one row).</summary>
    /// <param name="problem">1 to 9.</param>
    /// <param name="m">The number of objectives.</param>
    /// <param name="z">The decision vector, z_i in [0, 2i].</param>
    /// <param name="kPos">The number of position variables; 0 or less means PlatEMO's M − 1.</param>
    /// <returns>The M objective values.</returns>
    public static double[] Evaluate(int problem, int m, double[] z, int kPos = 0)
    {
        int d = z.Length, k = kPos > 0 ? kPos : m - 1, l = d - k;
        var y = new double[d];
        for (int i = 0; i < d; i++) y[i] = z[i] / (2.0 * (i + 1));
        var t = (double[])y.Clone();
        double[] reduced;
        switch (problem)
        {
            case 1:
                for (int i = k; i < d; i++) t[i] = BFlat(SLinear(t[i], 0.35), 0.8, 0.75, 0.85);
                for (int i = 0; i < d; i++) t[i] = Math.Pow(t[i], 0.02);
                reduced = Reduce(t, k, l, m, (from, count) => RSumWeighted(t, from, count));
                break;
            case 2:
            case 3:
            {
                for (int i = k; i < d; i++) t[i] = SLinear(t[i], 0.35);
                // the distance variables reduced in pairs: r_nonsep(·, 2)
                var t2 = new double[k + l / 2];
                Array.Copy(t, t2, k);
                for (int j = 0; j < l / 2; j++)
                {
                    double a = t[k + 2 * j], b = t[k + 2 * j + 1];
                    t2[k + j] = (a + b + 2 * Math.Abs(a - b)) / 3;
                }
                reduced = Reduce(t2, k, l / 2, m, (from, count) => Mean(t2, from, count));
                break;
            }
            case 4:
                for (int i = 0; i < d; i++) t[i] = SMulti(t[i], 30, 10, 0.35);
                reduced = Reduce(t, k, l, m, (from, count) => Mean(t, from, count));
                break;
            case 5:
                for (int i = 0; i < d; i++) t[i] = SDecept(t[i], 0.35, 0.001, 0.05);
                reduced = Reduce(t, k, l, m, (from, count) => Mean(t, from, count));
                break;
            case 6:
                for (int i = k; i < d; i++) t[i] = SLinear(t[i], 0.35);
                reduced = Reduce(t, k, l, m, (from, count) => RNonsep(t, from, count));
                break;
            case 7:
            {
                // b_param on the position variables, driven by the mean of the variables after each
                double[] after = MeansAfter(y);
                for (int i = 0; i < k; i++) t[i] = BParam(y[i], after[i]);
                for (int i = k; i < d; i++) t[i] = SLinear(t[i], 0.35);
                reduced = Reduce(t, k, l, m, (from, count) => Mean(t, from, count));
                break;
            }
            case 8:
            {
                // b_param on the distance variables, driven by the mean of the variables before each
                double[] before = MeansBefore(y);
                for (int i = k; i < d; i++) t[i] = SLinear(BParam(y[i], before[i]), 0.35);
                reduced = Reduce(t, k, l, m, (from, count) => Mean(t, from, count));
                break;
            }
            default:
            {
                // b_param on every variable but the last, then the deceptive and multimodal shifts, then non-separable sums
                double[] after = MeansAfter(y);
                for (int i = 0; i < d - 1; i++) t[i] = BParam(y[i], after[i]);
                for (int i = 0; i < d; i++) t[i] = i < k ? SDecept(t[i], 0.35, 0.001, 0.05) : SMulti(t[i], 30, 95, 0.35);
                reduced = Reduce(t, k, l, m, (from, count) => RNonsep(t, from, count));
                break;
            }
        }
        return Shape(problem, m, reduced);
    }

    /// <summary>The M reduced variables: each of the first M − 1 from its group of K / (M − 1) position variables, the
    /// last from the distance variables, by the reduction given.</summary>
    /// <param name="t">The transformed variables.</param>
    /// <param name="k">The number of position variables.</param>
    /// <param name="l">The number of distance variables after any pairing.</param>
    /// <param name="m">The number of objectives.</param>
    /// <param name="reduce">The reduction of a run of variables, given its first index and length.</param>
    /// <returns>The M reduced variables.</returns>
    static double[] Reduce(double[] t, int k, int l, int m, Func<int, int, double> reduce)
    {
        int g = k / (m - 1);
        var r = new double[m];
        for (int i = 0; i < m - 1; i++) r[i] = reduce(i * g, g);
        r[m - 1] = reduce(k, l);
        return r;
    }

    /// <summary>x_i = max(t_M, A_i)(t_i − 0.5) + 0.5 (A = 1, but A = (1, 0, …) for WFG3's degenerate front), then
    /// f_m = x_M + 2m h_m(x) with the problem's shape.</summary>
    /// <param name="problem">1 to 9.</param>
    /// <param name="m">The number of objectives.</param>
    /// <param name="t">The M reduced variables.</param>
    /// <returns>The M objective values.</returns>
    static double[] Shape(int problem, int m, double[] t)
    {
        var x = new double[m];
        for (int i = 0; i < m - 1; i++)
        {
            double a = problem == 3 ? (i == 0 ? 1.0 : 0.0) : 1.0;
            x[i] = Math.Max(t[m - 1], a) * (t[i] - 0.5) + 0.5;
        }
        x[m - 1] = t[m - 1];
        var f = new double[m];
        for (int c = 0; c < m; c++)
        {
            double h = 1;
            if (problem == 1 && c == m - 1)
                h = 1 - x[0] - Math.Cos(10 * Math.PI * x[0] + Math.PI / 2) / 10 / Math.PI;   // mixed
            else if (problem == 2 && c == m - 1)
                h = 1 - x[0] * Math.Pow(Math.Cos(5 * Math.PI * x[0]), 2);                     // disconnected
            else if (problem is 1 or 2)
            {
                for (int j = 0; j < m - 1 - c; j++) h *= 1 - Math.Cos(x[j] * Math.PI / 2);   // convex
                if (c > 0) h *= 1 - Math.Sin(x[m - 1 - c] * Math.PI / 2);
            }
            else if (problem == 3)
            {
                for (int j = 0; j < m - 1 - c; j++) h *= x[j];                               // linear
                if (c > 0) h *= 1 - x[m - 1 - c];
            }
            else
            {
                for (int j = 0; j < m - 1 - c; j++) h *= Math.Sin(x[j] * Math.PI / 2);       // concave
                if (c > 0) h *= Math.Cos(x[m - 1 - c] * Math.PI / 2);
            }
            f[c] = x[m - 1] + 2.0 * (c + 1) * h;
        }
        return f;
    }

    /// <summary>s_linear: the distance of y from its optimum A, scaled to [0, 1].</summary>
    /// <param name="y">The variable in [0, 1].</param>
    /// <param name="a">The optimum.</param>
    /// <returns>The shifted value.</returns>
    static double SLinear(double y, double a) => Math.Abs(y - a) / Math.Abs(Math.Floor(a - y) + a);

    /// <summary>b_flat with PlatEMO's rounding to 1e-4 (half away from zero, as MATLAB's round).</summary>
    /// <param name="y">The variable in [0, 1].</param>
    /// <param name="a">The flat region's value.</param>
    /// <param name="b">The flat region's start.</param>
    /// <param name="c">The flat region's end.</param>
    /// <returns>The biased value.</returns>
    static double BFlat(double y, double a, double b, double c)
    {
        double v = a + Math.Min(0, Math.Floor(y - b)) * a * (b - y) / b - Math.Min(0, Math.Floor(c - y)) * (1 - a) * (y - c) / (1 - c);
        return Math.Round(v * 1e4, MidpointRounding.AwayFromZero) / 1e4;
    }

    /// <summary>s_multi: a multimodal shift with its optimum at C.</summary>
    /// <param name="y">The variable in [0, 1].</param>
    /// <param name="a">The number of minima.</param>
    /// <param name="b">The hill size.</param>
    /// <param name="c">The optimum.</param>
    /// <returns>The shifted value.</returns>
    static double SMulti(double y, double a, double b, double c)
    {
        double u = Math.Abs(y - c) / 2 / (Math.Floor(c - y) + c);
        return (1 + Math.Cos((4 * a + 2) * Math.PI * (0.5 - u)) + 4 * b * u * u) / (b + 2);
    }

    /// <summary>s_decept: a deceptive shift with its optimum at A.</summary>
    /// <param name="y">The variable in [0, 1].</param>
    /// <param name="a">The optimum.</param>
    /// <param name="b">The aperture.</param>
    /// <param name="c">The deceptive minima's value.</param>
    /// <returns>The shifted value.</returns>
    static double SDecept(double y, double a, double b, double c)
        => 1 + (Math.Abs(y - a) - b) * (Math.Floor(y - a + b) * (1 - c + (a - b) / b) / (a - b)
             + Math.Floor(a + b - y) * (1 - c + (1 - a - b) / b) / (1 - a - b) + 1 / b);

    /// <summary>b_param with WFG7-9's constants (A = 0.98/49.98, B = 0.02, C = 50): y raised to a power set by u.</summary>
    /// <param name="y">The variable in [0, 1].</param>
    /// <param name="u">The mean of the variables it depends on.</param>
    /// <returns>The biased value.</returns>
    static double BParam(double y, double u)
    {
        const double A = 0.98 / 49.98, B = 0.02, C = 50;
        return Math.Pow(y, B + (C - B) * (A - (1 - 2 * u) * Math.Abs(Math.Floor(0.5 - u) + A)));
    }

    /// <summary>The mean of the variables after each one (PlatEMO's (fliplr(cumsum(fliplr(y))) − y) / (n − i)); the
    /// last one has none and gets 0.</summary>
    /// <param name="y">The variables.</param>
    /// <returns>One mean per variable.</returns>
    static double[] MeansAfter(double[] y)
    {
        int d = y.Length;
        var means = new double[d];
        double suffix = 0;
        for (int i = d - 1; i >= 0; i--)
        {
            suffix += y[i];
            means[i] = i == d - 1 ? 0 : (suffix - y[i]) / (d - 1 - i);
        }
        return means;
    }

    /// <summary>The mean of the variables before each one (PlatEMO's (cumsum(y) − y) / (i − 1)); the first has none and
    /// gets 0.</summary>
    /// <param name="y">The variables.</param>
    /// <returns>One mean per variable.</returns>
    static double[] MeansBefore(double[] y)
    {
        int d = y.Length;
        var means = new double[d];
        double prefix = 0;
        for (int i = 0; i < d; i++)
        {
            prefix += y[i];
            means[i] = i == 0 ? 0 : (prefix - y[i]) / i;
        }
        return means;
    }

    /// <summary>r_sum with equal weights: the mean of a run of variables.</summary>
    /// <param name="t">The variables.</param>
    /// <param name="from">The run's first index.</param>
    /// <param name="count">The run's length.</param>
    /// <returns>The mean.</returns>
    static double Mean(double[] t, int from, int count)
    {
        double s = 0;
        for (int i = from; i < from + count; i++) s += t[i];
        return s / count;
    }

    /// <summary>r_sum with WFG1's weights 2, 4, …, 2D (each variable's weight twice its 1-based index).</summary>
    /// <param name="t">The variables.</param>
    /// <param name="from">The run's first index.</param>
    /// <param name="count">The run's length.</param>
    /// <returns>The weighted mean.</returns>
    static double RSumWeighted(double[] t, int from, int count)
    {
        double s = 0, w = 0;
        for (int i = from; i < from + count; i++)
        {
            s += t[i] * 2.0 * (i + 1);
            w += 2.0 * (i + 1);
        }
        return s / w;
    }

    /// <summary>r_nonsep with A = the run's length: every variable and its distances to the others, normalized.</summary>
    /// <param name="t">The variables.</param>
    /// <param name="from">The run's first index.</param>
    /// <param name="count">The run's length.</param>
    /// <returns>The reduced value.</returns>
    static double RNonsep(double[] t, int from, int count)
    {
        double total = 0;
        for (int j = 0; j < count; j++)
        {
            double temp = 0;
            for (int q = 0; q <= count - 2; q++) temp += Math.Abs(t[from + j] - t[from + (j + q + 1) % count]);
            total += t[from + j] + temp;
        }
        double half = Math.Ceiling(count / 2.0);
        return total / half / (1 + 2 * count - 2 * half);
    }
}
