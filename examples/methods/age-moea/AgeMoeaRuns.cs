#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript
#:property ServerGarbageCollection=true

// AGE-MOEA method page — "What our runs show": part of the paper's Table 3, rerun on OptunaSharp's AGE-MOEA survival.
//
// source: https://doi.org/10.1145/3321707.3321839 (Panichella, "An Adaptive Evolutionary Algorithm based on
//         Non-Euclidean Geometry for Many-objective Optimization", GECCO 2019: Algorithm 2 (the survival score),
//         §4, Table 1 (population 91 for three objectives and 210 for five, 300 generations, SBX with ηc = 30 always
//         applied, polynomial mutation with ηm = 20 and probability 1/n), Table 3 (IGD mean and standard deviation over
//         50 runs), §4.2 (the Wilcoxon rank-sum test at α = 0.05))
//         https://github.com/BIMK/PlatEMO (Algorithms/.../AGE-MOEA: the author's own code; Problems/.../MaF: MaF1.m,
//         MaF2.m, MaF3.m, the problems and the reference fronts the paper's IGD was measured against, PlatEMO being
//         the paper's platform, §4.1)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html (the page)
//
// OptunaSharp has no AGE-MOEA sampler: the 2019 survival (AgeMoeaSurvival, a port of pymoo 0.6.1.3's AGEMOEASurvival)
// is internal, the base AGE-MOEA-2 is built on, and AgeMoea2Optimizer runs it in pymoo's generational loop. This file
// builds as the friend assembly OptunaSharp.DotNetRunScript to reach them. It runs that loop and the survival itself,
// from copies checked against AgeMoea2Optimizer bit for bit first, so that three things can change: Table 1's operators
// (AgeMoea2Optimizer fixes pymoo's defaults: SBX with probability 0.9 and ηc = 15, mutation of 90% of the individuals)
// and the two places where pymoo's survival departs from the paper and from the author's PlatEMO code:
//   - the cut front: pymoo scores the fronts after the first with range(1, max_f_no), which leaves out the front being
//     cut whenever that is not the first front, so its members survive by their position in the population; Algorithm
//     2 (lines 19-21) and PlatEMO (for i = 2:MaxFNo) score it by 1 / proximity;
//   - the proximity in the greedy score: Algorithm 2 (lines 13-14) and PlatEMO (distances(remaining, selected), rows
//     divided by their own norm) divide a candidate's two nearest distances by the candidate's own proximity; pymoo's
//     np.meshgrid(selected, remaining) reads the transposed rows and divides each distance by the already-scored
//     neighbour's norm, so the candidate's own distance to the ideal point never counts.
// The operators matter too: pymoo's SBX (ported in AgeMoea's SimulatedBinaryCrossover) is Deb's bounded SBX, whose
// spread shrinks near the box's bounds, while PlatEMO, the paper's platform (§4.1), runs the original SBX that Table 1
// cites (Agrawal and Deb 1995) and clips the children to the box (OperatorGA.m, GAreal).
// Six ways, 50 runs each (seeds 0-49, as the paper's 50 runs), the same budget: AGE-MOEA as shipped, with either
// correction, with both (as the paper and PlatEMO), with both and PlatEMO's operator and loop (binary tournaments drawn
// with replacement, OperatorGA's SBX and polynomial mutation, no duplicate removal), and NSGA-III (NSGAIIISampler with
// Table 1's population and operators and Das and Dennis's reference points: 12 divisions for 3 objectives, 91 points;
// 6 for 5, 210 points; Optuna's generational loop and its bounded SBX). The cases: MaF1 (a linear front, inverted),
// MaF2 (concave) and MaF3 (convex, and multimodal) with 3 and 5 objectives and n = M + 9 variables. The measured set is
// the paper's (PlatEMO's Population.best): the nondominated members of the final population. The metric is IGD against
// PlatEMO's reference front for the problem (GetOptimum with 10,000 requested points). The program prints the mean and
// standard deviation of the 50 runs, the paper's statistics, beside the paper's values with the paper's marks (↑ better
// than AGE-MOEA as shipped, ↓ worse, ≈ no significant difference by the rank-sum test); NSGA-III against AGE-MOEA as
// shipped and as the paper; the medians of the survival's variants, the exponent p the last generation estimated
// (Eq. 8) and how many generations cut a front after the first; and on MaF3 how many runs reached the true front (IGD
// below 1: the nearest local front has g = 1, which multiplies the objectives by up to 16). It writes every run's
// numbers and, for the picture, the final population of each way's median run among those that reached the front, for
// the three-objective cases.
//
// Cost: about 81 million evaluations (1,800 runs), about 22 minutes with 16 parallel runs. With --from-csv the program
// reads the runs CSV of an earlier run instead and prints the same tables in a second.
//
//   Run:  dotnet run -c Release examples/methods/age-moea/AgeMoeaRuns.cs -- [out.csv] [parallel runs]
//         dotnet run -c Release examples/methods/age-moea/AgeMoeaRuns.cs -- --from-csv age-moea-runs.csv

using System.Collections.Concurrent;
using System.Globalization;
using NumSharp;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.AgeMoea;
using OptunaPM = OptunaSharp.Samplers.Nsgaii.PolynomialMutation;
using PymooPM = OptunaSharp.Samplers.AgeMoea.PolynomialMutation;
using SBXCrossover = OptunaSharp.Samplers.Nsgaii.SBXCrossover;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // millions of INFO lines would drown the tables

const int Seeds = 50;
const int Generations = 300;
// --from-csv <runs.csv>: reprint the tables from an earlier run's numbers instead of running
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
string[] rest = fromCsv ? args[2..] : args;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv ? args[1] : rest.Length > 0 ? rest[0] : Path.Combine(Path.GetTempPath(), "age-moea-runs.csv");
string frontsPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(csvPath))!,
    Path.GetFileNameWithoutExtension(csvPath) + "-fronts.csv");
// at most 16 runs at once by default, as the other Methods runs (paper audit PA-9)
int parallel = !fromCsv && rest.Length > 1 ? int.Parse(rest[1], CultureInfo.InvariantCulture) : Math.Min(Environment.ProcessorCount, 16);

var shipped = new Way("AGE-MOEA", false, false, false);
var paperWay = new Way("AGE-MOEA as the paper", true, true, false);
var platemo = new Way("AGE-MOEA as the paper, PlatEMO's operator", true, true, true);
var nsga3 = new Way("NSGA-III", false, false, false);
var ways = new[]
{
    shipped,
    new Way("AGE-MOEA, cut front scored", true, false, false),
    new Way("AGE-MOEA, own proximity", false, true, false),
    paperWay,
    platemo,
    nsga3,
};

// the copies must be AgeMoea2Optimizer's loop and AgeMoeaSurvival's selection: with pymoo's operators and both switches
// off, 20 generations on MaF1 from seed 0 must end in the same population, bit for bit
{
    var problem = MaF.Problem(1, 3);
    var reference = new AgeMoea2Optimizer(problem, 91, 20, 0, survival: new AgeMoeaSurvival()).Run()[^1];
    var copy = RunAgeMoea(problem, 91, 20, 0, shipped, new SimulatedBinaryCrossover(), new PymooPM());
    bool same = reference.F!.Length == copy.Final.F!.Length && reference.F.Zip(copy.Final.F).All(r =>
        r.First.Zip(r.Second).All(v => BitConverter.DoubleToInt64Bits(v.First) == BitConverter.DoubleToInt64Bits(v.Second)));
    Console.WriteLine(same ? "check: the copied loop and survival end where AgeMoea2Optimizer ends, bit for bit (MaF1, M = 3, 20 generations)"
                           : "check FAILED: the copied loop or survival differs from AgeMoea2Optimizer");
    Console.WriteLine();
    if (!same) return;
}

// name, problem, objectives, population, Das and Dennis divisions, and the paper's mean (sd) of AGE-MOEA and NSGA-III
var cases = new[]
{
    new Case("MaF1, M = 3", 1, 3, 91, 12, (4.3056e-2, 4.25e-4), (6.1953e-2, 2.14e-3)),
    new Case("MaF2, M = 3", 2, 3, 91, 12, (3.1031e-2, 6.56e-4), (3.6179e-2, 8.14e-4)),
    new Case("MaF3, M = 3", 3, 3, 91, 12, (5.1510e-1, 1.41e+0), (2.3782e+0, 3.59e+0)),
    new Case("MaF1, M = 5", 1, 5, 210, 6, (1.1017e-1, 1.61e-3), (1.8400e-1, 9.92e-3)),
    new Case("MaF2, M = 5", 2, 5, 210, 6, (9.2976e-2, 1.10e-3), (1.1296e-1, 3.08e-3)),
    new Case("MaF3, M = 5", 3, 5, 210, 6, (5.4560e-2, 8.97e-4), (1.3713e+0, 2.89e+0)),
};
var targets = cases.ToDictionary(c => c.Name, c => MaF.Optimum(c.Problem, c.M));

var results = new ConcurrentDictionary<(string Case, string Way, int Seed), Result>();
if (fromCsv)
{
    // "case","way",seed,igd,p,cut_beyond_first: two quoted fields (the case names hold a comma), then four numbers
    foreach (string line in File.ReadLines(csvPath).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["", case, ",", way, ",seed,igd,p,cut"]
        string[] numbers = quoted[4].TrimStart(',').Split(',');
        results[(quoted[1], quoted[3], int.Parse(numbers[0], CultureInfo.InvariantCulture))] = new Result(
            double.Parse(numbers[1], CultureInfo.InvariantCulture), double.Parse(numbers[2], CultureInfo.InvariantCulture),
            int.Parse(numbers[3], CultureInfo.InvariantCulture), Array.Empty<double[]>());
    }
}
var work = fromCsv ? new List<(Case c, Way w, int s)>()
    : (from c in cases from w in ways from s in Enumerable.Range(0, Seeds) select (c, w, s))
        .OrderByDescending(r => r.c.M).ToList();   // the long five-objective runs first, so the tail is short
Parallel.ForEach(work, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (c, w, s) = run;
    double[][] final;
    double p = double.NaN;
    int cutBeyondFirst = 0;
    if (w == nsga3)
    {
        var sampler = new NSGAIIISampler(populationSize: c.Population, dividingParameter: c.Divisions,
            crossover: new SBXCrossover(eta: 30), crossoverProb: 1.0, mutation: new OptunaPM(eta: 20), seed: s);
        var study = Optuna.CreateStudy(directions: Enumerable.Repeat(StudyDirection.Minimize, c.M).ToArray(), sampler: sampler);
        int n = c.M + 9;
        study.Optimize(t =>
        {
            var x = new double[n];
            for (int i = 0; i < n; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
            return MaF.Evaluate(c.Problem, c.M, x);
        }, nTrials: c.Population * Generations);
        // the final population after the last elite selection
        final = sampler.GetParentPopulation(study, Generations).Select(t => t.Values!.ToArray()).ToArray();
    }
    else
    {
        // Table 1's operators: SBX always applied with ηc = 30, every individual mutated with probability 1/n per variable,
        // in pymoo's loop or in PlatEMO's with its own operator, for the same number of evaluations
        var outcome = w.PlatEmoOperators
            ? RunPlatEmo(MaF.Problem(c.Problem, c.M), c.Population, c.Population * Generations, s, w)
            : RunAgeMoea(MaF.Problem(c.Problem, c.M), c.Population, Generations, s, w,
                new SimulatedBinaryCrossover(prob: 1.0, eta: 30), new PymooPM(eta: 20, prob: 1.0));
        final = outcome.Final.F!;
        p = outcome.LastP;
        cutBeyondFirst = outcome.CutBeyondFirst;
    }
    var front = final.Where(a => !final.Any(b => Dominates(b, a))).ToArray();
    results[(c.Name, w.Name, s)] = new Result(Igd(targets[c.Name], front), p, cutBeyondFirst, final);
});

double[] Igds(Case c, Way w) => Enumerable.Range(0, Seeds).Select(s => results[(c.Name, w.Name, s)].Igd).ToArray();

Console.WriteLine($"**AGE-MOEA's IGD**, mean (standard deviation) of {Seeds} runs, {Generations} generations; lower is better.");
Console.WriteLine("↑ / ↓: better / worse than AGE-MOEA as shipped by the rank-sum test (α = 0.05), ≈: no significant difference");
Console.WriteLine();
Console.WriteLine("| Case | The paper | AGE-MOEA | As the paper | As the paper, PlatEMO's operator |");
Console.WriteLine("|---|---|---|---|---|");
foreach (var c in cases)
{
    double[] age = Igds(c, shipped);
    string Marked(Way w) => $"{MeanSd(Igds(c, w))} {Mark(Igds(c, w), age)}";
    Console.WriteLine($"| {Label(c.Name)} | {Short(c.PaperAge.Mean)} ({Short(c.PaperAge.Sd)}) | {MeanSd(age)} | {Marked(paperWay)} | " +
                      $"{Marked(platemo)} |");
}
Console.WriteLine();

Console.WriteLine("**NSGA-III's IGD**, mean (standard deviation), and how it compares with AGE-MOEA as shipped and as the paper");
Console.WriteLine("(both in pymoo's loop with a bounded SBX, as NSGAIIISampler's)");
Console.WriteLine();
Console.WriteLine("| Case | The paper | NSGA-III | Against AGE-MOEA | Against AGE-MOEA as the paper |");
Console.WriteLine("|---|---|---|---|---|");
foreach (var c in cases)
{
    double[] nsga = Igds(c, nsga3);
    Console.WriteLine($"| {Label(c.Name)} | {Short(c.PaperNsga3.Mean)} ({Short(c.PaperNsga3.Sd)}) | {MeanSd(nsga)} | " +
                      $"{Mark(nsga, Igds(c, shipped))} | {Mark(nsga, Igds(c, paperWay))} |");
}
Console.WriteLine();

Console.WriteLine("**Medians** of the survival's variants (pymoo's loop and operators), with AGE-MOEA's exponent p in its last");
Console.WriteLine($"generation (Eq. 8) and its generations, of {Generations}, whose survival cut a front after the first (medians too)");
Console.WriteLine();
Console.WriteLine("| Case | AGE-MOEA | Cut front scored | Own proximity | As the paper | p | Cut after the first front |");
Console.WriteLine("|---|---|---|---|---|---|---|");
foreach (var c in cases)
{
    var age = Enumerable.Range(0, Seeds).Select(s => results[(c.Name, shipped.Name, s)]).ToArray();
    string cells = string.Join(" | ", ways.Take(4).Select(w => Short(Quartiles(Igds(c, w))[1])));
    Console.WriteLine($"| {Label(c.Name)} | {cells} | {Short(Quartiles(age.Select(r => r.P))[1])} | " +
                      $"{Quartiles(age.Select(r => (double)r.CutBeyondFirst))[1]:0} |");
}
Console.WriteLine();

Console.WriteLine($"**MaF3: runs that reached the true front** (IGD below 1), of {Seeds}, and the median IGD of those runs: how");
Console.WriteLine("well a population that got there covers the front");
Console.WriteLine();
Console.WriteLine("| Case | AGE-MOEA | As the paper | As the paper, PlatEMO's operator | NSGA-III |");
Console.WriteLine("|---|---|---|---|---|");
foreach (var c in cases.Where(c => c.Problem == 3))
    Console.WriteLine($"| {Label(c.Name)} | " + string.Join(" | ", new[] { shipped, paperWay, platemo, nsga3 }.Select(w =>
    {
        double[] reached = Igds(c, w).Where(v => v < 1).ToArray();
        return reached.Length == 0 ? "0" : $"{reached.Length} ({Short(Quartiles(reached)[1])})";
    })) + " |");
Console.WriteLine();
if (fromCsv) return;   // the numbers came from this CSV; there is nothing new to write

using (var csv = new StreamWriter(csvPath))
{
    csv.WriteLine("case,way,seed,igd,p,cut_beyond_first");
    foreach (var ((name, way, seed), r) in results.OrderBy(kv => kv.Key))
        csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{name}\",\"{way}\",{seed},{r.Igd:R},{r.P:R},{r.CutBeyondFirst}"));
}
// the picture's populations: for each three-objective case and way, the median run (the lower of two middle ones) among
// the runs that reached the true front (IGD below 1), or among all runs if none did; MaF3's median run is often held on
// a local front far outside the picture, and the picture is about how a population spreads over the front
using (var csv = new StreamWriter(frontsPath))
{
    csv.WriteLine("case,way,seed,f1,f2,f3");
    foreach (var c in cases.Where(c => c.M == 3))
        foreach (var w in ways)
        {
            int[] reached = Enumerable.Range(0, Seeds).Where(s => results[(c.Name, w.Name, s)].Igd < 1).ToArray();
            int[] pool = reached.Length > 0 ? reached : Enumerable.Range(0, Seeds).ToArray();
            int seed = pool.OrderBy(s => results[(c.Name, w.Name, s)].Igd).ElementAt((pool.Length - 1) / 2);
            foreach (var f in results[(c.Name, w.Name, seed)].Final)
                csv.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\"{c.Name}\",\"{w.Name}\",{seed},{f[0]:R},{f[1]:R},{f[2]:R}"));
        }
}
Console.WriteLine($"runs: {csvPath}");
Console.WriteLine($"fronts: {frontsPath}");

// a case's name as the tables print it: no-break spaces, so the docs column does not split "MaF1, M = 3" over two lines
// (the CSV keeps the plain name)
static string Label(string name) => name.Replace(' ', (char)0xA0);

// pymoo's generational loop as AgeMoea2Optimizer.Run runs it (initial sampling, duplicate elimination, survival of the
// whole first population, then mating, evaluation and survival of parents + offspring), with the operators passed in
// and AGE-MOEA's survival from Select
static Outcome RunAgeMoea(AgeMoeaProblem problem, int popSize, int generations, int seed, Way way,
                          SimulatedBinaryCrossover crossover, PymooPM mutation)
{
    NumPyRandom rng = new LazyRandomState(seed).Rng;
    var survival = new AgeMoeaSurvival();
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

// PlatEMO's AGE-MOEA loop (AGEMOEA.m) with its GA operator (OperatorGA.m, GAreal), for the same number of evaluations:
// a random first population scored by the survival; then binary tournaments on (front, −score) drawn with replacement
// (TournamentSelection.m), floor(N/2) pairs crossed by the original SBX (β from the spread distribution, a random sign,
// half of the variables left as they were) with Table 1's ηc = 30 and probability 1, the children clipped to the box,
// each variable mutated with probability 1/n by polynomial mutation with ηm = 20, and the survival of parents and
// children; no duplicate removal. The uniform numbers come from numpy's MT19937 stream, as everywhere in OptunaSharp.
static Outcome RunPlatEmo(AgeMoeaProblem problem, int popSize, int budget, int seed, Way way)
{
    NumPyRandom rng = new LazyRandomState(seed).Rng;
    double[] buffer = Array.Empty<double>();
    int next = 0;
    double U()   // one uniform number in [0, 1), drawn from the stream in blocks
    {
        if (next == buffer.Length) { buffer = NpRandom.Random(rng, 4096); next = 0; }
        return buffer[next++];
    }

    var survival = new AgeMoeaSurvival();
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

// AGE-MOEA's environmental selection: a copy of AgeMoeaSurvival.SelectMask (pymoo's AGEMOEASurvival._do) with the
// cut-front switch. Off, it is the shipped code: fronts 1 .. maxFNo − 1 get 1 / proximity and the front being cut,
// maxFNo, keeps a score of 0 unless it is the first front, so the descending sort takes its members from the end of the
// population. On, it scores that front too, as Algorithm 2 (lines 19-21) and PlatEMO do. Also records the exponent p of
// Eq. 8 and whether the cut front was a front after the first.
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
    if (maxFNo > 0) outcome.CutBeyondFirst++;
    var selected = Enumerable.Range(0, nInd).Select(i => frontNo[i] < maxFNo).ToArray();
    var crowding = new double[nInd];

    // the first front: the greedy diversity / proximity score, which also estimates p and the normalization
    int[] first = Enumerable.Range(0, nInd).Where(i => frontNo[i] == 0).ToArray();
    double[][] front1 = first.Select(i => (double[])f[i].Clone()).ToArray();
    double[] ideal = Enumerable.Range(0, nObj).Select(j => front1.Min(row => row[j])).ToArray();
    var (scores, p, normalization) = Score(survival, front1, ideal, way.OwnProximity);
    outcome.LastP = p;
    for (int k = 0; k < first.Length; k++) crowding[first[k]] = scores[k];

    // the later fronts: 1 / the Minkowski-p distance of f / normalization to the ideal point, as pymoo and PlatEMO do
    for (int fi = 1; fi <= (way.ScoreCutFront ? maxFNo : maxFNo - 1); fi++)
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

// the first front's greedy score: a copy of AgeMoeaSurvival.SurvivalScore (pymoo's survival_score) with the
// proximity switch. Off, it is the shipped code: a candidate's distance to an already-scored member is divided by that
// member's norm (pymoo's meshgrid reads distances[selected, remaining], whose rows were divided by their own norms).
// On, it is divided by the candidate's own norm, its proximity (Eq. 9), as Algorithm 2 (lines 13-14) and PlatEMO's
// distances(remaining, selected) do. Returns the scores, the exponent p and the normalization the later fronts use.
static (double[] Scores, double P, double[] Normalization) Score(AgeMoeaSurvival survival, double[][] front,
                                                                 double[] ideal, bool ownProximity)
{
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
    double p = survival.ComputeGeometry(front, extreme, n);
    double[] norm = AgeMoeaSurvival.RowNorms(front, p);
    double[][] distance = survival.PairwiseDistances(front, p);   // symmetric, bit for bit

    var remaining = Enumerable.Range(0, m).Where(i => !selected[i]).ToList();
    // the scored set, grown as members join; the library rebuilds it in index order every iteration, but the sum of the
    // two smallest distances does not depend on the order, so the bits are the same and no array is allocated per step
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
                // the sum of the two smallest scaled distances from the candidate to the scored set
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

// IGD as PlatEMO computes it: the mean, over the reference front, of the distance to the nearest obtained point (plain
// loops: with 10,000 reference points per run, LINQ's enumerators kept the garbage collector busy)
static double Igd(double[][] reference, double[][] obtained)
{
    double total = 0;
    foreach (double[] z in reference)
    {
        double nearest = double.PositiveInfinity;
        foreach (double[] a in obtained)
        {
            double s = 0;
            for (int k = 0; k < z.Length; k++) s += (z[k] - a[k]) * (z[k] - a[k]);
            if (s < nearest) nearest = s;
        }
        total += Math.Sqrt(nearest);
    }
    return total / reference.Length;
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

static string MeanSd(double[] v)
{
    double mean = v.Average();
    double sd = Math.Sqrt(v.Sum(x => (x - mean) * (x - mean)) / (v.Length - 1));   // MATLAB's std, n − 1
    return $"{Short(mean)} ({Short(sd)})";
}

// the paper's marks against AGE-MOEA: the two-sided Wilcoxon rank-sum test at α = 0.05, as MATLAB's ranksum computes it
// for samples this size (PlatEMO, the paper's platform, runs in MATLAB): the normal approximation with the tie
// correction and the continuity correction
static string Mark(double[] other, double[] age)
{
    var all = other.Select(v => (v, g: 0)).Concat(age.Select(v => (v, g: 1))).OrderBy(t => t.v).ToArray();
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
    double n1 = other.Length, n2 = age.Length, n = n1 + n2;
    double w = Enumerable.Range(0, all.Length).Where(k => all[k].g == 0).Sum(k => ranks[k]);
    double mean = n1 * (n + 1) / 2;
    double sd = Math.Sqrt(n1 * n2 / 12 * ((n + 1) - tieSum / (n * (n - 1))));
    double z = (w - mean - 0.5 * Math.Sign(w - mean)) / sd;
    if (Math.Abs(z) < 1.959963984540054) return "≈";
    return z < 0 ? "↑" : "↓";   // a smaller rank sum means smaller IGD, better than AGE-MOEA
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

/// <summary>One way of running the comparison: AGE-MOEA's survival with or without each correction, or NSGA-III.</summary>
/// <param name="Name">The label in the tables and the CSV.</param>
/// <param name="ScoreCutFront">Whether the front being cut is scored when it is not the first (Algorithm 2, lines 19-21).</param>
/// <param name="OwnProximity">Whether the greedy score divides by the candidate's own proximity (lines 13-14).</param>
/// <param name="PlatEmoOperators">Whether the run uses PlatEMO's loop and operator (the original SBX, clipped) instead of pymoo's.</param>
record Way(string Name, bool ScoreCutFront, bool OwnProximity, bool PlatEmoOperators);

/// <summary>One of the paper's Table 3 cases, with its population and the paper's reported results.</summary>
/// <param name="Name">The case's label.</param>
/// <param name="Problem">1, 2 or 3: MaF1, MaF2 or MaF3.</param>
/// <param name="M">The number of objectives.</param>
/// <param name="Population">The population of Table 1 (91 for three objectives, 210 for five).</param>
/// <param name="Divisions">NSGA-III's reference-point divisions giving that many points (12 and 6).</param>
/// <param name="PaperAge">The paper's AGE-MOEA IGD, mean and standard deviation of 50 runs (Table 3).</param>
/// <param name="PaperNsga3">The paper's NSGA-III IGD, mean and standard deviation of 50 runs (Table 3).</param>
record Case(string Name, int Problem, int M, int Population, int Divisions,
            (double Mean, double Sd) PaperAge, (double Mean, double Sd) PaperNsga3);

/// <summary>One run's measurements.</summary>
/// <param name="Igd">The IGD of the final population's nondominated members.</param>
/// <param name="P">The exponent p the last generation estimated (NaN for NSGA-III).</param>
/// <param name="CutBeyondFirst">Generations whose survival cut a front after the first (0 for NSGA-III).</param>
/// <param name="Final">The final population's objective vectors.</param>
record Result(double Igd, double P, int CutBeyondFirst, double[][] Final);

/// <summary>What an AGE-MOEA run leaves behind, filled in as it goes.</summary>
sealed class Outcome
{
    /// <summary>The population after the last generation's survival.</summary>
    public Population Final = Population.Empty();

    /// <summary>The exponent p the last survival estimated (Eq. 8; 1 when the first front had fewer points than objectives).</summary>
    public double LastP = double.NaN;

    /// <summary>Generations whose survival cut a front after the first, where the shipped code leaves that front unscored.</summary>
    public int CutBeyondFirst;
}

/// <summary>MaF1, MaF2 and MaF3 as PlatEMO defines them (Cheng et al., the CEC 2017 many-objective suite), with D = M + 9.</summary>
static class MaF
{
    /// <summary>The problem as AGE-MOEA's loop evaluates it: the unit box, minimized, unconstrained.</summary>
    /// <param name="problem">1, 2 or 3.</param>
    /// <param name="m">The number of objectives.</param>
    /// <returns>The box problem with M + 9 variables.</returns>
    public static AgeMoeaProblem Problem(int problem, int m)
    {
        int d = m + 9;
        return new FunctionProblem(d, m, new double[d], Enumerable.Repeat(1.0, d).ToArray(), x => Evaluate(problem, m, x));
    }

    /// <summary>The objective vector of one solution (PlatEMO's CalObj for one row).</summary>
    /// <param name="problem">1, 2 or 3.</param>
    /// <param name="m">The number of objectives.</param>
    /// <param name="x">The decision vector, M + 9 values in [0, 1].</param>
    /// <returns>The M objective values.</returns>
    public static double[] Evaluate(int problem, int m, double[] x)
    {
        int d = x.Length;
        var f = new double[m];
        switch (problem)
        {
            case 1:
            {
                // f_k = (1 + g)(1 − y_k), y the DTLZ1 simplex coordinates of x_1 .. x_{M−1}: an inverted linear front
                double g = 0;
                for (int i = m - 1; i < d; i++) g += (x[i] - 0.5) * (x[i] - 0.5);
                for (int k = 0; k < m; k++)
                {
                    double y = 1;
                    for (int j = 0; j < m - 1 - k; j++) y *= x[j];
                    if (k > 0) y *= 1 - x[m - 1 - k];
                    f[k] = (1 + g) - (1 + g) * y;
                }
                return f;
            }
            case 2:
            {
                // DTLZ2 with angles (x / 2 + 1/4) π/2 and one g per objective over its own group of variables
                int group = (d - m + 1) / m;
                for (int k = 0; k < m; k++)
                {
                    int from = m - 1 + k * group, to = k < m - 1 ? from + group : d;
                    double g = 0;
                    for (int i = from; i < to; i++) g += (x[i] / 2 + 0.25 - 0.5) * (x[i] / 2 + 0.25 - 0.5);
                    double v = 1 + g;
                    for (int j = 0; j < m - 1 - k; j++) v *= Math.Cos((x[j] / 2 + 0.25) * Math.PI / 2);
                    if (k > 0) v *= Math.Sin((x[m - 1 - k] / 2 + 0.25) * Math.PI / 2);
                    f[k] = v;
                }
                return f;
            }
            default:
            {
                // DTLZ3 (Rastrigin-like g), then f_k^4 for k < M and f_M^2: a convex front
                double s = 0;
                for (int i = m - 1; i < d; i++) s += (x[i] - 0.5) * (x[i] - 0.5) - Math.Cos(20 * Math.PI * (x[i] - 0.5));
                double g = 100 * (d - m + 1 + s);
                for (int k = 0; k < m; k++)
                {
                    double v = 1 + g;
                    for (int j = 0; j < m - 1 - k; j++) v *= Math.Cos(x[j] * Math.PI / 2);
                    if (k > 0) v *= Math.Sin(x[m - 1 - k] * Math.PI / 2);
                    f[k] = k < m - 1 ? Math.Pow(v, 4) : v * v;
                }
                return f;
            }
        }
    }

    /// <summary>PlatEMO's GetOptimum(10000): the reference front the paper's IGD was measured against.</summary>
    /// <param name="problem">1, 2 or 3.</param>
    /// <param name="m">The number of objectives.</param>
    /// <returns>Points on the problem's Pareto front.</returns>
    public static double[][] Optimum(int problem, int m)
    {
        double[][] w = UniformPoint(10_000, m);
        switch (problem)
        {
            case 1:
                return w.Select(r => r.Select(v => 1 - v).ToArray()).ToArray();
            case 2:
            {
                // the unit sphere's points whose angles all lie in [π/8, 3π/8] (the band M ≤ 5 keeps)
                var points = new List<double[]>();
                foreach (var r in w)
                {
                    var c = new double[m - 1];
                    for (int j = 2; j <= m; j++)
                    {
                        double prod = 1;
                        for (int q = m - j + 2; q <= m - 1; q++) prod *= c[q - 1];
                        double temp = r[j - 1] / r[0] * prod;
                        c[m - j] = Math.Sqrt(1 / (1 + temp * temp));
                    }
                    if (c.Any(v => v < Math.Cos(3 * Math.PI / 8) || v > Math.Cos(Math.PI / 8))) continue;
                    var point = new double[m];
                    for (int k = 0; k < m; k++)
                    {
                        double v = 1;
                        for (int j = 0; j < m - 1 - k; j++) v *= c[j];
                        if (k > 0) v *= Math.Sqrt(1 - c[m - 1 - k] * c[m - 1 - k]);
                        point[k] = v;
                    }
                    points.Add(point);
                }
                return points.ToArray();
            }
            default:
            {
                // W², scaled onto Σ_{k<M} sqrt(f_k) + f_M = 1
                return w.Select(r =>
                {
                    double[] sq = r.Select(v => v * v).ToArray();
                    double temp = sq.Take(m - 1).Sum(Math.Sqrt) + sq[m - 1];
                    return sq.Select((v, k) => k < m - 1 ? v / (temp * temp) : v / temp).ToArray();
                }).ToArray();
            }
        }
    }

    /// <summary>
    ///     PlatEMO's UniformPoint(N, M) by Das and Dennis's method: every composition of H into M parts, divided by H,
    ///     for the largest H with at most N points, zeros raised to 1e-6.
    /// </summary>
    /// <param name="n">The most points wanted.</param>
    /// <param name="m">The number of objectives.</param>
    /// <returns>The points on the unit simplex.</returns>
    static double[][] UniformPoint(int n, int m)
    {
        int h = 1;
        while (Choose(h + m, m - 1) <= n) h++;
        var points = new List<double[]>();
        void Fill(int[] parts, int index, int left)
        {
            if (index == m - 1)
            {
                parts[index] = left;
                points.Add(parts.Select(k => Math.Max(k / (double)h, 1e-6)).ToArray());
                return;
            }
            for (int k = 0; k <= left; k++) { parts[index] = k; Fill(parts, index + 1, left - k); }
        }
        Fill(new int[m], 0, h);
        return points.ToArray();
    }

    /// <summary>The binomial coefficient C(n, k) in floating point, exact for the sizes UniformPoint asks about.</summary>
    /// <param name="n">The set size.</param>
    /// <param name="k">The subset size.</param>
    /// <returns>The number of k-subsets of an n-set.</returns>
    static double Choose(int n, int k)
    {
        double r = 1;
        for (int i = 1; i <= k; i++) r = r * (n - k + i) / i;
        return r;
    }
}
