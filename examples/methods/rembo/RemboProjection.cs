#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript
#:property ServerGarbageCollection=false

// REMBO method page — "What our runs show": the paper's Table 1 rerun on REMBO's own optimizer with and without
// Algorithm 2's box projection, to find why REMBO with d = 4 or 6 stalls in a study (RemboRuns.cs) where the paper's
// Table 1 does not.
//
// source: https://doi.org/10.1613/jair.4806 (Wang, Hutter, Zoghi, Matheson and de Freitas, "Bayesian Optimization in a
//         Billion Dimensions via Random Embeddings", JAIR 55 (2016) 361-387: Algorithm 2 (g(y) = f(p_X(A y)), p_X the
//         projection onto the box), §3.2 (the two kernels; with the low-dimensional one, far-apart y that project onto
//         nearby boundary points make it "waste time exploring"), §4.2 and Table 1 (Branin in D = 25, 500 evaluations
//         shared by k interleaved runs, mean ± standard deviation of the optimality gap over 50 runs))
//         https://github.com/ziyuw/rembo (demos/branin/testBranin.m and branin.m: the authors' Branin experiment
//         evaluates Branin at A y itself, rescaled from [−1, 1] to [−5, 10] × [0, 15], with no projection)
//         https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html (the page)
//
// Three objectives over the same embeddings, all Branin read at the run's two important coordinates of A y:
//   - "with the projection": Algorithm 2 as written, g(y) = f(p_X(A y)): A y is clipped into the box [−1, 1]^25 first.
//     A study's parameters have bounds, so this is what RandomEmbeddingSampler evaluates. Wherever a coordinate is
//     clipped the objective is flat along it, and most of Y is clipped once d exceeds 2;
//   - "without it": the authors' demo, Branin evaluated at the unclipped A y, rescaled and extrapolated beyond its box:
//     smooth over all of Y, and with more minimizers, since Branin's minimum 0.397887 recurs at x1 = −3π, 5π, ... out
//     there;
//   - "with a slope outside": the projected value plus 100 times the squared distance of the two coordinates outside
//     the box: the projected problem's minimizers, without its flat faces. It separates the two differences above.
// The runs drive the sampler's own optimizer (RemboGpProposer: the squared-exponential GP, expected improvement by
// DIRECT and CMA-ES, Algorithm 3) directly, trial after trial, as RandomEmbeddingSampler does in a sequential study: the
// sampler's base seed (its first randint from LazyRandomState(seed)), its round-robin embeddings, 10 uniform latent
// points per embedding first, and the same two important coordinates per seed as RemboRuns.cs. With the projection and
// the low-dimensional kernel each run is RemboRuns.cs's study run of the same seed, value for value: --check compares
// the two CSVs.
//
// Ways: the low-dimensional kernel (the default) on all three objectives for d in {2, 4, 6} and k in {10, 5, 4, 2, 1},
// 50 runs (the paper's count; seeds 0-49); the high-dimensional kernel (the GP over the 25 projected parameters, the
// paper's §3.2 remedy for the low-dimensional kernel's waste) with the projection for d in {2, 4, 6} and k in {1, 4},
// 10 runs. 500 evaluations each. The program prints Table 1 with the paper's numbers beside the three objectives (mean ±
// standard deviation after 500 evaluations, as the paper reports), how many runs end within 0.01 of the minimum, how many
// evaluations land outside the box in both of Branin's coordinates, then the two kernels with the projection (median and
// interquartile range, the rank-sum test between them). Each run's best-so-far gap every 10 evaluations is appended to
// the CSV as soon as the run ends, so a stopped run resumes where it stopped.
//
// Cost: 2,310 runs, about 2 h 30 min as 16 single-worker processes (--shard). OPENBLAS_NUM_THREADS=1 keeps them from
// oversubscribing the cores. Many workers in one process scale badly here: every run allocates a fresh array per
// Gaussian-process query, thousands per trial, and with 20 workers the server garbage collector let one process grow to
// 28 GB and page the machine to a halt, while the workstation collector kept 16 workers to under 3 busy cores. One run
// alone peaks near 400 MB. --from-csv reprints the tables from an earlier run's CSV without running.
//
//   Run:  OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- [out.csv] [parallel runs]
//         (or build it once and start 16 copies of the built program, each with: out.csv 1 --shard <i> 16)
//         dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- --from-csv rembo-projection.csv
//         dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- --check rembo-projection.csv rembo-runs.csv

using System.Collections.Concurrent;
using System.Globalization;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.RandomEmbedding;

const int Trials = 500, Every = 10, D = 25, LowSeeds = 50, HighSeeds = 10;
const double BraninMinimum = 0.397887357729738;
const string With = "with the projection", Without = "without it", Sloped = "with a slope outside";
const string Low = "low-dimensional", High = "high-dimensional";

if (args.Length == 3 && args[0] == "--check")
{
    Check(args[1], args[2]);
    return;
}

// --shard <i> <n> (last): run only every n-th missing run, starting at the i-th, and print no tables. n such processes,
// each with one worker, share the machine better than one process with n workers: every run allocates thousands of
// short-lived arrays per trial, and one process's garbage collector then either stops all its workers (workstation) or
// lets the heap grow by gigabytes (server). Start all n together (they split the same list of missing runs), then
// reprint the tables with --from-csv.
int shardIndex = 0, shardCount = 1;
if (args.Length >= 3 && args[^3] == "--shard")
{
    shardIndex = int.Parse(args[^2], CultureInfo.InvariantCulture);
    shardCount = int.Parse(args[^1], CultureInfo.InvariantCulture);
    args = args[..^3];
}

// --from-csv <runs.csv>: reprint the tables from an earlier run's numbers instead of running
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
string[] rest = fromCsv ? args[2..] : args;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv ? args[1] : rest.Length > 0 ? rest[0] : Path.Combine(Path.GetTempPath(), "rembo-projection.csv");
int parallel = !fromCsv && rest.Length > 1 ? int.Parse(rest[1], CultureInfo.InvariantCulture)
    : Math.Min(Environment.ProcessorCount, 16);

int[] ds = { 2, 4, 6 }, ks = { 10, 5, 4, 2, 1 }, highKs = { 1, 4 };
string[] objectives = { Without, Sloped, With };
// the paper's Table 1: mean and standard deviation of the optimality gap after 500 evaluations, by k and d
var paper = new Dictionary<(int K, int D), (double Mean, double Std)>
{
    [(10, 2)] = (0.0022, 0.0035), [(10, 4)] = (0.1553, 0.1601), [(10, 6)] = (0.4865, 0.4769),
    [(5, 2)] = (0.0004, 0.0011), [(5, 4)] = (0.0908, 0.1252), [(5, 6)] = (0.2586, 0.3702),
    [(4, 2)] = (0.0001, 0.0003), [(4, 4)] = (0.0654, 0.0877), [(4, 6)] = (0.3379, 0.3170),
    [(2, 2)] = (0.1514, 0.9154), [(2, 4)] = (0.0309, 0.0687), [(2, 6)] = (0.1643, 0.1877),
    [(1, 2)] = (0.7406, 1.8996), [(1, 4)] = (0.0143, 0.0406), [(1, 6)] = (0.1137, 0.1202),
};
var ways = new List<(string Objective, string Kernel, int D, int K, int Seeds)>();
foreach (int d in ds)
    foreach (int k in ks)
        foreach (string objective in objectives)
            ways.Add((objective, Low, d, k, LowSeeds));
foreach (int d in ds)
    foreach (int k in highKs)
        ways.Add((With, High, d, k, HighSeeds));

// per (objective, kernel, d, k, seed): the evaluations outside the box in both of Branin's coordinates, and the
// best-so-far gap every Every evaluations; read back from the CSV first, so a stopped run resumes and --from-csv reprints
var results = new ConcurrentDictionary<(string Objective, string Kernel, int D, int K, int Seed), (int Outside, double[] Curve)>();
if (File.Exists(csvPath))
{
    foreach (string line in File.ReadLines(csvPath).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["", objective, ",", kernel, ",d,k,seed,outside,g10,g20,..."]
        string[] fields = quoted[4].TrimStart(',').Split(',');
        int[] keys = fields.Take(4).Select(v => int.Parse(v, CultureInfo.InvariantCulture)).ToArray();
        results[(quoted[1], quoted[3], keys[0], keys[1], keys[2])] =
            (keys[3], fields.Skip(4).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray());
    }
}
else if (fromCsv)
{
    Console.WriteLine($"no such CSV: {csvPath}");
    return;
}
var work = fromCsv ? new List<(string Objective, string Kernel, int D, int K, int Seed)>()
    : (from w in ways from s in Enumerable.Range(0, w.Seeds)
       where !results.ContainsKey((w.Objective, w.Kernel, w.D, w.K, s))
       select (w.Objective, w.Kernel, w.D, w.K, Seed: s))
        // the slowest first: the high-dimensional kernel, then one embedding (a GP over all 500 evaluations)
        .OrderBy(r => r.Kernel == High ? 0 : 1).ThenBy(r => r.K).ThenByDescending(r => r.D)
        .Where((_, position) => position % shardCount == shardIndex).ToList();
var writeGate = new object();
if (!fromCsv && !File.Exists(csvPath))
    File.WriteAllText(csvPath, "objective,kernel,d,k,seed,outside," +
        string.Join(",", Enumerable.Range(1, Trials / Every).Select(n => $"gap@{n * Every}")) + Environment.NewLine);
// one run at a time to whichever worker is free, in the order above: a list handed to Parallel.ForEach as it is gets cut
// into one range per worker, so the slow runs at its head would all wait on the few workers whose ranges hold them
Parallel.ForEach(Partitioner.Create(work, EnumerablePartitionerOptions.NoBuffering),
    new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (objective, kernel, d, k, seed) = run;
    var (outside, curve) = Run(objective, kernel == High, d, k, seed);
    results[(objective, kernel, d, k, seed)] = (outside, curve);
    string line = string.Create(CultureInfo.InvariantCulture, $"\"{objective}\",\"{kernel}\",{d},{k},{seed},{outside},") +
                  string.Join(",", curve.Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
    lock (writeGate) AppendLine(csvPath, line);
});
if (shardCount > 1)
{
    // a shard holds only part of the runs: the tables come from --from-csv once every shard has finished
    Console.WriteLine($"shard {shardIndex} of {shardCount}: {work.Count} runs done");
    return;
}

double[] Gaps(string objective, string kernel, int d, int k, int evaluations) =>
    Enumerable.Range(0, kernel == High ? HighSeeds : LowSeeds)
        .Select(s => results[(objective, kernel, d, k, s)].Curve[evaluations / Every - 1]).ToArray();

Console.WriteLine($"**Table 1 on REMBO's own optimizer: the optimality gap after {Trials} evaluations**, mean ± standard");
Console.WriteLine($"deviation of {LowSeeds} runs (the paper's statistics), the low-dimensional kernel; the paper's numbers beside");
Console.WriteLine();
Console.WriteLine("| k | d | The paper | Without the projection | With a slope outside | With the projection (a study) |");
Console.WriteLine("|---|---|---|---|---|---|");
foreach (int d in ds)
    foreach (int k in ks)
    {
        var cells = objectives.Select(objective =>
        {
            double[] v = Gaps(objective, Low, d, k, Trials);
            double mean = v.Average(), std = Math.Sqrt(v.Sum(g => (g - mean) * (g - mean)) / (v.Length - 1));
            return PlusMinus(mean, std);
        });
        Console.WriteLine($"| {k} | {d} | {PlusMinus(paper[(k, d)].Mean, paper[(k, d)].Std)} | " +
                          string.Join(" | ", cells) + " |");
    }
Console.WriteLine();

Console.WriteLine($"**Runs within 0.01 of the minimum after {Trials} evaluations**, of {LowSeeds}, and the median number of the");
Console.WriteLine($"{Trials} evaluations that fall outside the box in both of Branin's coordinates");
Console.WriteLine();
Console.WriteLine("| k | d | Without the projection | With a slope outside | With the projection (a study) |");
Console.WriteLine("|---|---|---|---|---|");
foreach (int d in ds)
    foreach (int k in ks)
    {
        var cells = objectives.Select(objective =>
        {
            double[] v = Gaps(objective, Low, d, k, Trials);
            double outside = Quartiles(Enumerable.Range(0, LowSeeds)
                .Select(s => (double)results[(objective, Low, d, k, s)].Outside))[1];
            return $"{v.Count(g => g < 0.01)}; {outside.ToString("0.#", CultureInfo.InvariantCulture)} outside";
        });
        Console.WriteLine($"| {k} | {d} | " + string.Join(" | ", cells) + " |");
    }
Console.WriteLine();

Console.WriteLine($"**The two kernels with the projection**, the optimality gap after 100, 250 and {Trials} evaluations, median");
Console.WriteLine($"(interquartile range) of the first {HighSeeds} runs; ▲ / ▼: the high-dimensional kernel significantly better / worse than");
Console.WriteLine("the low-dimensional one on the same runs (two-sided rank-sum test, p < 0.05)");
Console.WriteLine();
Console.WriteLine("| d | k | Kernel | 100 evaluations | 250 evaluations | 500 evaluations | Within 0.01 |");
Console.WriteLine("|---|---|---|---|---|---|---|");
foreach (int d in ds)
    foreach (int k in highKs)
        foreach (string kernel in new[] { Low, High })
        {
            var cells = new[] { 100, 250, Trials }.Select(n =>
            {
                double[] mine = Gaps(With, kernel, d, k, n).Take(HighSeeds).ToArray();
                double[] q = Quartiles(mine);
                string mark = "";
                if (kernel == High)
                {
                    double[] low = Gaps(With, Low, d, k, n).Take(HighSeeds).ToArray();
                    if (RankSumP(mine, low) < 0.05) mark = Label(q[1] < Quartiles(low)[1] ? " ▲" : " ▼");
                }
                // a cell may break between the median and its range, never before a mark
                return $"{Short(q[1])} ({Short(q[2] - q[0])}){mark}";
            });
            int within = Gaps(With, kernel, d, k, Trials).Take(HighSeeds).Count(g => g < 0.01);
            Console.WriteLine($"| {d} | {k} | {Label(kernel)} | " + string.Join(" | ", cells) + $" | {within} of {HighSeeds} |");
        }
Console.WriteLine();

// §4.2: "in 13/50 REMBO runs, the global optimum was indeed not contained in the box Y REMBO searched with d = 2". With
// d = 2 the latent point that reaches a point of Branin's box is unique, y = A_ij⁻¹ x, so a single embedding's box
// either holds a preimage of one of Branin's three minimizers or none does; count how many of the 50 hold one, and
// how many of the runs with one embedding end within 0.01 in each group
int holds = 0, holdsWithin = 0, missesWithin = 0;
for (int seed = 0; seed < LowSeeds; seed++)
{
    bool inBox = BoxHoldsAMinimizer(seed);
    bool within = Gaps(With, Low, 2, 1, Trials)[seed] < 0.01;
    if (inBox) { holds++; if (within) holdsWithin++; }
    else if (within) missesWithin++;
}
Console.WriteLine($"**Box capture with d = 2 and one embedding:** {holds} of {LowSeeds} boxes Y hold a preimage of one of Branin's");
Console.WriteLine($"three minimizers (the paper: 37 of 50); with the projection, {holdsWithin} of those {holds} runs and {missesWithin} of the other");
Console.WriteLine($"{LowSeeds - holds} end within 0.01 of the minimum");
Console.WriteLine();
if (!fromCsv) Console.WriteLine($"runs: {csvPath}");

// Whether the d = 2 embedding of this seed (one embedding) reaches one of Branin's three minimizers from inside
// Y = [−√2, √2]²: the 2 × 2 block of A at the run's two important coordinates, inverted (Cramer's rule)
static bool BoxHoldsAMinimizer(int seed)
{
    uint baseSeed = (uint)new LazyRandomState(seed).Rng.randint(0, int.MaxValue);
    var embedding = new RandomEmbeddingProjection(baseSeed, 2, 1);
    double[] draws = new LazyRandomState(1_000_003 * seed + 17).Rng.uniform(0.0, 1.0, new Shape(D)).ToArray<double>();
    int[] order = Enumerable.Range(0, D).OrderBy(c => draws[c]).ToArray();
    double[] rowI = embedding.ProjectionRow(0, $"x{order[0]}"), rowJ = embedding.ProjectionRow(0, $"x{order[1]}");
    double det = rowI[0] * rowJ[1] - rowI[1] * rowJ[0];
    double half = Math.Sqrt(2);
    // Branin's three minimizers on [−5, 10] × [0, 15], in the [−1, 1] coordinates the objective reads
    foreach (var (x1, x2) in new[] { (-Math.PI, 12.275), (Math.PI, 2.275), (9.42478, 2.475) })
    {
        double a = (x1 + 5) / 15 * 2 - 1, b = x2 / 15 * 2 - 1;
        double y0 = (a * rowJ[1] - rowI[1] * b) / det, y1 = (rowI[0] * b - a * rowJ[0]) / det;
        if (Math.Abs(y0) <= half && Math.Abs(y1) <= half) return true;
    }
    return false;
}

// One REMBO run of Trials evaluations: the sampler's optimizer proposes each latent point from its embedding's history,
// the objective reads Branin at the run's two important coordinates; returns how many evaluations fell outside the box
// in both coordinates, and the best-so-far gap every Every evaluations.
static (int Outside, double[] Curve) Run(string objective, bool highDimensional, int d, int k, int seed)
{
    // RandomEmbeddingSampler's own base seed: its first randint from LazyRandomState(seed)
    uint baseSeed = (uint)new LazyRandomState(seed).Rng.randint(0, int.MaxValue);
    var embedding = new RandomEmbeddingProjection(baseSeed, d, k);
    var proposer = new RemboGpProposer(embedding, highDimensional, nStartupTrials: 10, baseSeed);
    // the run's two important coordinates, from the same per-seed stream as RemboRuns.cs
    double[] draws = new LazyRandomState(1_000_003 * seed + 17).Rng.uniform(0.0, 1.0, new Shape(D)).ToArray<double>();
    int[] order = Enumerable.Range(0, D).OrderBy(c => draws[c]).ToArray();
    string nameI = $"x{order[0]}", nameJ = $"x{order[1]}";
    var box = new FloatDistribution(-1, 1);
    // the embedded space the sampler hands the high-dimensional kernel: all 25 parameters, in name order (ordinal),
    // as Optuna's intersection search space lists them; the low-dimensional kernel ignores it
    var space = new OrderedDict<string, BaseDistribution>();
    if (highDimensional)
        foreach (string name in Enumerable.Range(0, D).Select(c => $"x{c}").Order(StringComparer.Ordinal))
            space[name] = box;
    var latents = Enumerable.Range(0, k).Select(_ => new List<double[]>()).ToArray();
    var values = Enumerable.Range(0, k).Select(_ => new List<double>()).ToArray();
    var noneRunning = new List<double[]>();
    var curve = new double[Trials / Every];
    double best = double.PositiveInfinity;
    int outside = 0;
    for (int t = 0; t < Trials; t++)
    {
        int r = embedding.RunForTrial(t);
        double[] y = proposer.Propose(r, latents[r], values[r], space, noneRunning);
        double rawI = Dot(embedding.ProjectionRow(r, nameI), y), rawJ = Dot(embedding.ProjectionRow(r, nameJ), y);
        if (Math.Abs(rawI) > 1 && Math.Abs(rawJ) > 1) outside++;
        double value;
        if (objective == Without)
            value = Branin(rawI, rawJ);
        else
        {
            // exactly the parameter values a study gets: p_X(A y), de-normalized onto [−1, 1]
            double a = (double)embedding.ToExternal(r, nameI, box, y)!, b = (double)embedding.ToExternal(r, nameJ, box, y)!;
            value = Branin(a, b);
            if (objective == Sloped)
            {
                double outI = rawI - Math.Clamp(rawI, -1, 1), outJ = rawJ - Math.Clamp(rawJ, -1, 1);
                value += 100 * (outI * outI + outJ * outJ);
            }
        }
        latents[r].Add(y);
        values[r].Add(-value);   // the optimizer maximizes; the sampler flips a minimizing study's values the same way
        best = Math.Min(best, value);
        if ((t + 1) % Every == 0) curve[(t + 1) / Every - 1] = best - BraninMinimum;
    }
    return (outside, curve);
}

// --check: the largest difference between this program's runs with the projection and the low-dimensional kernel and
// RemboRuns.cs's study runs of the same d, k and seed (D = 25, unrotated)
static void Check(string projectionCsv, string runsCsv)
{
    var study = new Dictionary<(int D, int K, int Seed), double[]>();
    foreach (string line in File.ReadLines(runsCsv).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["", problem, ",", way, ",seed,g10,..."]
        if (quoted[1] != "D = 25" || !quoted[3].StartsWith("REMBO", StringComparison.Ordinal)) continue;
        // "REMBO d = 2, k = 4"
        string[] parts = quoted[3].Split(new[] { ' ', ',', '=' }, StringSplitOptions.RemoveEmptyEntries);
        string[] numbers = quoted[4].TrimStart(',').Split(',');
        study[(int.Parse(parts[2], CultureInfo.InvariantCulture), int.Parse(parts[4], CultureInfo.InvariantCulture),
               int.Parse(numbers[0], CultureInfo.InvariantCulture))] =
            numbers.Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
    }
    int compared = 0, identical = 0;
    double worst = 0;
    foreach (string line in File.ReadLines(projectionCsv).Skip(1))
    {
        string[] quoted = line.Split('"');
        if (quoted[1] != With || quoted[3] != Low) continue;
        string[] fields = quoted[4].TrimStart(',').Split(',');
        var key = (int.Parse(fields[0], CultureInfo.InvariantCulture), int.Parse(fields[1], CultureInfo.InvariantCulture),
                   int.Parse(fields[2], CultureInfo.InvariantCulture));
        if (!study.TryGetValue(key, out double[]? other)) continue;
        double[] mine = fields.Skip(4).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
        double diff = mine.Zip(other, (x, y) => Math.Abs(x - y)).Max();
        compared++;
        if (diff == 0) identical++;
        worst = Math.Max(worst, diff);
    }
    Console.WriteLine($"compared {compared} runs: {identical} identical at every 10th evaluation, largest difference {worst:R}");
}

// Appends one line to the CSV that several shard processes share: the writer holds the file alone (others may only read
// it), so a process that finds it held waits a moment and tries again, and lines never interleave.
static void AppendLine(string path, string line)
{
    for (int attempt = 0; ; attempt++)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.Read);
            using var writer = new StreamWriter(stream);
            writer.Write(line + Environment.NewLine);
            return;
        }
        catch (IOException) when (attempt < 400)
        {
            // another shard is writing its line: a write takes well under a millisecond, so this ends quickly
            Thread.Sleep(25);
        }
    }
}

// Branin on its box [−5, 10] × [0, 15], reached from [−1, 1]² as the authors' demo (branin.m) rescales it, and
// extrapolated beyond it; its minimum 0.397887 sits at three points inside the box and recurs outside
static double Branin(double a, double b)
{
    double x1 = -5 + (a + 1) / 2 * 15, x2 = (b + 1) / 2 * 15;
    double t = x2 - 5.1 / (4 * Math.PI * Math.PI) * x1 * x1 + 5 / Math.PI * x1 - 6;
    return t * t + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(x1) + 10;
}

// one coordinate of A y: a projection row dotted with the latent point, in the order RandomEmbeddingProjection sums it
static double Dot(double[] row, double[] y)
{
    double s = 0.0;
    for (int j = 0; j < row.Length; j++) s += row[j] * y[j];
    return s;
}

// the two-sided p-value of the Wilcoxon rank-sum test (normal approximation with tie and continuity corrections)
static double RankSumP(double[] a, double[] b)
{
    var all = a.Select(v => (Value: v, Group: 0)).Concat(b.Select(v => (Value: v, Group: 1))).OrderBy(p => p.Value).ToArray();
    var ranks = new double[all.Length];
    double tieTerm = 0;
    for (int i = 0; i < all.Length;)
    {
        int j = i;
        while (j + 1 < all.Length && all[j + 1].Value == all[i].Value) j++;
        double rank = (i + j) / 2.0 + 1;
        for (int t = i; t <= j; t++) ranks[t] = rank;
        double size = j - i + 1;
        tieTerm += size * size * size - size;
        i = j + 1;
    }
    double w = 0;
    for (int i = 0; i < all.Length; i++) if (all[i].Group == 0) w += ranks[i];
    double n1 = a.Length, n2 = b.Length, n = n1 + n2;
    double mean = n1 * (n + 1) / 2;
    double variance = n1 * n2 / 12 * (n + 1 - tieTerm / (n * (n - 1)));
    if (variance <= 0) return 1;
    double z = (Math.Abs(w - mean) - 0.5) / Math.Sqrt(variance);
    return Math.Min(1, 2 * (1 - NormalCdf(Math.Max(z, 0))));
}

// the standard normal distribution function (Abramowitz and Stegun 7.1.26 for erf)
static double NormalCdf(double z)
{
    double x = z / Math.Sqrt(2), t = 1 / (1 + 0.3275911 * Math.Abs(x));
    double erf = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-x * x);
    return 0.5 * (1 + Math.Sign(x) * erf);
}

// a label or cell that never breaks over two lines in a narrow table column: no-break spaces and no-break hyphens
static string Label(string name) => name.Replace(' ', (char)0xA0).Replace('-', (char)0x2011);

// a mean and its standard deviation as one unbreakable cell, "0.0143 ± 0.0406"
static string PlusMinus(double mean, double std) => Label($"{Short(mean)} ± {Short(std)}");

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
