#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property ServerGarbageCollection=true

// REMBO method page — "What our runs show": the paper's §4.2 Branin experiments (Table 1 and Figure 4), rerun in a study.
//
// source: https://doi.org/10.1613/jair.4806 (Wang, Hutter, Zoghi, Matheson and de Freitas, "Bayesian Optimization in a
//         Billion Dimensions via Random Embeddings", JAIR 55 (2016) 361-387: §4.2 (the Branin function, d_e = 2,
//         embedded in D = 25 dimensions at two coordinates chosen by a random permutation; 500 evaluations shared by k
//         interleaved runs; Table 1: the optimality gap's mean and standard deviation over 50 runs for k in
//         {10, 5, 4, 2, 1} and d in {2, 4, 6}; Figure 4: REMBO against standard Bayesian optimization and random
//         search at D = 25, also with the objective rotated))
//         https://github.com/ziyuw/rembo (demos/branin: the Branin function on [−5, 10] × [0, 15], reached from
//         the rescaled box [−1, 1]^D)
//         https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html (the page)
//
// The study has D = 25 parameters x_0..x_24 in [−1, 1], the box the paper rescales every problem to; the objective is
// Branin at two of them, chosen per run by a random permutation and rescaled to Branin's box, and the other 23 do
// nothing. In the rotated problem the objective first rotates x by a random orthogonal 25 × 25 matrix (from the QR
// decomposition of a Gaussian one), so its two important directions are no longer coordinate axes; Branin is then read
// at the rotated vector's two chosen coordinates, unclipped (the authors' demo evaluates Branin unclipped too). The
// optimality gap is the best value found minus Branin's minimum, 0.397887357729738.
//
// Ways, 10 runs each (seeds 0-9; the paper ran 50; RemboProjection.cs reruns Table 1 with 50, value for value the same
// runs as here for the first 10 seeds), 500 trials each:
//   - Table 1: RandomEmbeddingSampler(nEmbeddingDims: d, nEmbeddings: k) for d in {2, 4, 6} and k in {1, 2, 4, 5, 10},
//     its defaults otherwise (the paper's method: a squared-exponential GP, expected improvement maximized by DIRECT and
//     CMA-ES, Algorithm 3's length-scale bounds; 10 uniform latent points per embedding first). The k embeddings take
//     the trials in turn, so each gets 500 / k, as the paper's interleaved runs;
//   - Figure 4: "GP-BO" (GPSampler, its defaults), "Random" (RandomSampler) and REMBO with d = 2, k = 4 (Table 1's
//     best) and with d = 4, k = 1 (the two REMBO lines of the paper's Figure 4), on the plain and the rotated problem.
// The program prints Table 1 as the paper reports it (mean ± standard deviation after 500 evaluations, the paper's
// numbers beside ours, from constants), then the Figure 4 comparison (median and interquartile range after 100, 250 and
// 500 trials, each way tested against REMBO with d = 2, k = 4). Each run's best-so-far gap every 10 trials is appended to
// the CSV as soon as the run ends, so a stopped run resumes where it stopped: started again with the same CSV, the
// program runs only the missing runs.
//
// Cost: 210 runs, about 2 h 30 min with 16 parallel runs, set by GP-BO's 20 runs (started first, they took one to two
// hours each). OPENBLAS_NUM_THREADS=1 keeps the parallel runs from oversubscribing the cores. --from-csv reprints the
// tables from an earlier run's CSV without running.
//
//   Run:  OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboRuns.cs -- [out.csv] [parallel runs]
//         dotnet run -c Release examples/methods/rembo/RemboRuns.cs -- --from-csv rembo-runs.csv

using System.Collections.Concurrent;
using System.Globalization;
using NumSharp;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // hundreds of thousands of INFO lines would drown the tables

const int Seeds = 10, Trials = 500, Every = 10, D = 25;
const double BraninMinimum = 0.397887357729738;

// --from-csv <runs.csv>: reprint the tables from an earlier run's numbers instead of running
bool fromCsv = args.Length > 1 && args[0] == "--from-csv";
string[] rest = fromCsv ? args[2..] : args;
// the temp folder by default, so a run from the repository root leaves no file in the working tree
string csvPath = fromCsv ? args[1] : rest.Length > 0 ? rest[0] : Path.Combine(Path.GetTempPath(), "rembo-runs.csv");
// at most 16 runs at once by default, as the other Methods runs (paper audit PA-9)
int parallel = !fromCsv && rest.Length > 1 ? int.Parse(rest[1], CultureInfo.InvariantCulture)
    : Math.Min(Environment.ProcessorCount, 16);

int[] ds = { 2, 4, 6 }, ks = { 10, 5, 4, 2, 1 };
// the paper's Table 1: mean and standard deviation of the optimality gap after 500 evaluations, by k (rows) and d
var paper = new Dictionary<(int K, int D), (double Mean, double Std)>
{
    [(10, 2)] = (0.0022, 0.0035), [(10, 4)] = (0.1553, 0.1601), [(10, 6)] = (0.4865, 0.4769),
    [(5, 2)] = (0.0004, 0.0011), [(5, 4)] = (0.0908, 0.1252), [(5, 6)] = (0.2586, 0.3702),
    [(4, 2)] = (0.0001, 0.0003), [(4, 4)] = (0.0654, 0.0877), [(4, 6)] = (0.3379, 0.3170),
    [(2, 2)] = (0.1514, 0.9154), [(2, 4)] = (0.0309, 0.0687), [(2, 6)] = (0.1643, 0.1877),
    [(1, 2)] = (0.7406, 1.8996), [(1, 4)] = (0.0143, 0.0406), [(1, 6)] = (0.1137, 0.1202),
};
string Rembo(int d, int k) => $"REMBO d = {d}, k = {k}";
const string Plain = "D = 25", Rotated = "D = 25, rotated";
var ways = new List<(string Problem, string Way, Func<int, BaseSampler> Make)>();
foreach (int d in ds)
    foreach (int k in ks)
    {
        int dd = d, kk = k;
        ways.Add((Plain, Rembo(d, k), s => new RandomEmbeddingSampler(nEmbeddingDims: dd, nEmbeddings: kk, seed: s)));
    }
// Figure 4 draws REMBO with d = 4 and one embedding too, on both problems
ways.Add((Rotated, Rembo(2, 4), s => new RandomEmbeddingSampler(nEmbeddingDims: 2, nEmbeddings: 4, seed: s)));
ways.Add((Rotated, Rembo(4, 1), s => new RandomEmbeddingSampler(nEmbeddingDims: 4, nEmbeddings: 1, seed: s)));
foreach (string problem in new[] { Plain, Rotated })
{
    ways.Add((problem, "GP-BO", s => new GPSampler(seed: s)));
    ways.Add((problem, "Random", s => new RandomSampler(seed: s)));
}

// the best-so-far gap every Every trials, per (problem, way, seed); read back from the CSV first, so a stopped run
// resumes and --from-csv reprints
var curves = new ConcurrentDictionary<(string Problem, string Way, int Seed), double[]>();
if (File.Exists(csvPath))
{
    foreach (string line in File.ReadLines(csvPath).Skip(1))
    {
        string[] quoted = line.Split('"');   // ["", problem, ",", way, ",seed,g10,g20,..."]
        string[] numbers = quoted[4].TrimStart(',').Split(',');
        curves[(quoted[1], quoted[3], int.Parse(numbers[0], CultureInfo.InvariantCulture))] =
            numbers.Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
    }
}
else if (fromCsv)
{
    Console.WriteLine($"no such CSV: {csvPath}");
    return;
}
var work = fromCsv ? new List<(string Problem, string Way, Func<int, BaseSampler> Make, int Seed)>()
    : (from w in ways from s in Enumerable.Range(0, Seeds) where !curves.ContainsKey((w.Problem, w.Way, s))
       select (w.Problem, w.Way, w.Make, Seed: s))
        .OrderBy(r => r.Way == "GP-BO" ? 0 : 1).ToList();   // the slowest way first
var writeGate = new object();
if (!fromCsv && !File.Exists(csvPath))
    File.WriteAllText(csvPath, "problem,way,seed," +
        string.Join(",", Enumerable.Range(1, Trials / Every).Select(n => $"gap@{n * Every}")) + Environment.NewLine);
Parallel.ForEach(work, new ParallelOptions { MaxDegreeOfParallelism = parallel }, run =>
{
    var (problem, way, make, seed) = run;
    // the run's two important coordinates (a random permutation, as §4.2) and, rotated, its orthogonal matrix, from
    // the test problem's own MT19937 stream (the house rule: never System.Random); no sampler reads this stream
    double[] draws = new LazyRandomState(1_000_003 * seed + 17).Rng
        .uniform(0.0, 1.0, new Shape(D + 2 * D * D)).ToArray<double>();
    int[] order = Enumerable.Range(0, D).OrderBy(c => draws[c]).ToArray();
    int i = order[0], j = order[1];
    double[,]? rotation = problem == Rotated ? RandomRotation(D, draws.AsSpan(D).ToArray()) : null;
    var study = Optuna.CreateStudy(sampler: make(seed));
    var curve = new double[Trials / Every];
    double best = double.PositiveInfinity;
    int done = 0;
    study.Optimize(t =>
    {
        var x = new double[D];
        for (int c = 0; c < D; c++) x[c] = t.SuggestFloat($"x{c}", -1, 1);
        double value = Branin(rotation is null ? x[i] : Dot(rotation, x, i), rotation is null ? x[j] : Dot(rotation, x, j));
        // one worker per study, so the objective runs once per trial, in order: the running best is this run's curve
        best = Math.Min(best, value);
        if (++done % Every == 0) curve[done / Every - 1] = best - BraninMinimum;
        return value;
    }, nTrials: Trials);
    curves[(problem, way, seed)] = curve;
    string line = string.Create(CultureInfo.InvariantCulture, $"\"{problem}\",\"{way}\",{seed},") +
                  string.Join(",", curve.Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
    lock (writeGate) File.AppendAllText(csvPath, line + Environment.NewLine);
});

double[] Gaps(string problem, string way, int trials) =>
    Enumerable.Range(0, Seeds).Select(s => curves[(problem, way, s)][trials / Every - 1]).ToArray();

Console.WriteLine($"**Table 1: the optimality gap after {Trials} evaluations**, mean ± standard deviation of {Seeds} runs, Branin in");
Console.WriteLine("D = 25 dimensions; the paper's beside ours");
Console.WriteLine();
Console.WriteLine("| k | " + string.Join(" | ", ds.Select(d => $"d = {d}, the paper | d = {d}, ours")) + " |");
Console.WriteLine("|---|" + string.Concat(Enumerable.Repeat("---|---|", ds.Length)));
foreach (int k in ks)
{
    var cells = ds.SelectMany(d =>
    {
        double[] v = Gaps(Plain, Rembo(d, k), Trials);
        double mean = v.Average(), std = Math.Sqrt(v.Sum(g => (g - mean) * (g - mean)) / (v.Length - 1));
        return new[] { $"{Short(paper[(k, d)].Mean)} ± {Short(paper[(k, d)].Std)}", $"{Short(mean)} ± {Short(std)}" };
    });
    Console.WriteLine($"| {k} | " + string.Join(" | ", cells) + " |");
}
Console.WriteLine();

Console.WriteLine("**Figure 4: the optimality gap**, median (interquartile range) of the runs after 100, 250 and 500 trials,");
Console.WriteLine($"and how many of the runs end within 0.01 of the minimum. ↑ / ↓: a lower / higher gap than {Rembo(2, 4)}");
Console.WriteLine("by the two-sided rank-sum test (α = 0.05), ≈: no significant difference");
Console.WriteLine();
Console.WriteLine("| Problem | Way | 100 trials | 250 trials | 500 trials | Within 0.01 |");
Console.WriteLine("|---|---|---|---|---|---|");
foreach (string problem in new[] { Plain, Rotated })
    foreach (string way in new[] { Rembo(2, 4), Rembo(4, 1), "GP-BO", "Random" })
    {
        var cells = new[] { 100, 250, 500 }.Select(n =>
        {
            double[] mine = Gaps(problem, way, n);
            double[] q = Quartiles(mine);
            string mark = "";
            if (way != Rembo(2, 4))
            {
                // the paper's REMBO (Table 1's best) is the reference every other way is tested against
                double[] reference = Gaps(problem, Rembo(2, 4), n);
                mark = Label(RankSumP(mine, reference) >= 0.05 ? " ≈" : q[1] < Quartiles(reference)[1] ? " ↑" : " ↓");
            }
            // a cell may break between the median and its range, never before a mark
            return $"{Short(q[1])} ({Short(q[2] - q[0])}){mark}";
        });
        int within = Gaps(problem, way, Trials).Count(g => g < 0.01);
        Console.WriteLine($"| {Label(problem)} | {Label(way)} | " + string.Join(" | ", cells) + $" | {within} of {Seeds} |");
    }
Console.WriteLine();
if (!fromCsv) Console.WriteLine($"runs: {csvPath}");

// Branin on its box [−5, 10] × [0, 15], reached from [−1, 1]² as the authors' demo (branin.m) rescales it; its
// minimum 0.397887 sits at three points
static double Branin(double a, double b)
{
    double x1 = -5 + (a + 1) / 2 * 15, x2 = (b + 1) / 2 * 15;
    double t = x2 - 5.1 / (4 * Math.PI * Math.PI) * x1 * x1 + 5 / Math.PI * x1 - 6;
    return t * t + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(x1) + 10;
}

// row r of the rotation applied to x
static double Dot(double[,] rotation, double[] x, int r)
{
    double s = 0;
    for (int c = 0; c < x.Length; c++) s += rotation[r, c] * x[c];
    return s;
}

// a random orthogonal n × n matrix: the Q of a Gaussian matrix's QR decomposition (modified Gram-Schmidt), the
// authors' qr(randn(D, D)); the Gaussian entries come from pairs of the uniforms given (Box-Muller), 2n² of them
static double[,] RandomRotation(int n, double[] uniforms)
{
    int next = 0;
    double Gauss()
    {
        double u = uniforms[next++], v = uniforms[next++];
        return Math.Sqrt(-2 * Math.Log(1 - u)) * Math.Cos(2 * Math.PI * v);
    }
    var q = new double[n, n];
    for (int c = 0; c < n; c++)
        for (int r = 0; r < n; r++) q[r, c] = Gauss();
    for (int c = 0; c < n; c++)
    {
        for (int p = 0; p < c; p++)
        {
            double dot = 0;
            for (int r = 0; r < n; r++) dot += q[r, p] * q[r, c];
            for (int r = 0; r < n; r++) q[r, c] -= dot * q[r, p];
        }
        double norm = 0;
        for (int r = 0; r < n; r++) norm += q[r, c] * q[r, c];
        norm = Math.Sqrt(norm);
        for (int r = 0; r < n; r++) q[r, c] /= norm;
    }
    return q;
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
