#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript

// xNES method page — how often a run stalls without restarts (paper audit PA-4, docs/qa/PAPER_AUDIT.md).
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: xNES, §3.4, Algorithm 5; the experiments of §5.2 restart a run whose distribution has collapsed)
//         https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html (the page)
//
// The two-dimensional Rosenbrock function on the box [-5, 5]^2, 2,000 evaluations, seeds 0-99, three ways:
// XnesSampler; the internal XnesOptimizer with the sampler's start but no box (the paper's algorithm with Table 1's
// defaults: λ = 6 and η_σ = η_B = 0.783 at d = 2); and CmaEsSampler as the reference. A run "stalls" when its best
// value after 2,000 evaluations is above 1e-6. The file prints a Markdown table: the stalled runs of 100, the median
// best value, and the worst; then, per way, the seeds that stalled. The optimizer is internal, so the file builds as OptunaSharp's declared friend assembly
// (OptunaSharp.DotNetRunScript). About 20 seconds, the build included.
//
//   Run:  dotnet run -c Release examples/methods/xnes/XnesStallRate.cs

using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.EvolutionStrategy;

OptunaLogging.SetVerbosity(LogLevel.Error);   // xNES may warn about dropped steps; the table is the point
const int Seeds = 100, Evaluations = 2_000;
const double Stalled = 1e-6;

// At most 16 runs at once. Every run calls OpenBLAS (xNES's eigh and solve, CMA-ES's eigendecomposition); with one
// run per hardware thread (32 on the machine that measured the page) the bundled OpenBLAS runs out of the per-thread
// slots it was built with and prints "precompiled NUM_THREADS exceeded ... your application may still crash" on
// stderr (paper audit PA-9). 16 at a time stays clear. The runs are independent and each is sequential, so the cap
// changes the time, never a number.
var parallel = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(Environment.ProcessorCount, 16) };

var ways = new (string Name, Func<int, double> BestOf)[]
{
    ("XnesSampler", seed => SamplerBest(new XnesSampler(seed: seed))),
    ("XnesOptimizer, no box", seed => OptimizerBest((uint)seed)),
    ("CmaEsSampler", seed => SamplerBest(new CmaEsSampler(seed: seed))),
};
Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
    $"**Rosenbrock**, d = 2, {Seeds} seeds, {Evaluations:N0} evaluations: runs that stall above 1e−6"));
Console.WriteLine();
Console.WriteLine("| Run | Stalled | Median best | Worst best |");
Console.WriteLine("|---|---|---|---|");
// which seeds stalled, per way, printed under the table: the page names seed 42 as one of XnesSampler's
var stalledSeeds = new List<(string Name, int[] Seeds)>();
foreach (var (name, bestOf) in ways)
{
    var best = new double[Seeds];
    Parallel.For(0, Seeds, parallel, seed => best[seed] = bestOf(seed));   // independent runs; each one sequential
    double[] sorted = best.Order().ToArray();
    int[] stalled = Enumerable.Range(0, Seeds).Where(seed => best[seed] > Stalled).ToArray();
    stalledSeeds.Add((name, stalled));
    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
        $"| {name} | {stalled.Length} of {Seeds} | {Short((sorted[49] + sorted[50]) / 2)} | {Short(sorted[^1])} |"));
}
Console.WriteLine();
foreach (var (name, seeds) in stalledSeeds)
    Console.WriteLine($"Stalled seeds, {name}: " + (seeds.Length == 0 ? "none" : string.Join(", ", seeds)));

// one seeded study through a public sampler: its best value after the budget
static double SamplerBest(BaseSampler sampler)
{
    var study = Optuna.CreateStudy(sampler: sampler);
    study.Optimize(t => Rosenbrock(t.SuggestFloat("x", -5, 5), t.SuggestFloat("y", -5, 5)), nTrials: Evaluations);
    return study.BestValue;
}

// the internal optimizer with XnesSampler's start (the box centre, σ = 0.3, B = I, Table 1), evaluated where it
// samples: the unit-box coordinates u map to x = 10u - 5, but nothing is clamped
static double OptimizerBest(uint seed)
{
    int lambda = XnesOptimizer.DefaultPopulationSize(2);
    double eta = XnesOptimizer.DefaultEtaSigma(2);
    var opt = new XnesOptimizer(new[] { 0.5, 0.5 }, 0.3, XnesOptimizer.Identity(2), 1.0, eta, eta, lambda, seed);
    double best = double.PositiveInfinity;
    for (int done = 0; done < Evaluations;)
    {
        var told = new List<(double[] X, double Value)>(lambda);
        for (int i = 0; i < lambda; i++)
        {
            double[] u = opt.Ask(i);
            double value = Rosenbrock(10 * u[0] - 5, 10 * u[1] - 5);
            if (done++ < Evaluations) best = Math.Min(best, value);
            told.Add((u, value));
        }
        opt.Tell(told);
    }
    return best;
}

static double Rosenbrock(double x, double y) => Math.Pow(1 - x, 2) + 100 * Math.Pow(y - x * x, 2);

// SnesRuns.cs's number format: three significant digits, powers of ten as e with the U+2212 minus
static string Short(double v)
{
    if (v == 0) return "0";
    double a = Math.Abs(v);
    if (a >= 0.01 && a < 1_000) return v.ToString("G3", CultureInfo.InvariantCulture);
    int exp = (int)Math.Floor(Math.Log10(a));
    double mantissa = v / Math.Pow(10, exp);
    if (Math.Abs(Math.Round(mantissa, 2)) >= 10) { mantissa /= 10; exp++; }
    string power = exp < 0 ? "−" + (-exp).ToString(CultureInfo.InvariantCulture)
                           : exp.ToString(CultureInfo.InvariantCulture);
    return mantissa.ToString("0.##", CultureInfo.InvariantCulture) + "e" + power;
}
