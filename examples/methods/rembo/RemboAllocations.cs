#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// REMBO method page — paper audit PA-62: what one REMBO study allocates and how often it collects garbage.
//
// source: https://doi.org/10.1613/jair.4806 (Wang, Hutter, Zoghi, Matheson and de Freitas, "Bayesian Optimization in a
//         Billion Dimensions via Random Embeddings", JAIR 55 (2016) 361-387: §4.2, Branin in D = 25)
//         https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html (the page)
//
// One study of 500 trials with RandomEmbeddingSampler(nEmbeddingDims: 4), one embedding, on Branin hidden at two of 25
// parameters (x3 and x17, as RemboExample.cs), one thread. It prints the managed memory the run allocated, the garbage
// collections of each generation, the process's peak working set and the time. REMBO's Gaussian process builds fresh
// n x n matrices on every fit and every one of the ~400 length-scale evaluations per refit, and from about a hundred
// trials they are large objects, collected only with a full (generation 2) collection.
//
//   Run:  OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboAllocations.cs

using System.Diagnostics;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
long allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
var clock = Stopwatch.StartNew();
var study = Optuna.CreateStudy(sampler: new RandomEmbeddingSampler(nEmbeddingDims: 4, seed: 1));
study.Optimize(t =>
{
    var x = new double[25];
    for (int i = 0; i < 25; i++) x[i] = t.SuggestFloat($"x{i}", -1, 1);
    // Branin at x3 and x17, rescaled to [-5, 10] x [0, 15]
    double a = -5 + (x[3] + 1) / 2 * 15, b = (x[17] + 1) / 2 * 15;
    double s = b - 5.1 / (4 * Math.PI * Math.PI) * a * a + 5 / Math.PI * a - 6;
    return s * s + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(a) + 10;
}, nTrials: 500);
clock.Stop();
double allocatedGb = (GC.GetTotalAllocatedBytes(precise: true) - allocatedBefore) / 1e9;
long peakMb = Process.GetCurrentProcess().PeakWorkingSet64 / 1_000_000;
Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
    $"500 trials, d = 4, one embedding: best value {study.BestValue:F4}, {clock.Elapsed.TotalSeconds:F0} s"));
Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
    $"allocated {allocatedGb:F1} GB; collections: generation 0 {GC.CollectionCount(0) - gen0}, generation 1 {GC.CollectionCount(1) - gen1}, generation 2 {GC.CollectionCount(2) - gen2}; peak working set {peakMb} MB"));
