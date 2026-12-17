#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// REMBO method page — the example the page shows, from the first `using` line on. The text block under the example on
// the page is what this file prints.
//
// source: https://doi.org/10.1613/jair.4806 (Wang et al., "Bayesian Optimization in a Billion Dimensions via Random
//         Embeddings", JAIR 55 (2016) 361-387: Algorithm 2, §3.1 (interleaved embeddings), §4.2 (the Branin
//         function hidden in D = 25 dimensions, d = 2, k = 4))
//         https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html (the page)
//
// RandomEmbeddingSampler with a 2-D embedding and four interleaved embeddings (Table 1's best setting) minimizes the
// Branin function hidden at two of 25 parameters (x3 and x17; the other 23 do nothing), each in [−1, 1] and rescaled
// to Branin's box as the paper's demo does, for 200 trials, and prints the best value found beside Branin's minimum.
// The per-trial INFO lines are silenced; the seed makes the run repeat exactly.
//
//   Run:  dotnet run -c Release examples/methods/rembo/RemboExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new RandomEmbeddingSampler(
    nEmbeddingDims: 2, nEmbeddings: 4, seed: 0);
var study = Optuna.CreateStudy(sampler: sampler);
study.Optimize(t =>
{
    var x = new double[25];
    for (int i = 0; i < 25; i++) x[i] = t.SuggestFloat($"x{i}", -1, 1);
    // Branin at x3 and x17, rescaled to [-5, 10] x [0, 15]
    double a = -5 + (x[3] + 1) / 2 * 15, b = (x[17] + 1) / 2 * 15;
    double s = b - 5.1 / (4 * Math.PI * Math.PI) * a * a + 5 / Math.PI * a - 6;
    return s * s + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(a) + 10;
}, nTrials: 200);
Console.WriteLine($"best value after 200 trials: {study.BestValue:F4}");
Console.WriteLine("Branin's minimum: 0.3979");
