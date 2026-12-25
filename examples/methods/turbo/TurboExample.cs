#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// TuRBO method page — the TuRBO-1 example the page shows, from the first `using` line on. The text block under the
// example on the page is what this file prints.
//
// source: https://arxiv.org/abs/1910.01739 (Eriksson et al., "Scalable Global Optimization via Local Bayesian
//         Optimization", NeurIPS 2019: §2 (TuRBO-1), Appendix A (the 10-D Ackley function on [−5, 10]^10 with 20
//         initial points), Appendix D (the settings, TurboSampler's defaults))
//         https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html (the page)
//
// TurboSampler with its defaults (one trust region) and the paper's 20 initial points minimizes the 10-D Ackley
// function, whose minimum is 0 at the origin, for 300 trials, and prints the best value found. The per-trial INFO
// lines are silenced; the seed makes the run repeat exactly.
//
//   Run:  dotnet run -c Release examples/methods/turbo/TurboExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(
    sampler: new TurboSampler(seed: 0, nInit: 20));
study.Optimize(t =>
{
    var x = new double[10];
    for (int i = 0; i < 10; i++) x[i] = t.SuggestFloat($"x{i}", -5, 10);
    double sq = x.Sum(v => v * v) / 10;
    double cos = x.Sum(v => Math.Cos(2 * Math.PI * v)) / 10;
    return -20 * Math.Exp(-0.2 * Math.Sqrt(sq)) - Math.Exp(cos) + 20 + Math.E;
}, nTrials: 300);
Console.WriteLine($"best value after 300 trials: {study.BestValue:F4}");
