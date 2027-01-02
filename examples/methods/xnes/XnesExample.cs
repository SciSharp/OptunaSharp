#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// xNES method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: exponential NES, §3.4, Algorithm 5)
//         https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html (the page)
//
// XnesSampler minimizes the two-dimensional Rosenbrock function, whose curved valley couples x and y, for 1,000 trials
// with seed 1. Seed 42, the seed of the other examples, is one of the 18 seeds in 100 that stall on this problem
// (XnesStallRate.cs); the page says so next to the output. 1,000 trials ends before the run's σ falls below the
// resolution of its mean, after which every generation logs a dropped update (paper audit PA-7). The per-trial
// INFO lines are silenced so the output is the result lines the page quotes; a seeded sequential study replays
// exactly.
//
//   Run:  dotnet run -c Release examples/methods/xnes/XnesExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new XnesSampler(seed: 1));
study.Optimize(t =>
{
    double x = t.SuggestFloat("x", -5, 5);
    double y = t.SuggestFloat("y", -5, 5);
    return Math.Pow(1 - x, 2) + 100 * Math.Pow(y - x * x, 2);
}, nTrials: 1000);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best x, y:  {study.BestParams["x"]:G6}, {study.BestParams["y"]:G6}");
