#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// TuRBO method page — the TuRBO-m example the page shows, from the first `using` line on. The text block under the
// example on the page is what this file prints.
//
// source: https://arxiv.org/abs/1910.01739 (Eriksson et al., "Scalable Global Optimization via Local Bayesian
//         Optimization", NeurIPS 2019: §2 (m trust regions and the Thompson-sampling bandit across them), Appendix A
//         (the 10-D Rastrigin function on [−3, 4]^10; TuRBO-5 with 10 initial points per region), Appendix D)
//         https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html (the page)
//
// TurboSampler with five trust regions (TuRBO-5) and 10 initial points per region minimizes the 10-D Rastrigin
// function, whose minimum is 0 at the origin, for 300 trials. It prints the best value found and how many trials each
// region proposed: each trial records its region in the system attribute "turbo:tr", the one piece of state TuRBO-m
// keeps, so the counts show how the bandit spent the budget. The first trial has no region ("none"): until one trial
// has run, the study's search space is unknown, and Optuna hands that trial to the independent sampler. The per-trial
// INFO lines are silenced; the seed makes the run repeat exactly.
//
//   Run:  dotnet run -c Release examples/methods/turbo/TurboMExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new TurboSampler(
    seed: 0, nInit: 10, numTrustRegions: 5));
study.Optimize(t =>
{
    double s = 100;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -3, 4);
        s += x * x - 10 * Math.Cos(2 * Math.PI * x);
    }
    return s;
}, nTrials: 300);
var perRegion = study.Trials
    .GroupBy(t => t.SystemAttrs.TryGetValue("turbo:tr", out var r)
        ? $"{r}" : "none")
    .OrderBy(g => g.Key)
    .Select(g => $"{g.Key}: {g.Count()}");
Console.WriteLine($"best value after 300 trials: {study.BestValue:F4}");
Console.WriteLine($"trials per trust region: {string.Join(", ", perRegion)}");
