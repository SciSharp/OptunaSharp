#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// NSGA-II method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://doi.org/10.1109/4235.996017 (Deb et al., "A Fast and Elitist Multiobjective Genetic Algorithm:
//         NSGA-II", IEEE TEC 6(2), 2002: Table I's ZDT1 and the real-coded settings and budget of §IV-A)
//         https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html (the page)
//
// NSGAIISampler with the paper's real-coded settings (population 100, SBX with ηc = 20, polynomial mutation with
// ηm = 20) minimizes ZDT1, 30 variables, for the paper's 25,000 trials (250 generations). It prints how many trials are
// Pareto-optimal and the hypervolume they dominate up to the reference point (1, 1); the true front's hypervolume is
// 2/3. The per-trial INFO lines are silenced so the output is the result lines the page quotes; a seeded sequential
// study replays exactly. About ten seconds.
//
//   Run:  dotnet run -c Release examples/methods/nsga-ii/NsgaiiExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.Visualization;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new NSGAIISampler(
    populationSize: 100,
    crossover: new SBXCrossover(eta: 20),
    mutation: new PolynomialMutation(eta: 20),
    seed: 42);
var study = Optuna.CreateStudy(
    directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[30];
    for (int i = 0; i < 30; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = 1 + 9 * x.Skip(1).Sum() / 29;
    return new[] { x[0], g * (1 - Math.Sqrt(x[0] / g)) };
}, nTrials: 25000);
var history = HypervolumeHistory.GetInfo(study, new[] { 1.0, 1.0 });
Console.WriteLine($"Pareto-optimal trials: {study.BestTrials.Count}");
Console.WriteLine($"Hypervolume: {history.Values[^1]:F4} (the true front: 0.6667)");
