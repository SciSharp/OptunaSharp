#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// AGE-MOEA-2 method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://doi.org/10.1145/3512290.3528732 (Panichella, "An Improved Pareto Front Modeling Algorithm for
//         Large-scale Many-Objective Optimization", GECCO 2022: Algorithm 2, Table 1's population for three objectives
//         and its operators: SBX always applied with ηc = 30, polynomial mutation with ηm = 20 and probability 1/n)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html (the page)
//
// AgeMoea2Sampler runs AGE-MOEA-2's survival natively inside Optuna's ask-and-tell loop. The example sets Table 1's
// population and operators (the sampler's defaults are pymoo's and Optuna's: population 50, ηc = 15, crossover
// probability 0.9) and minimizes DTLZ2 with three objectives and 12 variables for 50 generations. DTLZ2's Pareto front
// is the unit sphere's positive octant, so the file prints how many trials are Pareto-optimal and their mean distance
// from that sphere. The per-trial INFO lines are silenced; the seed makes the run repeat exactly.
//
//   Run:  dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Example.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new AgeMoea2Sampler(
    populationSize: 200, crossover: new SBXCrossover(eta: 30),
    crossoverProb: 1.0, mutation: new PolynomialMutation(eta: 20),
    seed: 0);
var study = Optuna.CreateStudy(
    directions: Enumerable.Repeat(StudyDirection.Minimize, 3).ToArray(),
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[12];
    for (int i = 0; i < 12; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = x.Skip(2).Sum(v => (v - 0.5) * (v - 0.5));
    double a = x[0] * Math.PI / 2, b = x[1] * Math.PI / 2;
    return new[] { (1 + g) * Math.Cos(a) * Math.Cos(b),
                   (1 + g) * Math.Cos(a) * Math.Sin(b),
                   (1 + g) * Math.Sin(a) };
}, nTrials: 200 * 50);
var front = study.BestTrials;
double gap = front.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Pareto-optimal trials: {front.Count}");
Console.WriteLine($"mean distance from the unit sphere: {gap:F4}");
