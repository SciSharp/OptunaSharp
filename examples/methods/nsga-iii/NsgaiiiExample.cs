#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// NSGA-III method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://doi.org/10.1109/TEVC.2013.2281535 (Deb and Jain, "An Evolutionary Many-Objective Optimization
//         Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I", IEEE TEC 18(4), 2014: DTLZ2
//         with three objectives, Table I's population and reference points, Table II's operators, Table III's budget)
//         https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html (the page)
//
// NSGAIIISampler with the paper's settings (population 92, 91 reference points from 12 divisions, SBX with ηc = 30
// always applied, polynomial mutation with ηm = 20) minimizes DTLZ2 with three objectives and 12 variables for 250
// generations, 23,000 trials. DTLZ2's Pareto front is the unit sphere's positive octant, so the file prints the size
// of the final population (the elite set the next generation would breed from) and its members' mean distance from
// that sphere. The per-trial INFO lines are silenced; a seeded sequential study replays exactly.
//
//   Run:  dotnet run -c Release examples/methods/nsga-iii/NsgaiiiExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new NSGAIIISampler(
    populationSize: 92,
    dividingParameter: 12,
    crossover: new SBXCrossover(eta: 30),
    crossoverProb: 1.0,
    mutation: new PolynomialMutation(eta: 20),
    seed: 42);
var study = Optuna.CreateStudy(
    directions: Enumerable.Repeat(StudyDirection.Minimize, 3).ToArray(),
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[12];
    for (int i = 0; i < 12; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = x.Skip(2).Sum(v => (v - 0.5) * (v - 0.5));
    double a = x[0] * Math.PI / 2, b = x[1] * Math.PI / 2;
    return new[]
    {
        (1 + g) * Math.Cos(a) * Math.Cos(b),
        (1 + g) * Math.Cos(a) * Math.Sin(b),
        (1 + g) * Math.Sin(a),
    };
}, nTrials: 92 * 250);
var final = sampler.GetParentPopulation(study, 250);
double gap = final.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Final population: {final.Count} trials");
Console.WriteLine($"Mean distance from the unit sphere: {gap:G3}");
