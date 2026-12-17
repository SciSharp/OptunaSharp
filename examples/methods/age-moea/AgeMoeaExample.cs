#:project ../../../src/OptunaSharp.Interop.Pymoo/OptunaSharp.Interop.Pymoo.csproj
#:property PublishAot=false

// AGE-MOEA method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://doi.org/10.1145/3321707.3321839 (Panichella, "An Adaptive Evolutionary Algorithm based on
//         Non-Euclidean Geometry for Many-objective Optimization", GECCO 2019: Algorithms 1-2, Table 1's population
//         for three objectives)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html (the page)
//
// OptunaSharp has no native AGE-MOEA sampler: the 2019 survival lives inside the library as the base of AGE-MOEA-2.
// A study reaches the 2019 algorithm itself through the pymoo bridge, PymooSampler(PymooAlgorithm.AgeMoea), which runs
// pymoo's AGEMOEA in-process, so this file needs a Python with `pip install pymoo` (pymoo's AGEMOEA also imports numba).
// It minimizes DTLZ2 with three objectives and 12 variables, 91 trials per generation (Table 1) for 10 generations:
// the bridge rebuilds pymoo and replays every finished generation on each trial, so its cost grows with the square of
// the generations (AgeMoeaBridgeCost.cs measures it) and a short run keeps the example under a minute. DTLZ2's Pareto
// front is the unit sphere's positive octant, so the file prints how many trials are Pareto-optimal and their mean
// distance from that sphere. The per-trial INFO lines are silenced; the seed makes the run repeat exactly.
//
//   Run:  dotnet run -c Release examples/methods/age-moea/AgeMoeaExample.cs

using OptunaSharp;
using OptunaSharp.Interop.Pymoo;
using OptunaSharp.Logging;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new PymooSampler(
    PymooAlgorithm.AgeMoea, populationSize: 91, seed: 0);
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
}, nTrials: 91 * 10);
var front = study.BestTrials;
double gap = front.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Pareto-optimal trials: {front.Count}");
Console.WriteLine($"mean distance from the unit sphere: {gap:F4}");
