#:project ../../../src/OptunaSharp.Interop.Pymoo/OptunaSharp.Interop.Pymoo.csproj
#:property PublishAot=false

// AGE-MOEA method page — what a study pays for running AGE-MOEA through the pymoo bridge (paper audit PA-36).
//
// source: https://doi.org/10.1145/3321707.3321839 (Panichella, GECCO 2019: Table 1's population for three objectives)
//         src/OptunaSharp.Interop.Pymoo/PymooSampler.cs (SampleRelative: pymoo is rebuilt and every finished
//         generation replayed on each trial)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html (the page)
//
// PymooSampler keeps nothing between trials: on every trial it builds pymoo's AGEMOEA afresh, tells it every finished
// generation again (each tell runs AGE-MOEA's survival) and asks once more. So a generation's trials each replay all
// the generations before it, and the time a generation takes grows with its number. This file runs the page's example
// study (DTLZ2, three objectives, 12 variables, 91 trials per generation) for 20 generations and prints the seconds each
// generation took and the total. A short study runs first, so Python's start and numba's compilation of pymoo's
// survival kernels are not counted. Wall-clock numbers depend on the machine; the growth does not.
//
//   Run:  dotnet run -c Release examples/methods/age-moea/AgeMoeaBridgeCost.cs

using System.Diagnostics;
using System.Globalization;
using OptunaSharp;
using OptunaSharp.Interop.Pymoo;
using OptunaSharp.Logging;

OptunaLogging.SetVerbosity(LogLevel.Warning);
const int Population = 91, Generations = 20;
Run(10, 3, new List<double>());   // the warm-up: starts Python, imports pymoo, compiles the survival kernels
var seconds = new List<double>();
var total = Stopwatch.StartNew();
Run(Population, Generations, seconds);
Console.WriteLine("seconds per generation of 91 trials:");
for (int i = 0; i < seconds.Count; i += 5)
    Console.WriteLine(string.Join("  ", seconds.Skip(i).Take(5).Select((s, k) =>
        string.Create(CultureInfo.InvariantCulture, $"{i + k + 1,2}: {s,5:F1}"))));
Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{Generations} generations: {total.Elapsed.TotalSeconds:F0} s"));

// one seeded study of the example's problem; records the seconds each generation took, a generation ending with its
// last trial (the first generation is sampled at random, so it costs almost nothing)
static void Run(int population, int generations, List<double> seconds)
{
    var sampler = new PymooSampler(PymooAlgorithm.AgeMoea, populationSize: population, seed: 0);
    var study = Optuna.CreateStudy(directions: Enumerable.Repeat(StudyDirection.Minimize, 3).ToArray(), sampler: sampler);
    var lap = Stopwatch.StartNew();
    int finished = 0;
    study.Optimize(t =>
    {
        var x = new double[12];
        for (int i = 0; i < 12; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
        double g = x.Skip(2).Sum(v => (v - 0.5) * (v - 0.5));
        double a = x[0] * Math.PI / 2, b = x[1] * Math.PI / 2;
        if (++finished % population == 0) { seconds.Add(lap.Elapsed.TotalSeconds); lap.Restart(); }
        return new[] { (1 + g) * Math.Cos(a) * Math.Cos(b), (1 + g) * Math.Cos(a) * Math.Sin(b), (1 + g) * Math.Sin(a) };
    }, nTrials: population * generations);
}
