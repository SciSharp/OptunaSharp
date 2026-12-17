#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// SMS-EMOA method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://doi.org/10.1016/j.ejor.2006.08.008 (Beume, Naujoks and Emmerich, "SMS-EMOA: Multiobjective
//         selection based on dominated hypervolume", EJOR 181(3), 2007: ZDT1, the population and the budget of §3.2)
//         https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html (the page)
//
// SmsEmoaSampler with the paper's population of 100 minimizes ZDT1, 30 variables, for the paper's 20,000 trials. It
// prints how many trials are Pareto-optimal and the hypervolume they dominate up to the reference point (1, 1); the
// true front's is 2/3. The per-trial INFO lines are silenced so the output is the result lines the page quotes; a
// seeded sequential study replays exactly. About fifteen seconds: every ask reads the study's history.
//
//   Run:  dotnet run -c Release examples/methods/sms-emoa/SmsEmoaExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Visualization;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(
    directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
    sampler: new SmsEmoaSampler(populationSize: 100, seed: 42));
study.Optimize(t =>
{
    var x = new double[30];
    for (int i = 0; i < 30; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = 1 + 9 * x.Skip(1).Sum() / 29;
    return new[] { x[0], g * (1 - Math.Sqrt(x[0] / g)) };
}, nTrials: 20000);
var history = HypervolumeHistory.GetInfo(study, new[] { 1.0, 1.0 });
Console.WriteLine($"Pareto-optimal trials: {study.BestTrials.Count}");
Console.WriteLine($"Hypervolume: {history.Values[^1]:F4} (the true front: 0.6667)");
