#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// SNES method page — the example the page shows, from the first `using` line on. The text block under the example
// on the page is what this file prints.
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: separable NES, §3.5, Algorithm 6)
//         https://scisharp.github.io/OptunaSharp/docs/methods/snes.html (the page)
//
// SnesSampler minimizes a 10-dimensional sphere for 500 trials with seed 42. The per-trial INFO lines are silenced
// so the output is the two result lines the page quotes; a seeded sequential study replays exactly.
//
//   Run:  dotnet run -c Release examples/methods/snes/SnesExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new SnesSampler(seed: 42));
study.Optimize(t =>
{
    double s = 0;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -5, 5);
        s += x * x;
    }
    return s;
}, nTrials: 500);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best trial: {study.BestTrial.Number}");
