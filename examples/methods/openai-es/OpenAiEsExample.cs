#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// OpenAI-ES method page — the example the page shows, from the first `using` line on. The text block under the
// example on the page is what this file prints.
//
// source: https://arxiv.org/abs/1703.03864 (Salimans et al., "Evolution Strategies as a Scalable Alternative to
//         Reinforcement Learning", 2017: Algorithm 1 and the refinements of §2.1)
//         https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html (the page)
//
// OpenAiEsSampler minimizes a 10-dimensional sphere whose minimum is at x_i = 2, away from the centre of the box the
// sampler starts at, for 2,000 trials with seed 42. Every trial is a perturbed point mean + σε; the mean itself is
// never a trial, so the best value is set by how far σ has shrunk. The per-trial INFO lines are silenced so the
// output is the result lines the page quotes; a seeded sequential study replays exactly.
//
//   Run:  dotnet run -c Release examples/methods/openai-es/OpenAiEsExample.cs

using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new OpenAiEsSampler(seed: 42));
study.Optimize(t =>
{
    double s = 0;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -5, 5);
        s += (x - 2) * (x - 2);
    }
    return s;
}, nTrials: 2000);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best trial: {study.BestTrial.Number}");
