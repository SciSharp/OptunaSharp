#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// SMS-EMOA method page — what one failed trial does to SmsEmoaSampler (paper audit PA-23, docs/qa/PAPER_AUDIT.md).
//
// source: https://doi.org/10.1016/j.ejor.2006.08.008 (Beume, Naujoks and Emmerich, "SMS-EMOA: Multiobjective
//         selection based on dominated hypervolume", EJOR 181(3), 2007: the steady-state loop of Algorithm 1)
//         https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html (the page)
//
// SmsEmoaSampler rebuilds its population by replaying the survival step over the study's COMPLETE trials in trial-number
// order (SmsEmoaSampler.ReconstructPopulation): the initial population needs trials 0 to μ − 1 all complete, and the
// replay stops at the first trial number it cannot find. A trial that failed is never complete. This file runs ZDT1
// (30 variables) with SmsEmoaSampler(populationSize: 100, seed: 0) for 5,000 trials three ways: with no failure; with
// the objective returning NaN once, at trial 50 (inside the initial population); and once at trial 500 (after it). A
// NaN value fails the trial, as in Optuna. For each it prints the hypervolume of all trials up to the reference point
// (1, 10), far enough that early, unconverged trials already count (the true front's is 9 2/3), at trials 500, 1,000
// and 5,000.
//
//   Run:  dotnet run -c Release examples/methods/sms-emoa/SmsEmoaFailedTrial.cs

using System.Globalization;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Visualization;

// the failed trial logs one warning ("Trial 50 failed ..."); it is the point of the run, not of its output
OptunaLogging.SetVerbosity(LogLevel.Error);

Console.WriteLine("| Failed trial | 500 trials | 1,000 trials | 5,000 trials |");
Console.WriteLine("|---|---|---|---|");
foreach (int? failAt in new int?[] { null, 50, 500 })
{
    var study = Optuna.CreateStudy(
        directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
        sampler: new SmsEmoaSampler(populationSize: 100, seed: 0));
    study.Optimize(t =>
    {
        var x = new double[30];
        for (int i = 0; i < 30; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
        double g = 1 + 9 * x.Skip(1).Sum() / 29;
        // the one failure: a NaN value marks this trial failed
        if (t.Number == failAt) return new[] { double.NaN, double.NaN };
        return new[] { x[0], g * (1 - Math.Sqrt(x[0] / g)) };
    }, nTrials: 5000);

    // the hypervolume history over the complete trials; its entries follow trial numbers, so look each budget up by
    // the last entry at or below it
    var history = HypervolumeHistory.GetInfo(study, new[] { 1.0, 10.0 });
    string At(int budget)
    {
        int k = history.TrialNumbers.ToList().FindLastIndex(n => n < budget);
        return history.Values[k].ToString("F4", CultureInfo.InvariantCulture);
    }
    string label = failAt is null ? "none" : $"trial {failAt}";
    Console.WriteLine($"| {label} | {At(500)} | {At(1_000)} | {At(5_000)} |");
}
