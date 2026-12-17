#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// xNES after convergence: why every generation logs a dropped update (paper audit PA-7, docs/qa/PAPER_AUDIT.md).
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: xNES, §3.4, Algorithm 5)
//
// The xNES page's example problem (two-dimensional Rosenbrock, XnesSampler with seed 1) run for 1,400, 1,500, 1,520,
// 1,600 and 2,000 trials. After each run the file reads the optimizer state stored in the newest trial's system
// attributes ("xnes:optimizer:<chunk>", a tag line and JSON) and prints the generation, σ, the mean in the unit box,
// the best value and the dropped-update warnings the run logged. Once σ falls below the spacing of doubles near the
// mean (about 1.1e-16 at 0.6), every candidate rounds to the mean or a neighbouring double, the noise rebuilt from it
// is enormous, the step overflows, and the QA-91 guard drops it with a warning: from then on, every generation. The
// warnings are counted by a log handler of this file instead of printed.
//
//   Run:  dotnet run -c Release examples/methods/xnes/XnesConvergedWarnings.cs

using System.Globalization;
using System.Text.Json;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

// The warnings are the subject: emitted (Warning), kept off the console (no default handler) and counted.
OptunaLogging.SetVerbosity(LogLevel.Warning);
OptunaLogging.DisableDefaultHandler();
var drops = new DropCounter();
OptunaLogging.AddHandler(drops);

foreach (int trials in new[] { 1_400, 1_500, 1_520, 1_600, 2_000 })
{
    drops.Reset();   // each run is a new study, so its count starts at zero
    var study = Optuna.CreateStudy(sampler: new XnesSampler(seed: 1));
    study.Optimize(t =>
    {
        double x = t.SuggestFloat("x", -5, 5);
        double y = t.SuggestFloat("y", -5, 5);
        return Math.Pow(1 - x, 2) + 100 * Math.Pow(y - x * x, 2);
    }, nTrials: trials);

    // the newest trial that stored the optimizer: its chunks in index order, the tag line dropped
    var holder = study.Trials.Where(t => t.SystemAttrs.ContainsKey("xnes:optimizer:0")).MaxBy(t => t.Number)!;
    string text = string.Concat(holder.SystemAttrs
        .Where(kv => kv.Key.StartsWith("xnes:optimizer:", StringComparison.Ordinal))
        .OrderBy(kv => int.Parse(kv.Key.Split(':')[2], CultureInfo.InvariantCulture))
        .Select(kv => (string)kv.Value!));
    using var state = JsonDocument.Parse(text[(text.IndexOf('\n') + 1)..]);
    double[] mean = Field(state.RootElement, "Mean").EnumerateArray().Select(v => v.GetDouble()).ToArray();
    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
        $"{trials,5} trials: generation {Field(state.RootElement, "Generation").GetInt32()}  " +
        $"σ {Field(state.RootElement, "Sigma").GetDouble():G3}  mean {mean[0]:R}, {mean[1]:R}  " +
        $"best {study.BestValue:G3}  dropped-update warnings {drops.Count}"));
}

// a JSON property by name, whatever casing the state serializer chose
static JsonElement Field(JsonElement obj, string name)
    => obj.EnumerateObject().First(p => p.Name.Equals(name, StringComparison.OrdinalIgnoreCase)).Value;

/// <summary>
///     Counts XnesSampler's dropped-update warnings (QA-91: "`XnesSampler` dropped the update of generation ..."), the
///     flood this file measures, instead of letting them reach the console.
/// </summary>
/// <remarks>
///     Records arrive synchronously on the thread that logs them; one study runs at a time here, but the count uses
///     <see cref="Interlocked" /> anyway so the class stays correct if a caller parallelizes. It counts every such record
///     in the process: read it only while one study runs, after <see cref="Reset" />.
/// </remarks>
sealed class DropCounter : ILogHandler
{
    private int _count;

    /// <summary>The dropped-update warnings received since the last <see cref="Reset" />.</summary>
    public int Count => Volatile.Read(ref _count);

    /// <summary>Starts a new count, for the next study.</summary>
    public void Reset() => Interlocked.Exchange(ref _count, 0);

    /// <summary>Counts the record when it is the dropped-update warning; ignores any other.</summary>
    /// <param name="record">The record the library emits.</param>
    public void Emit(in LogRecord record)
    {
        // the text XnesOptimizer.DropUpdate writes; other warnings (none expected here) are not counted
        if (record.Message.Contains("dropped the update", StringComparison.Ordinal))
            Interlocked.Increment(ref _count);
    }
}
