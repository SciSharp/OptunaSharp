using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     <see cref="Trial" />'s suggestion path hands the in-memory storage the box it already holds for a float or integer
///     value, instead of letting the storage box the same number again (2026-12-07 perf pass). The storage must still hold
///     exactly what it held before: these tests run the same studies against <see cref="InMemoryStorage" /> and against a
///     subclass that overrides nothing, which the exact-type test sends down the general path, and compare every stored
///     parameter's type and bits.
/// </summary>
[TestClass]
public class SuggestedValueBoxTests
{
    /// <summary>
    ///     Sampled floats, log floats, stepped floats, integers, log and stepped integers and categoricals, plus enqueued
    ///     values on the edges the shortcut must leave alone: <c>-0.0</c>, a long beyond 2^53 (its internal double converts
    ///     back to another long), an integer given for a float parameter and a float given for an integer one.
    /// </summary>
    [TestMethod]
    public void ShortcutAndGeneralPath_StoreTheSameParams_TypeAndBits()
    {
        var shortcut = Run(new InMemoryStorage());
        var general = Run(new GeneralPathStorage());

        shortcut.Count.Should().Be(general.Count);
        for (int t = 0; t < shortcut.Count; t++)
        {
            shortcut[t].Keys.Should().Equal(general[t].Keys, $"trial {t}");
            foreach (var key in shortcut[t].Keys)
            {
                object? a = shortcut[t][key], b = general[t][key];
                a?.GetType().Should().Be(b?.GetType(), $"trial {t}, {key}");
                if (a is double da)
                    BitConverter.DoubleToInt64Bits(da).Should().Be(BitConverter.DoubleToInt64Bits((double)b!), $"trial {t}, {key}");
                else
                    a.Should().Be(b, $"trial {t}, {key}");
            }
        }
    }

    /// <summary>Runs the mixed study on a storage and returns each trial's stored parameters, in trial order.</summary>
    /// <param name="storage">The storage under test.</param>
    /// <returns>Every trial's parameters as the storage returns them.</returns>
    private static List<IReadOnlyDictionary<string, object?>> Run(InMemoryStorage storage)
    {
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(seed: 5));
        study.EnqueueTrial(new OrderedDict<string, object?>
        {
            ["x"] = -0.0,
            ["big"] = (1L << 53) + 1,
            ["xi"] = 3L,
            ["n"] = 4.0,
        });
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", -5, 5);
            double lr = t.SuggestFloat("lr", 1e-4, 1, log: true);
            double z = t.SuggestFloat("z", 0.1, 0.9, step: 0.2);
            double xi = t.SuggestFloat("xi", -10, 10);
            long n = t.SuggestInt("n", 0, 10);
            long big = t.SuggestInt("big", 0, long.MaxValue / 2);
            long m = t.SuggestInt("m", 1, 128, log: true);
            long k = t.SuggestInt("k", 0, 20, step: 5);
            string c = t.SuggestCategorical("c", new[] { "a", "b" });
            return x * x + lr + z + xi + n + m + k + (big % 7) + (c == "a" ? 1 : 0);
        }, nTrials: 40);
        return study.Trials.Select(t => t.Params).ToList();
    }

    /// <summary>An in-memory storage that overrides nothing: not the exact type, so suggestions take the general path.</summary>
    private sealed class GeneralPathStorage : InMemoryStorage
    {
    }
}
