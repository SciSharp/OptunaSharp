using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using AwesomeAssertions;
using NumSharp;
using OptunaSharp.Samplers.CmaEs;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     <see cref="CatCmaWm" />'s stored state against cmaes 0.13.1's own pickle, byte for byte, with no Python at test
///     time: <c>oracle/catcmawm_oracle.json</c> (from <c>oracle/gen_catcmawm_oracle.py</c>) records the SHA-256 of every
///     state the reference flow stored (the full hex of the first two) and the pickle of an untold optimizer.
/// </summary>
/// <remarks>
///     <para>
///         The flow is the reference sampler's (OptunaHub's CatCmawmSampler, which <see cref="CmaEsSampler" /> follows):
///         every trial restores the last stored state, or builds an optimizer from a newly drawn seed while none is
///         stored; a trial that finds a complete generation tells it and stores the pickle; then the optimizer is
///         reseeded and asked once. Replaying it in C# with C#'s own pickles proves the writer (every stored state's
///         bytes) and the reader (every ask after a restore equals Python's); replaying it from Python's pickles proves
///         the reader on bytes Python wrote.
///     </para>
///     <para>
///         The oracle zeroes cmaes' <c>np.empty</c> function history at construction, as OptunaSharp builds it; a state
///         Python stores without that holds arbitrary bytes there, which OptunaSharp reads and writes back unchanged.
///     </para>
/// </remarks>
[TestClass]
public class CatCmaWmPickleOracleTests
{
    /// <summary>The oracle's optimizer cases: every shape the sampler hands CatCMAwM.</summary>
    /// <returns>One row per case name.</returns>
    public static IEnumerable<object[]> Cases()
        => new[]
            {
                "mixed", "integer_categorical", "continuous_categorical", "categorical_only", "integer_only", "popsize_given",
                "one_float_popsize_32", "one_integer_popsize_24", "integers_around_zero_popsize_40",
            }
            .Select(n => new object[] { n });

    /// <summary>
    ///     An optimizer that never told pickles to cmaes' bytes: Python floats where cmaes holds them (<c>_sigma</c>,
    ///     <c>_Delta</c>, <c>_gamma</c>, <c>_delta</c>, <c>_eps</c>), <c>None</c> for the eigendecomposition, one dtype
    ///     object per dtype, and the pristine generator of seed 1.
    /// </summary>
    /// <param name="name">The oracle case.</param>
    [DataTestMethod]
    [DynamicData(nameof(Cases), DynamicDataSourceType.Method)]
    public void FreshOptimizer_PicklesToCmaesBytes(string name)
    {
        CatCmaWmOracleTests.RequireOracleHost();
        JsonElement c = CatCmaWmOracleTests.Case(name);
        CatCmaWm opt = CatCmaWmOracleTests.Build(c.GetProperty("args"), c.GetProperty("fresh_seed").GetInt32());

        string hex = CmaPickle.ToHex(opt, restored: false);

        AssertSameHex(hex, c.GetProperty("fresh_pickle").GetString()!, $"{name}: fresh pickle");
    }

    /// <summary>
    ///     The reference flow replayed on C#'s own pickles: every stored state hashes to the state cmaes stored (the first
    ///     two equal its hex), and every ask after a restore equals cmaes' ask bit for bit.
    /// </summary>
    /// <param name="name">The oracle case.</param>
    [DataTestMethod]
    [DynamicData(nameof(Cases), DynamicDataSourceType.Method)]
    public void ReferenceFlow_EveryStoredStateEqualsCmaes(string name)
        => ReplayFlow(name, restoreFromPython: false);

    /// <summary>
    ///     The reference flow replayed from the pickles Python wrote (the first two stored states), then from C#'s: the
    ///     restored optimizer asks as cmaes asked, and the states it stores afterwards hash as cmaes' did, so a state
    ///     a Python worker stored continues in C# as it would have in Python.
    /// </summary>
    /// <param name="name">The oracle case.</param>
    [DataTestMethod]
    [DynamicData(nameof(Cases), DynamicDataSourceType.Method)]
    public void ReferenceFlow_FromPythonsPickles_ContinuesAsCmaes(string name)
        => ReplayFlow(name, restoreFromPython: true);

    /// <summary>A state of another class is refused with the class it names, before any attribute is read.</summary>
    [TestMethod]
    public void CatCmaWmFromHex_OtherClass_ThrowsValueError()
    {
        // A cmaes CMA state of the CMA pickle oracle would do; any pickled instance of another class shows the guard.
        var cma = new Cma(mean: new[] { 0.5, 0.5 }, sigma: 0.2, seed: 1);
        string hex = CmaPickle.ToHex(cma, restored: false);

        Action act = () => CmaPickle.CatCmaWmFromHex(hex);

        act.Should().Throw<ValueError>().WithMessage("*not a cmaes CatCMAwM*CMA*");
    }

    /// <summary>
    ///     Replays one optimizer case through the reference flow, restoring from the stored text each trial.
    /// </summary>
    /// <param name="name">The oracle case.</param>
    /// <param name="restoreFromPython">
    ///     Whether a stored state whose Python hex the oracle keeps is replaced by that hex before the next restore.
    /// </param>
    private static void ReplayFlow(string name, bool restoreFromPython)
    {
        CatCmaWmOracleTests.RequireOracleHost();
        JsonElement c = CatCmaWmOracleTests.Case(name);
        JsonElement args = c.GetProperty("args");
        var trials = c.GetProperty("trials").EnumerateArray().ToList();
        var tells = c.GetProperty("tells").EnumerateArray().ToList();

        string? stored = null;
        int tellIndex = 0;
        var asked = new List<(int Generation, CatCmaWm.Solution Solution, double Value)>();
        for (int t = 0; t < trials.Count; t++)
        {
            JsonElement trial = trials[t];
            string where = $"{name}, trial {t}";

            // Python restores the stored state, or builds a new optimizer from a drawn seed while none is stored.
            CatCmaWm opt;
            bool restored = stored is not null;
            if (stored is not null)
            {
                opt = CmaPickle.CatCmaWmFromHex(stored);
                trial.GetProperty("init_seed").ValueKind.Should().Be(JsonValueKind.Null, where + ": no seed drawn after a store");
            }
            else
            {
                opt = CatCmaWmOracleTests.Build(args, trial.GetProperty("init_seed").GetInt32());
            }

            var current = asked.Where(a => a.Generation == opt.Generation).ToList();
            if (current.Count >= opt.PopulationSize)
            {
                opt.Tell(current.Take(opt.PopulationSize).Select(a => (a.Solution, a.Value)).ToList());
                string hex = CmaPickle.ToHex(opt, restored);
                JsonElement tell = tells[tellIndex++];
                tell.GetProperty("trial").GetInt32().Should().Be(t, where + ": the oracle told at this trial");
                if (tell.TryGetProperty("pickle", out JsonElement pythonHex))
                {
                    AssertSameHex(hex, pythonHex.GetString()!, $"{where}: stored state {tellIndex}");
                    stored = restoreFromPython ? pythonHex.GetString()! : hex;
                }
                else
                {
                    Sha256(hex).Should().Be(tell.GetProperty("sha256").GetString(), $"{where}: stored state {tellIndex}");
                    stored = hex;
                }
            }

            opt.ReseedRng(trial.GetProperty("trial_seed").GetInt32());
            CatCmaWm.Solution sol = opt.Ask();
            opt.Generation.Should().Be(trial.GetProperty("generation").GetInt32(), where);
            AssertBits(sol.VRaw, trial.GetProperty("v_raw"), where + " v_raw");
            AssertBits(sol.X, trial.GetProperty("x"), where + " x");
            AssertBits(sol.Z, trial.GetProperty("z"), where + " z");
            AssertOneHot(sol.C, trial.GetProperty("c"), where + " c");
            asked.Add((opt.Generation, sol, trial.GetProperty("value").GetDouble()));
        }
        tellIndex.Should().Be(tells.Count, "every recorded store was replayed");
    }

    /// <summary>The SHA-256 of a pickle given as hex, lowercase hex, as the oracle records it.</summary>
    /// <param name="hex">The pickle's hex text.</param>
    /// <returns>The digest.</returns>
    private static string Sha256(string hex) => Convert.ToHexString(SHA256.HashData(Convert.FromHexString(hex))).ToLowerInvariant();

    /// <summary>
    ///     Asserts two pickles' hex texts are equal, reporting the first differing byte with its surroundings, which names
    ///     the attribute far faster than a bare inequality.
    /// </summary>
    /// <param name="actual">C#'s hex.</param>
    /// <param name="expected">Python's hex.</param>
    /// <param name="because">The failure context.</param>
    private static void AssertSameHex(string actual, string expected, string because)
    {
        if (actual == expected)
            return;
        int i = 0;
        while (i < actual.Length && i < expected.Length && actual[i] == expected[i])
            i++;
        int from = Math.Max(0, i / 2 * 2 - 64);
        string Around(string h) => h.Substring(from, Math.Min(160, h.Length - from));
        Assert.Fail($"{because}: pickles differ at byte {i / 2} (lengths {actual.Length / 2} vs {expected.Length / 2} bytes)\n"
                    + $"  C#:     {Around(actual)}\n  Python: {Around(expected)}");
    }

    /// <summary>Asserts an array equals the oracle's bit for bit (or that both are absent).</summary>
    /// <param name="actual">The C# values, or null.</param>
    /// <param name="expected">The oracle's array, or JSON null.</param>
    /// <param name="because">The failure context.</param>
    private static void AssertBits(double[]? actual, JsonElement expected, string because)
    {
        if (expected.ValueKind == JsonValueKind.Null)
        {
            actual.Should().BeNull(because);
            return;
        }
        actual.Should().NotBeNull(because);
        var e = expected.EnumerateArray().Select(v => v.GetDouble()).ToArray();
        actual!.Length.Should().Be(e.Length, because);
        for (int i = 0; i < e.Length; i++)
            BitConverter.DoubleToInt64Bits(actual[i]).Should().Be(BitConverter.DoubleToInt64Bits(e[i]),
                $"{because}[{i}]: {actual[i]:R} vs {e[i]:R}");
    }

    /// <summary>Asserts a one-hot categorical sample equals the oracle's rows of 0/1 (or that both are absent).</summary>
    /// <param name="actual">The C# sample, or null.</param>
    /// <param name="expected">The oracle's rows, or JSON null.</param>
    /// <param name="because">The failure context.</param>
    private static void AssertOneHot(bool[,]? actual, JsonElement expected, string because)
    {
        if (expected.ValueKind == JsonValueKind.Null)
        {
            actual.Should().BeNull(because);
            return;
        }
        actual.Should().NotBeNull(because);
        var rows = expected.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetInt32() == 1).ToArray()).ToArray();
        actual!.GetLength(0).Should().Be(rows.Length, because);
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[i].Length; j++)
                actual[i, j].Should().Be(rows[i][j], $"{because}[{i},{j}]");
    }
}
