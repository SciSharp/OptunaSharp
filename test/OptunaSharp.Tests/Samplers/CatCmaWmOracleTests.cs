using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AwesomeAssertions;
using OptunaSharp.Samplers.CmaEs;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     <see cref="CatCmaWm" /> against cmaes 0.13.1's <c>CatCMAwM</c>, bit for bit, with no Python at test time: the
///     committed oracle (<c>oracle/catcmawm_oracle.json</c>, from <c>oracle/gen_catcmawm_oracle.py</c>) records real
///     runs driven exactly as the reference sampler drives the optimizer (reseed, ask, tell a complete generation).
///     Every asked solution (raw Gaussian sample, repaired continuous values, discretized integers, one-hot categorical
///     sample) and the state after every tell must match to the last bit.
/// </summary>
/// <remarks>
///     The cases cover each shape <see cref="CmaEsSampler" /> can hand the optimizer: continuous, integer and
///     categorical together; integer and categorical (a kernel study's space); continuous and categorical (the
///     box-penalty path); categorical alone (no Gaussian at all); integer alone; and a given population size. Three more
///     hold the shapes where numpy sums pairwise and an in-order sum parts once mu reaches 8: one numeric coordinate at
///     populations 32 and 24 (y_w and rank_mu), and integer grids around 0 at population 40 (the centering's bias).
///     The last one fails at tell 6 when the bias is summed in order, and the other two fail at tell 1 when y_w is.
/// </remarks>
[TestClass]
public class CatCmaWmOracleTests
{
    private static readonly Lazy<JsonElement> OracleDoc = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "oracle", "catcmawm_oracle.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    /// <summary>
    ///     Replays one optimizer case: every ask equals cmaes' (each array bit for bit, the one-hot sample entry for
    ///     entry) and every tell leaves the state cmaes reached (each digested attribute bit for bit).
    /// </summary>
    /// <param name="name">The oracle case.</param>
    [DataTestMethod]
    [DataRow("mixed")]
    [DataRow("integer_categorical")]
    [DataRow("continuous_categorical")]
    [DataRow("categorical_only")]
    [DataRow("integer_only")]
    [DataRow("popsize_given")]
    [DataRow("one_float_popsize_32")]
    [DataRow("one_integer_popsize_24")]
    [DataRow("integers_around_zero_popsize_40")]
    public void Replay_EveryAskAndTell_EqualsCmaes(string name)
    {
        RequireOracleHost();
        JsonElement c = Case(name);
        var trials = c.GetProperty("trials").EnumerateArray().ToList();
        var tells = c.GetProperty("tells").EnumerateArray().ToList();
        CatCmaWm opt = Build(c.GetProperty("args"), trials[0].GetProperty("init_seed").GetInt32());

        var asked = new List<(int Generation, CatCmaWm.Solution Solution, double Value)>();
        int tellIndex = 0;
        for (int t = 0; t < trials.Count; t++)
        {
            JsonElement trial = trials[t];
            // The reference flow tells at the start of the trial that finds a complete generation, before it asks.
            var current = asked.Where(a => a.Generation == opt.Generation).ToList();
            if (current.Count >= opt.PopulationSize)
            {
                opt.Tell(current.Take(opt.PopulationSize).Select(a => (a.Solution, a.Value)).ToList());
                JsonElement tell = tells[tellIndex++];
                tell.GetProperty("trial").GetInt32().Should().Be(t, "the oracle told at this trial");
                AssertState(opt.Digest(), tell.GetProperty("state"), $"{name}, tell {tellIndex}");
            }

            opt.ReseedRng(trial.GetProperty("trial_seed").GetInt32());
            CatCmaWm.Solution sol = opt.Ask();
            string where = $"{name}, trial {t}";
            opt.Generation.Should().Be(trial.GetProperty("generation").GetInt32(), where);
            AssertBits(sol.VRaw, trial.GetProperty("v_raw"), where + " v_raw");
            AssertBits(sol.X, trial.GetProperty("x"), where + " x");
            AssertBits(sol.Z, trial.GetProperty("z"), where + " z");
            AssertOneHot(sol.C, trial.GetProperty("c"), where + " c");
            asked.Add((opt.Generation, sol, trial.GetProperty("value").GetDouble()));
        }
        tellIndex.Should().Be(tells.Count, "every recorded tell was replayed");
    }

    // ---- the oracle ---------------------------------------------------------------------------------

    /// <summary>Finds an optimizer case by name.</summary>
    /// <param name="name">The case's name.</param>
    /// <returns>The case.</returns>
    /// <exception cref="InvalidOperationException">The oracle has no such case.</exception>
    internal static JsonElement Case(string name)
        => OracleDoc.Value.GetProperty("optimizer_cases").EnumerateArray()
            .First(c => c.GetProperty("name").GetString() == name);

    /// <summary>Builds the optimizer a case's <c>args</c> describe (the oracle's spaces are float grids, as the sampler's).</summary>
    /// <param name="args">The case's CatCMAwM keyword arguments.</param>
    /// <param name="seed">The generator's seed.</param>
    /// <returns>The optimizer.</returns>
    internal static CatCmaWm Build(JsonElement args, int? seed)
    {
        double[,]? x = null;
        if (args.TryGetProperty("x_space", out var xs))
        {
            var rows = xs.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
            x = new double[rows.Length, 2];
            for (int i = 0; i < rows.Length; i++)
            {
                x[i, 0] = rows[i][0];
                x[i, 1] = rows[i][1];
            }
        }
        double[][]? z = args.TryGetProperty("z_space", out var zs)
            ? zs.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray()
            : null;
        int[]? cs = args.TryGetProperty("c_space", out var cv) ? cv.EnumerateArray().Select(v => v.GetInt32()).ToArray() : null;
        int? popsize = args.TryGetProperty("population_size", out var p) ? p.GetInt32() : null;
        return new CatCmaWm(x, z, cs, popsize, seed: seed);
    }

    /// <summary>
    ///     Skips (Inconclusive) where the oracle cannot be reproduced bit for bit: it was captured on Windows x64 with
    ///     OpenBLAS's Haswell kernels, and its states carry every eigendecomposition, BLAS product and libm result of the
    ///     run, as <c>CmaPickleOracleTests</c>' oracle does.
    /// </summary>
    /// <remarks>
    ///     The kernel check is <c>CmaPickleOracleTests</c>' rule (1.1.0's 4cbbef1), which this guard lacked: CI pins
    ///     <c>OPENBLAS_CORETYPE=Haswell</c> except on Windows on AMD CPUs with AVX-512, where OpenBLAS 0.3.34's forced
    ///     Haswell kernels fault (<c>.github/scripts/openblas_coretype.sh</c>). A 1.2.0 rehearsal's Windows job landed on
    ///     such a runner (run 49787666751, 2026-12-16) and OpenBLAS's own kernels left 34 of these cases a last bit or two
    ///     away (the <c>mixed</c> replay's <c>A[2]</c> after its first tell: 1.7957784905570686 against the oracle's
    ///     1.795778490557069); the same commit passed on the PR's Windows job, which ran pinned. Every case is skipped on
    ///     other kernels: the states hold whatever BLAS product the run made.
    /// </remarks>
    /// <exception cref="AssertInconclusiveException">The host is not Windows x64, or OpenBLAS is not running its Haswell kernels.</exception>
    internal static void RequireOracleHost()
    {
        if (!OperatingSystem.IsWindows()
            || System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture != System.Runtime.InteropServices.Architecture.X64)
            Assert.Inconclusive("The CatCMAwM oracle was captured on Windows x64; other hosts' libm/OpenBLAS differ in the last bit.");
        // openblas_get_corename(); null only without a loaded OpenBLAS, which OptunaSharp's module initializer rules out.
        if (NumSharp.Interop.OpenBLAS.OpenBlasEngine.CoreName is not "Haswell")
            Assert.Inconclusive(
                "The CatCMAwM oracle was captured on OpenBLAS's Haswell kernels; this process runs " +
                $"'{NumSharp.Interop.OpenBLAS.OpenBlasEngine.CoreName}' (OPENBLAS_CORETYPE=" +
                $"{Environment.GetEnvironmentVariable("OPENBLAS_CORETYPE") ?? "unset"}), whose last bits differ.");
    }

    // ---- assertions ---------------------------------------------------------------------------------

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

    /// <summary>Asserts every attribute the oracle digested equals the C# state bit for bit.</summary>
    /// <param name="actual">The C# digest.</param>
    /// <param name="expected">The oracle's digest.</param>
    /// <param name="because">The failure context.</param>
    private static void AssertState(Dictionary<string, double[]> actual, JsonElement expected, string because)
    {
        foreach (JsonProperty p in expected.EnumerateObject())
        {
            actual.Should().ContainKey(p.Name, because);
            double[] e = p.Value.ValueKind == JsonValueKind.Array
                ? p.Value.EnumerateArray().Select(v => v.GetDouble()).ToArray()
                : new[] { p.Value.GetDouble() };
            double[] a = actual[p.Name];
            a.Length.Should().Be(e.Length, $"{because} {p.Name}");
            for (int i = 0; i < e.Length; i++)
                BitConverter.DoubleToInt64Bits(a[i]).Should().Be(BitConverter.DoubleToInt64Bits(e[i]),
                    $"{because} {p.Name}[{i}]: {a[i]:R} vs {e[i]:R}");
        }
    }
}
