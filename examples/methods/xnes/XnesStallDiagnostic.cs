#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false

// xNES on a rotated ellipsoid: why the run stalls (paper audit PA-6, docs/qa/PAPER_AUDIT.md).
//
// source: https://jmlr.org/papers/v15/wierstra14a.html (Wierstra et al., "Natural Evolution Strategies", JMLR 15,
//         2014: xNES, §3.4, Algorithm 5)
//
// XnesSampler (seed 0) minimizes the rotated ellipsoid of examples/methods/snes/SnesRuns.cs (condition number 1e6,
// d = 10, the same seeded rotation) for 500, 1,000, 2,000 and 3,000 trials. After each run it reads the optimizer
// state the sampler stores in the newest trial's system attributes ("xnes:optimizer:<chunk>", a tag line and JSON)
// and prints σ, the generation, and the eigenvalues of the search covariance C = σ² B Bᵀ in the unit box Optuna
// transforms the parameters into. σ stays well above zero, but C's largest eigenvalue grows past the box: most
// candidates are then clamped, and the best value stops improving.
//
//   Run:  dotnet run -c Release examples/methods/xnes/XnesStallDiagnostic.cs

using System.Globalization;
using System.Text.Json;
using NumSharp;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);   // the per-trial INFO lines would bury the four result lines
const int Dim = 10;
double[,] rotation = RandomRotation(Dim, seed: 12345);   // SnesRuns.cs's rotation: the same problem

foreach (int trials in new[] { 500, 1_000, 2_000, 3_000 })
{
    var study = Optuna.CreateStudy(sampler: new XnesSampler(seed: 0));
    study.Optimize(t =>
    {
        var x = new double[Dim];
        for (int i = 0; i < Dim; i++) x[i] = t.SuggestFloat($"x{i}", -5, 5);
        return Ellipsoid(Rotate(rotation, x));
    }, nTrials: trials);

    // the newest trial that stored the optimizer: its chunks in index order, the tag line dropped
    var holder = study.Trials.Where(t => t.SystemAttrs.ContainsKey("xnes:optimizer:0")).MaxBy(t => t.Number)!;
    string text = string.Concat(holder.SystemAttrs
        .Where(kv => kv.Key.StartsWith("xnes:optimizer:", StringComparison.Ordinal))
        .OrderBy(kv => int.Parse(kv.Key.Split(':')[2], CultureInfo.InvariantCulture))
        .Select(kv => (string)kv.Value!));
    using var state = JsonDocument.Parse(text[(text.IndexOf('\n') + 1)..]);
    double sigma = Field(state.RootElement, "Sigma").GetDouble();
    int generation = Field(state.RootElement, "Generation").GetInt32();
    var b = np.array(Field(state.RootElement, "B").EnumerateArray()
        .Select(row => row.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray());
    double[] eig = np.linalg.eigvalsh(sigma * sigma * np.dot(b, b.T)).ToArray<double>().Order().ToArray();

    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
        $"{trials,5} trials: best {study.BestValue,-9:G4} generation {generation,3}  σ {sigma:G3}  " +
        $"eig(C) {eig[0]:G2} … {eig[^1]:G2}"));
}

// a JSON property by name, whatever casing the state serializer chose
static JsonElement Field(JsonElement obj, string name)
    => obj.EnumerateObject().First(p => p.Name.Equals(name, StringComparison.OrdinalIgnoreCase)).Value;

// axis-aligned ellipsoid: axis i weighs 10^(6i/(d-1)), so the condition number is 1e6
static double Ellipsoid(double[] x)
{
    double s = 0;
    for (int i = 0; i < x.Length; i++) s += Math.Pow(10, 6.0 * i / (x.Length - 1)) * x[i] * x[i];
    return s;
}

// y = R x for an orthogonal R
static double[] Rotate(double[,] r, double[] x)
{
    var y = new double[x.Length];
    for (int i = 0; i < x.Length; i++)
        for (int j = 0; j < x.Length; j++) y[i] += r[i, j] * x[j];
    return y;
}

// the seeded random orthogonal matrix of SnesRuns.cs (Gram-Schmidt over Box-Muller normals; a test problem, not a
// sampler, so System.Random is allowed)
static double[,] RandomRotation(int d, int seed)
{
    var rnd = new Random(seed);
    var m = new double[d, d];
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
            m[i, j] = Math.Sqrt(-2 * Math.Log(1 - rnd.NextDouble())) * Math.Cos(2 * Math.PI * rnd.NextDouble());
    for (int i = 0; i < d; i++)
    {
        for (int k = 0; k < i; k++)
        {
            double dot = 0;
            for (int j = 0; j < d; j++) dot += m[i, j] * m[k, j];
            for (int j = 0; j < d; j++) m[i, j] -= dot * m[k, j];
        }
        double norm = 0;
        for (int j = 0; j < d; j++) norm += m[i, j] * m[i, j];
        norm = Math.Sqrt(norm);
        for (int j = 0; j < d; j++) m[i, j] /= norm;
    }
    return m;
}
