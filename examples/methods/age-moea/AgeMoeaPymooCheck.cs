#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript

// AGE-MOEA method page — whole runs of OptunaSharp's AGE-MOEA survival against pymoo's own AGEMOEA, generation by
// generation, bit for bit.
//
// source: https://doi.org/10.1145/3321707.3321839 (Panichella, GECCO 2019: Algorithms 1-2)
//         https://github.com/anyoptimization/pymoo (pymoo 0.6.1.3, pymoo/algorithms/moo/age.py)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html (the page)
//
// The repository checks AGE-MOEA-2's whole runs against live pymoo (AgeMoea2ParityTests) and the 2019 survival score
// against a pymoo fixture (AgeMoea2OperatorParityTests.SurvivalScore_Age1_IsBitExact), but no whole run of the 2019
// algorithm. This file closes that gap for the page: age_moea_pymoo_reference.py writes the objective values of every
// generation of pymoo's AGEMOEA (its default operators) on the parity suite's box problem, and this file runs
// AgeMoea2Optimizer with the 2019 survival (AgeMoeaSurvival) on the same problem, seed and sizes and compares every
// number's bits. It builds as the friend assembly OptunaSharp.DotNetRunScript to reach those internal types.
//
//   Run:  python -I examples/methods/age-moea/age_moea_pymoo_reference.py age-moea-pymoo.json
//         dotnet run -c Release examples/methods/age-moea/AgeMoeaPymooCheck.cs -- age-moea-pymoo.json

using System.Text.Json;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.AgeMoea;

string path = args.Length > 0 ? args[0] : "age-moea-pymoo.json";
using var document = JsonDocument.Parse(File.ReadAllText(path));
bool all = true;
foreach (var run in document.RootElement.EnumerateArray())
{
    int seed = run.GetProperty("seed").GetInt32(), nVar = run.GetProperty("n_var").GetInt32();
    int nObj = run.GetProperty("n_obj").GetInt32(), popSize = run.GetProperty("pop_size").GetInt32();
    int nGen = run.GetProperty("n_gen").GetInt32();
    var pymoo = run.GetProperty("F").EnumerateArray()
        .Select(g => g.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray())
        .ToArray();
    var ours = new AgeMoea2Optimizer(Box(nVar, nObj), popSize, nGen, seed, survival: new AgeMoeaSurvival()).Run();
    int same = 0;
    for (int g = 0; g < Math.Min(pymoo.Length, ours.Count); g++)
        if (SameBits(pymoo[g], ours[g].F!)) same++;
    bool ok = same == pymoo.Length && ours.Count == pymoo.Length;
    all &= ok;
    Console.WriteLine($"seed {seed}, M = {nObj}, n = {nVar}, population {popSize}: " +
                      $"{same} of {pymoo.Length} generations bit-identical");
}
Console.WriteLine(all ? "AGE-MOEA matches pymoo's AGEMOEA" : "AGE-MOEA DIFFERS from pymoo's AGEMOEA");

// the parity suite's box problem, summed in numpy's pairwise order so every objective has numpy's bits
static AgeMoeaProblem Box(int nVar, int nObj) => new FunctionProblem(nVar, nObj, new double[nVar],
    Enumerable.Repeat(1.0, nVar).ToArray(), x =>
    {
        double[] Sum(Func<double, double> term) => new[] { MathUtil.PairwiseSum(x.Select(term).ToArray()) };
        var f = Sum(v => v * v).Concat(Sum(v => (v - 1.0) * (v - 1.0))).Concat(Sum(v => (v - 0.5) * (v - 0.5)));
        return f.Take(nObj).ToArray();
    });

// whether two generations hold the same individuals' objective values in the same order, bit for bit
static bool SameBits(double[][] a, double[][] b)
    => a.Length == b.Length && a.Zip(b).All(r => r.First.Length == r.Second.Length && r.First.Zip(r.Second)
        .All(v => BitConverter.DoubleToInt64Bits(v.First) == BitConverter.DoubleToInt64Bits(v.Second)));
