#:project ../../../src/OptunaSharp.Core/OptunaSharp.Core.csproj
#:property PublishAot=false
#:property AssemblyName=OptunaSharp.DotNetRunScript

// AGE-MOEA-2 method page — the paper's worked numbers (§2.2, §3.1.1, §3.2.2) through OptunaSharp's own kernels, and the
// curves of the page's figure (a).
//
// source: https://doi.org/10.1145/3512290.3528732 (Panichella, GECCO 2022: §2.2 and Figure 1 (points A, B and C of the
//         unit circle, p = 2, and Eq. 4's estimate at each), §3.1 (Eqs. 6-9: Newton-Raphson on f(p) = log Σ a_i^p) and
//         §3.1.1 (four iterations from p0 = 1 at A, B and C), §3.2.2 and Figure 2 (the geodesic between (0, 1) and (1, 0))
//         https://github.com/anyoptimization/pymoo/blob/0.6.1.3/pymoo/algorithms/moo/age2.py (find_zero, which
//         AgeMoea2Survival.FindZero ports with its stopping test)
//         https://github.com/BIMK/PlatEMO (Algorithms/Multi-objective optimization/AGE-MOEA-II: the author's
//         NewtonRaphsonMethod, which stops when two iterates differ by at most 0.001)
//         https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html (the page)
//
// Prints:
//   1. Eq. 4 (AGE-MOEA's estimate) at A as Figure 1 prints it, at A as Figure 1 draws it, at B and at C;
//   2. four Newton iterations from p0 = 1 at the same points: the correct step and the step as Eq. 9 prints it;
//   3. how many iterations pymoo's find_zero runs (its stopping test compares with 1, not with the last iterate) and
//      how many PlatEMO's runs, with the exponents each returns;
//   4. the geodesic of §3.2.2 from AgeMoea2Survival.PairwiseDistances, beside the arc and the straight line.
// With a path argument it also writes the curves of the page's figure (a): Eq. 4 and find_zero at every point of the
// unit curves p = 0.5, 1, 2 and 4, by the point's angle.
//
//   Run:  dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Geometry.cs -- [curves.csv]

using System.Globalization;
using OptunaSharp.Samplers.AgeMoea;

var invariant = CultureInfo.InvariantCulture;

// Figure 1's points: A is printed at angle (π − 4)/2, outside the quadrant, but drawn near the f2 axis, at (π − 0.4)/2
var points = new (string Name, string Angle, double[] A)[]
{
    ("A as printed", "(π − 4)/2", OnCircle((Math.PI - 4) / 2)),
    ("A as drawn", "(π − 0.4)/2", OnCircle((Math.PI - 0.4) / 2)),
    ("B", "π/8", OnCircle(Math.PI / 8)),
    ("C", "π/16", OnCircle(Math.PI / 16)),
};

Console.WriteLine("1. Eq. 4, p = log M / (log M − log Σ a_i), on the unit circle (the true p is 2)");
foreach (var (name, angle, a) in points)
    Console.WriteLine(string.Create(invariant,
        $"   {name,-13} angle {angle,-10} ({a[0]:F3}, {a[1]:F3}): p = {Eq4(a):F15}"));
Console.WriteLine();

Console.WriteLine("2. Newton-Raphson from p0 = 1, four steps p − log(Σ a^p) · Σ a^p / Σ a^p log a,");
Console.WriteLine("   and four steps as Eq. 9 prints them, p + log(Σ a^p) / Σ a^p log a");
foreach (var (name, _, a) in points.Skip(1))
{
    double correct = 1, printed = 1;
    var printedPath = new List<double>();
    for (int i = 0; i < 4; i++)
    {
        correct = NewtonStep(a, correct);
        printed = PrintedStep(a, printed);
        printedPath.Add(printed);
    }
    string asPrinted = string.Join(", ", printedPath.Select(v => v.ToString("F3", invariant)));
    Console.WriteLine(string.Create(invariant, $"   {name,-13} p4 = {correct:F15}; as printed: {asPrinted}"));
}
Console.WriteLine();

Console.WriteLine("3. To the precision 0.001: pymoo's find_zero (AgeMoea2Survival.FindZero) stops only");
Console.WriteLine("   when an iterate is within 0.001 of 1, PlatEMO's NewtonRaphsonMethod when two are");
foreach (var (name, _, a) in points.Skip(1))
{
    var (pymooP, pymooIterations) = Newton(a, untilNearOne: true);
    var (platEmoP, platEmoIterations) = Newton(a, untilNearOne: false);
    // the counting copy must return what the library returns, bit for bit
    bool same = BitConverter.DoubleToInt64Bits(pymooP) ==
                BitConverter.DoubleToInt64Bits(AgeMoea2Survival.FindZero(a, 2, 0.001));
    Console.WriteLine(string.Create(invariant,
        $"   {name,-13} pymoo {pymooIterations} iterations: {pymooP:R}{(same ? "" : " (NOT FindZero's)")}; " +
        $"PlatEMO {platEmoIterations}: {platEmoP:R}"));
}
Console.WriteLine();

var distances = new AgeMoea2Survival().PairwiseDistances(new[] { new[] { 0.0, 1.0 }, new[] { 1.0, 0.0 } }, 2.0);
Console.WriteLine("4. (0, 1) to (1, 0) on the unit circle:");
Console.WriteLine(string.Create(invariant,
    $"   geodesic (Eq. 13) {distances[0][1]:F4}, arc π/2 = {Math.PI / 2:F4}, straight line √2 = {Math.Sqrt(2):F4}"));

if (args.Length > 0)
{
    // the page's figure (a): every point of the unit curve ‖a‖_p = 1 in the quadrant, by angle, and both estimates
    using var csv = new StreamWriter(args[0]);
    csv.WriteLine("p,angle_degrees,eq4,newton");
    foreach (double p in new[] { 0.5, 1.0, 2.0, 4.0 })
        for (double degrees = 1; degrees <= 89; degrees += 0.5)
        {
            double theta = degrees * Math.PI / 180;
            double[] a = AgeMoea2Survival.ProjectOnManifold(new[] { Math.Cos(theta), Math.Sin(theta) }, p);
            csv.WriteLine(string.Create(invariant, $"{p},{degrees},{Eq4(a):R},{AgeMoea2Survival.FindZero(a, 2, 0.001):R}"));
        }
    Console.WriteLine($"curves: {args[0]}");
}

// a point of the unit circle at the angle given
static double[] OnCircle(double angle) => new[] { Math.Cos(angle), Math.Sin(angle) };

// Eq. 4 of the 2022 paper (Eq. 8 of the 2019 paper): the exponent for which the point's mean coordinate fits ‖a‖_p = 1
// at the bisector
static double Eq4(double[] a) => Math.Log(a.Length) / (Math.Log(a.Length) - Math.Log(a.Sum()));

// one Newton step on f(p) = log Σ a^p, whose derivative is Σ a^p log a / Σ a^p (the step pymoo and PlatEMO take); a
// coordinate of 0 or less is left out, as both do
static double NewtonStep(double[] a, double p)
{
    double sum = 0, slope = 0;
    foreach (double v in a.Where(v => v > 0))
    {
        sum += Math.Pow(v, p);
        slope += Math.Pow(v, p) * Math.Log(v);
    }
    return p - Math.Log(sum) / (slope / sum);
}

// one step as Eq. 9 prints it: the sign of the correction reversed and the factor Σ a^p missing
static double PrintedStep(double[] a, double p)
{
    double sum = 0, slope = 0;
    foreach (double v in a.Where(v => v > 0))
    {
        sum += Math.Pow(v, p);
        slope += Math.Pow(v, p) * Math.Log(v);
    }
    return p + Math.Log(sum) / slope;
}

// Newton from p0 = 1 with precision 0.001 and at most 100 iterations, stopping as pymoo does (the iterate within 0.001
// of 1: its past_value is never updated, a misspelt paste_value) or as PlatEMO does (two iterates within 0.001); the
// arithmetic is find_zero's, term for term, so the pymoo variant returns what AgeMoea2Survival.FindZero returns
static (double P, int Iterations) Newton(double[] a, bool untilNearOne)
{
    double x = 1, past = 1;
    for (int i = 1; i <= 100; i++)
    {
        double f = 0;
        foreach (double v in a) if (v > 0) f += Math.Pow(v, x);
        f = Math.Log(f);
        double numerator = 0, denominator = 0;
        foreach (double v in a)
            if (v > 0)
            {
                numerator += Math.Pow(v, x) * Math.Log(v);
                denominator += Math.Pow(v, x);
            }
        x -= f / (numerator / denominator);
        if (Math.Abs(x - past) <= 0.001) return (x, i);
        if (!untilNearOne) past = x;
    }
    return (x, 100);
}
