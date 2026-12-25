// Run once per configuration to compare seeded trials across builds. With --bench, use the same
// warm-up and measurement protocol as the other probes. The fingerprint is outside the timer.
using System.Diagnostics;
using System.Security.Cryptography;
using OptunaSharp;
using OptunaSharp.Distributions;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Error);
var cases = new (string Name, Func<BaseSampler> Make, int Trials, int Objectives)[]
{
    ("random", () => new RandomSampler(seed: 0), 5000, 1),
    ("random-wide", () => new RandomSampler(seed: 0), 2000, 1),
    ("random-mixed", () => new RandomSampler(seed: 0), 5000, 1),
    ("grid", () => new GridSampler(Grid(), seed: 0), 1001, 1),
    ("brute", () => new BruteForceSampler(seed: 0), 1001, 1),
    ("tpe", () => new TPESampler(seed: 0), 500, 1),
    ("tpe-mixed", () => new TPESampler(seed: 0), 500, 1),
    ("tpe-independent", () => new TPESampler(seed: 0, multivariate: false), 250, 1),
    ("motpe", () => new TPESampler(seed: 0), 300, 2),
    ("partial", () => new PartialFixedSampler(new Dictionary<string, object?> { ["x1"] = 0.5 },
        new TPESampler(seed: 0)), 200, 1),
    ("qmc", () => new QMCSampler(seed: 0), 3000, 1),
    ("sobol", () => new QMCSampler(scramble: true, seed: 0), 3000, 1),
    ("halton", () => new QMCSampler("halton", scramble: true, seed: 0), 3000, 1),
    ("cmaes", () => new CmaEsSampler(seed: 0), 3000, 1),
    ("cmaes-mixed", () => new CmaEsSampler(seed: 0), 1000, 1),
    ("cmaes-margin", () => new CmaEsSampler(seed: 0, withMargin: true), 500, 1),
    ("cmaes-sep", () => new CmaEsSampler(seed: 0, useSeparableCma: true), 1000, 1),
    ("lmcma", () => new LmCmaSampler(seed: 0), 1000, 1),
    ("vkd", () => new VkdCmaSampler(seed: 0), 1000, 1),
    ("de", () => new DifferentialEvolutionSampler(seed: 0), 1000, 1),
    ("pso", () => new PsoSampler(seed: 0), 1000, 1),
    ("snes", () => new SnesSampler(seed: 0), 1000, 1),
    ("xnes", () => new XnesSampler(seed: 0), 1000, 1),
    ("openaies", () => new OpenAiEsSampler(seed: 0), 1000, 1),
    ("janus", () => new JanusSampler(seed: 0), 1000, 1),
    ("janusde", () => new JanusDeSampler(seed: 0), 1000, 1),
    ("nsga2", () => new NSGAIISampler(seed: 0), 3000, 2),
    ("nsga2-wide", () => new NSGAIISampler(seed: 0), 2000, 2),
    ("nsga3", () => new NSGAIIISampler(seed: 0), 1500, 3),
    ("nsga3cpt", () => new NSGAIIICptSampler(seed: 0), 1000, 3),
    ("moead", () => new MoeaDSampler(seed: 0), 1000, 2),
    ("smsemoa", () => new SmsEmoaSampler(seed: 0), 1000, 2),
    ("agemoea2", () => new AgeMoea2Sampler(seed: 0), 1000, 3),
    ("agemoea2cpt", () => new AgeMoea2CptSampler(seed: 0), 1000, 3),
    ("rvea", () => new RveaSampler(seed: 0), 1000, 3),
    ("janusmoo", () => new JanusMooCmixSampler(seed: 0), 500, 2),
    ("janussms", () => new JanusSmsEmoaCmixSampler(seed: 0), 500, 2),
    ("janusage2", () => new JanusAgeMoea2CmixSampler(seed: 0), 500, 2),
    ("janusage2cpt", () => new JanusAgeMoea2CmixCptSampler(seed: 0), 500, 2),
    ("gp", () => new GPSampler(seed: 0), 40, 1),
    ("turbo", () => new TurboSampler(seed: 0), 30, 1),
    ("rembo", () => new RandomEmbeddingSampler(2, seed: 0), 30, 1),
    ("saasbo", () => new SaasboSampler(seed: 0, numWarmup: 16, numSamples: 32, numCandidates: 128), 16, 1),
};

// A second seed and workloads that stress reduction boundaries, chunked optimizer
// state, pruning, ties and conflicting objectives. Keep default fingerprints stable.
bool stress = args.Contains("--stress");
if (stress)
{
    cases =
    [
        ("tpe-8", () => new TPESampler(seed: 97, multivariate: true), 300, 1),
        ("tpe-wide", () => new TPESampler(seed: 97, multivariate: true, nEiCandidates: 23), 250, 1),
        ("tpe-mixed", () => new TPESampler(seed: 97, multivariate: true, group: true), 300, 1),
        ("motpe", () => new TPESampler(seed: 97), 250, 2),
        ("lmcma-wide", () => new LmCmaSampler(seed: 97, popsize: 11), 450, 1),
        ("lmcma-pruned", () => new LmCmaSampler(seed: 97, considerPrunedTrials: true, nVectors: 3), 300, 1),
        ("vkd-wide", () => new VkdCmaSampler(seed: 97), 300, 1),
        ("cmaes-mixed", () => new CmaEsSampler(seed: 97), 300, 1),
        ("de-wide", () => new DifferentialEvolutionSampler(seed: 97), 550, 1),
        ("pso-wide", () => new PsoSampler(seed: 97), 400, 1),
        ("snes-wide", () => new SnesSampler(seed: 97), 300, 1),
        ("xnes", () => new XnesSampler(seed: 97), 250, 1),
        ("openaies-wide", () => new OpenAiEsSampler(seed: 97), 300, 1),
        ("smsemoa-front", () => new SmsEmoaSampler(populationSize: 32, seed: 97), 300, 2),
        ("smsemoa-three", () => new SmsEmoaSampler(populationSize: 12, seed: 97), 200, 3),
    ];
}
bool measure = args.Contains("--bench");
string[] selected = args.Where(a => a != "--bench" && a != "--stress").ToArray();
foreach (string name in selected)
    if (!cases.Any(c => c.Name == name))
        throw new ArgumentException($"Unknown workload {name}.");

foreach (var (name, make, trials, objectives) in cases)
{
    if (selected.Length != 0 && !selected.Contains(name))
        continue;
    int dimensions = name.EndsWith("-wide") ? 40 : name == "tpe-8" ? 8 : 6;
    string[] names = Enumerable.Range(0, dimensions).Select(i => $"x{i}").ToArray();
    var directions = Enumerable.Repeat(StudyDirection.Minimize, objectives).ToArray();
    if (stress)
        directions[^1] = StudyDirection.Maximize;
    Func<Trial, double> objective = name switch
    {
        "grid" or "brute" => t => t.SuggestInt("a", 0, 9) + t.SuggestInt("b", 0, 9) + t.SuggestInt("c", 0, 9),
        "random-mixed" or "tpe-mixed" or "cmaes-mixed" => Mixed,
        _ => t =>
        {
            double sum = 0;
            foreach (string key in names)
            {
                double x = t.SuggestFloat(key, -10, 10) - 1;
                sum += x * x;
            }
            if (name == "lmcma-pruned" && t.Number % 5 == 2)
            {
                t.Report(sum + 10, 1);
                t.Report(sum, 4);
                throw new TrialPruned();
            }
            return sum;
        },
    };

    double[] Multi(Trial t)
    {
        double[] sums = new double[objectives];
        foreach (string key in names)
        {
            double x = t.SuggestFloat(key, -10, 10);
            for (int i = 0; i < objectives; i++)
                sums[i] += (x - 2 * i) * (x - 2 * i);
        }
        // Minimize and maximize the same value to keep the entire front nondominated.
        if (name == "smsemoa-front")
            sums[1] = sums[0];
        return sums;
    }

    BenchRun Run()
    {
        var study = Optuna.CreateStudy(sampler: make(), directions: directions);
        long before = GC.GetTotalAllocatedBytes(true);
        long start = Stopwatch.GetTimestamp();
        if (objectives == 1)
            study.Optimize(objective, nTrials: trials);
        else
            study.Optimize(Multi, nTrials: trials);
        double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
        long allocated = GC.GetTotalAllocatedBytes(true) - before;
        var history = study.GetTrials(deepcopy: false);
        return new BenchRun(seconds, Fingerprint(history, stress), $"trials={history.Count} opt_bytes={allocated}");
    }

    if (measure)
        Bench.Run(name, Run);
    else
    {
        var result = Run();
        Console.WriteLine($"{name} {result.Fingerprint} {result.Extra}");
    }
}

static Dictionary<string, IReadOnlyList<CategoricalChoice>> Grid() =>
    new[] { "a", "b", "c" }.ToDictionary(key => key,
        _ => (IReadOnlyList<CategoricalChoice>)Enumerable.Range(0, 10).Select(i => CategoricalChoice.From((long)i)).ToArray());

static double Mixed(Trial t) =>
    t.SuggestFloat("x", -5, 5) + t.SuggestFloat("log", 0.001, 1, log: true)
    + t.SuggestInt("a", 0, 10) + t.SuggestInt("b", 0, 10, step: 2)
    + (t.SuggestCategorical("c", new CategoricalChoice[] { "a", "b", "c" }).Value as string == "a" ? 1 : 0)
    + (t.SuggestCategorical("d", new CategoricalChoice[] { "q", "r", "s", "t" }).Value as string == "q" ? 1 : 0);

// BinaryWriter keeps IEEE-754 bits and prefixes strings with their byte length. Tag values so
// an integer, a float and a categorical string with the same printed value remain distinct.
static string Fingerprint(IReadOnlyList<FrozenTrial> trials, bool includeOptimizerState)
{
    using var bytes = new MemoryStream();
    using var writer = new BinaryWriter(bytes);
    foreach (FrozenTrial trial in trials)
    {
        writer.Write(trial.Number);
        writer.Write((int)trial.State);
        writer.Write(trial.Params.Count);
        foreach (var (key, value) in trial.Params)
        {
            writer.Write(key);
            switch (value)
            {
                case double d: writer.Write((byte)1); writer.Write(d); break;
                case long l: writer.Write((byte)2); writer.Write(l); break;
                case string s: writer.Write((byte)3); writer.Write(s); break;
                default: throw new InvalidOperationException($"Unexpected parameter {key}.");
            }
        }
        writer.Write(trial.Values!.Count);
        foreach (double value in trial.Values)
            writer.Write(value);
        if (includeOptimizerState)
        {
            foreach (var (key, value) in trial.SystemAttrs)
            {
                if (!key.Contains(":optimizer:", StringComparison.Ordinal)
                    && !key.EndsWith(":generation", StringComparison.Ordinal)
                    && !key.EndsWith(":index", StringComparison.Ordinal)
                    && !key.EndsWith(":candidate", StringComparison.Ordinal))
                    continue;
                writer.Write(key);
                if (value is string text)
                    writer.Write(text);
                else
                    writer.Write(Convert.ToInt64(value));
            }
            writer.Write(string.Empty);
        }
    }
    return Convert.ToHexString(SHA256.HashData(bytes.GetBuffer().AsSpan(0, (int)bytes.Length)));
}
