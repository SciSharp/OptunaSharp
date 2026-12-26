using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using NumSharp;                     // KeyError
using OptunaSharp.Collections;
using OptunaSharp.Internal;         // PyJsonUtf8
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     A fleet of workers on a Redis server that fails over again and again to replicas that are behind, in thousands of orders of events
///     (<see cref="Simulation" />). It needs no server, runs in simulated time, and a failure names its seed, with which the same run can be watched
///     again and again:
///     <c>OPTUNASHARP_SIMULATION_FIRST=1234 OPTUNASHARP_SIMULATION_RUNS=1</c>; more runs than usual with <c>OPTUNASHARP_SIMULATION_RUNS=20000</c>.
/// </summary>
[TestClass]
[DoNotParallelize] // the log is silenced meanwhile, which other tests listen to
public class RedisSimulationTests
{
    private static int Setting(string name, int otherwise)
        => int.TryParse(Environment.GetEnvironmentVariable("OPTUNASHARP_SIMULATION_" + name), NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : otherwise;

    /// <summary>
    ///     Every result that a worker was told is stored is there in the end: once, under the parameters it belongs to, for every worker. That holds
    ///     while the server restarts, forgets the last commands or everything, loses answers, and while workers die, come later and take their time.
    /// </summary>
    /// <param name="cluster">Whether the server is a cluster, with a prefix that keeps the journal on one node.</param>
    /// <param name="repeats">Whether the client library sends a command again by itself when the answer is lost.</param>
    [TestMethod]
    [DataRow(false, false)]
    [DataRow(false, true)]
    [DataRow(true, false)]
    public void AFleet_KeepsEveryResult_InWhateverOrderThingsHappen(bool cluster, bool repeats)
    {
        int first = Setting("FIRST", 0), runs = Setting("RUNS", 100);
        var failures = new ConcurrentQueue<(int Seed, string What)>();
        var totals = new ConcurrentBag<Fleet>();
        int verbosity = OptunaLogging.GetVerbosity();
        // Every loss is a warning, and there are thousands. One run alone shows its log.
        if (runs > 1)
            OptunaLogging.SetVerbosity(LogLevel.Critical);
        try
        {
            Parallel.For(first, first + runs, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount / 2) }, seed =>
            {
                if (failures.Count > 20)
                    return;
                var fleet = new Fleet(seed, cluster, repeats, runs == 1 ? Console.WriteLine : null);
                try
                {
                    fleet.Run();
                    totals.Add(fleet);
                }
                catch (Exception e)
                {
                    failures.Enqueue((seed, e.Message));
                }
            });
        }
        finally
        {
            OptunaLogging.SetVerbosity(verbosity);
        }
        Console.WriteLine($"{totals.Count} runs: {totals.Sum(f => f.Failovers)} failovers, {totals.Sum(f => f.Repairs)} times a worker went over to another " +
            $"history, {totals.Sum(f => f.Told)} results told, {totals.Sum(f => f.Orphans)} trials left running, " +
            $"{totals.Sum(f => f.Time.TotalHours):F0} simulated hours");
        foreach (var (seed, what) in failures.OrderBy(f => f.Seed))
            Console.WriteLine($"seed {seed}: {what}");
        failures.Should().BeEmpty("the output lists them");
    }

    /// <summary>One run of the simulation.</summary>
    /// <param name="seed">The run.</param>
    /// <param name="cluster">Whether the server is a cluster.</param>
    /// <param name="repeats">Whether the client library repeats commands.</param>
    /// <param name="trace">Gets a line for every command, to watch one run; null for none.</param>
    private sealed class Fleet(int seed, bool cluster, bool repeats, Action<string>? trace)
    {
        private readonly string _prefix = cluster ? "{p}" : "p";
        private readonly Simulation _simulation = new(seed) { Trace = trace };
        private readonly Dictionary<(double X, double Y), string> _told = new(); // the result and who was told
        private readonly HashSet<string> _dead = new();
        private readonly List<(string Worker, double X)> _enqueued = new();
        private readonly Dictionary<string, int> _attrs = new();
        private readonly Dictionary<string, List<double>> _own = new(); // the results in a study of the worker's own, since it was created last
        private readonly List<(string Worker, Study Study)> _workers = new();
        private readonly List<string> _wrongSnapshots = new();
        private SimulatedRedis _server = null!;
        private bool _calm;

        // The conditions of this run. Production gives a fleet four seconds to put lost records back, and servers do not fail over every minute.
        // Shorter and denser times make the workers get in each other's way much more often, which is what these runs are for.
        private double _quiet; // how long nothing new is written after a loss, in seconds
        private double _pause; // the longest pause within an objective
        private int _latecomers; // every how many failovers a new worker starts, which knows nothing of what was lost

        /// <summary>How often the server was replaced.</summary>
        public int Failovers => _server.Failovers.Sum();

        /// <summary>How many results the workers were told are stored.</summary>
        public int Told => _told.Count;

        /// <summary>How many trials nobody finished.</summary>
        public int Orphans { get; private set; }

        /// <summary>How often the workers had to compare histories, because the lost records could not simply be put back.</summary>
        public int Repairs { get; private set; }

        /// <summary>The simulated time.</summary>
        public TimeSpan Time => _simulation.Time;

        /// <summary>Runs it and checks the outcome.</summary>
        /// <exception cref="InvalidOperationException">Something is wrong in the end; the message says what.</exception>
        public void Run()
        {
            _server = new SimulatedRedis(_simulation, cluster ? 3 : 1);
            Random random = _simulation.Random;
            _quiet = random.Next(4) switch { 0 => 4, 1 => 1, 2 => 0.25, _ => 0.05 };
            _pause = _quiet * (random.Next(3) switch { 0 => 2, 1 => 8, _ => 50 });
            _latecomers = random.Next(3) switch { 0 => 1, 1 => 2, _ => 6 };
            _server.SnapshotStored = CheckSnapshot;
            Optuna.CreateStudy(studyName: "s", storage: Open(out _, Interval()));
            int workers = _simulation.Random.Next(2, 6);
            for (int i = 0; i < workers; i++)
                StartWorker("worker " + i);
            _simulation.Start("the failures", Fail);
            _simulation.Run();
            Check(_wrongSnapshots.Count == 0, string.Join("\n", _wrongSnapshots.Take(1)));
            Check(_simulation.Errors.Count == 0, string.Join("\n", _simulation.Errors));
            CheckOutcome();
        }

        /// <summary>
        ///     A snapshot stands for the records it was taken from: whoever starts from it must get what reading all of them gives. A worker whose view
        ///     is wrong would hand its mistake on to every worker that comes later.
        /// </summary>
        /// <param name="snapshot">The snapshot.</param>
        /// <param name="next">The number of the first record after it.</param>
        private void CheckSnapshot(byte[] snapshot, long next)
        {
            JournalStorageReplayResult saved = JournalStorageReplayResult.TryDeserialize(snapshot)!;
            var read = new JournalStorageReplayResult("nobody");
            read.ApplyLogs(Enumerable.Range(0, (int)next)
                .Select(number => (OrderedDict<string, object?>)PyJsonUtf8.Loads(_server.Get(RedisJournalProtocol.LogKey(_prefix, number))!)!));
            List<FrozenTrial> given = saved.GetAllStudies().SelectMany(s => saved.GetAllTrials(s.StudyId, null)).ToList();
            List<FrozenTrial> right = read.GetAllStudies().SelectMany(s => read.GetAllTrials(s.StudyId, null)).ToList();
            if (saved.LogNumberRead != next || !given.SequenceEqual(right))
                _wrongSnapshots.Add($"{_simulation.Actor} at {_simulation.Time} saves a snapshot of {given.Count} trials after {saved.LogNumberRead} records, " +
                    $"where the journal's {next} give {right.Count}; first difference at {given.Zip(right).TakeWhile(pair => pair.First.Equals(pair.Second)).Count()}");
        }

        private int Interval() => _simulation.Random.Next(3) switch { 0 => 100_000, 1 => 5, _ => 23 };

        private JournalStorage Open(out SimulatedCommands commands, int interval)
            => new(new SimulatedBackend(
                commands = new SimulatedCommands(_simulation, _server, repeats), _simulation, _prefix, cluster, TimeSpan.FromSeconds(_quiet)), interval)
            {
                UtcNow = _simulation.UtcNow,
            };

        /// <summary>A number that is small most often, and now and then large.</summary>
        /// <param name="least">The smallest.</param>
        /// <param name="most">The largest.</param>
        /// <returns>The number.</returns>
        private double Some(double least, double most) => least * Math.Pow(most / least, _simulation.Random.NextDouble());

        private TimeSpan SomeSeconds(double shortest, double longest) => TimeSpan.FromSeconds(Some(shortest, longest));

        /// <summary>Takes the server away again and again, for a while.</summary>
        private void Fail()
        {
            for (int left = _simulation.Random.Next(1, 12); left > 0; left--)
            {
                // Not faster than this: a storage that meets another history five times in a row takes it for two servers behind one address.
                _simulation.Pass(SomeSeconds(_quiet * 0.5, _quiet * 8));
                int node = _simulation.Random.Next(_server.Nodes);
                int lost = _simulation.Random.Next(25) == 0 ? _server.Written(node) : (int)Some(1, 120);
                _simulation.Trace?.Invoke($"--- node {node} fails over and loses {lost} commands");
                _server.FailOver(node, lost, _simulation.Random.Next(2) == 0 ? TimeSpan.Zero : SomeSeconds(0.05, 30));
                if (_simulation.Random.Next(_latecomers) == 0)
                    StartWorker("latecomer " + left);
            }
            _calm = true;
        }

        private void StartWorker(string name) => _simulation.Start(name, () =>
        {
            Random random = _simulation.Random;
            Study? study = null;
            SimulatedCommands? connection = null;
            // Workers that are deployed as copies of one program all begin like this, and one of them may meet a server that has just lost the study.
            bool creates = random.Next(2) == 0;
            for (int attempts = 0; study is null; attempts++)
            {
                if (attempts == 600)
                    return; // the server is empty, and nobody is left who could put the study back
                try
                {
                    JournalStorage storage = Open(out connection, Interval());
                    var sampler = new RandomSampler(random.Next());
                    study = creates
                        ? Optuna.CreateStudy(storage: storage, studyName: "s", loadIfExists: true, sampler: sampler)
                        : Optuna.LoadStudy("s", storage, sampler);
                }
                catch (Exception e) when (e is ConnectionLost or KeyError)
                {
                    _simulation.Pass(TimeSpan.FromSeconds(1)); // opening does not wait, so whoever starts workers tries again
                }
            }
            if (random.Next(3) == 0)
                connection!.LostAnswers = random.Next(20, 200);
            if (random.Next(8) == 0)
            {
                connection!.DiesAfter = random.Next(1, 400);
                _dead.Add(name);
            }
            else
            {
                _workers.Add((name, study));
            }

            // Every worker does something after the last loss; until then nobody could notice it.
            for (bool last = false; !last;)
            {
                last = _calm;
                if (random.Next(8) == 0)
                {
                    double x = Math.Round(random.NextDouble(), 9);
                    study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = x }, userAttrs: new OrderedDict<string, object?> { ["by"] = name });
                    _enqueued.Add((name, x));
                }
                if (random.Next(8) == 0)
                {
                    int count = _attrs.GetValueOrDefault(name) + 1;
                    study.SetUserAttr(name, count);
                    _attrs[name] = count;
                }
                if (random.Next(12) == 0)
                    StartOver(name, study.Storage);
                var trial = study.Ask();
                double a = trial.SuggestFloat("x", -10, 10);
                trial.SetUserAttr("worker", name);
                if (random.Next(3) > 0)
                    _simulation.Pass(SomeSeconds(_pause / 20, _pause));
                trial.Report(a, 0);
                double b = trial.SuggestFloat("y", -10, 10);
                trial.SetUserAttr("product", a * b);
                study.Tell(trial, a * a + b);
                Check(_told.TryAdd((a, b), name), "two trials have the same parameters");
            }
        });

        /// <summary>Deletes the worker's own study and begins it again under the same name, as scripts do that always start from nothing.</summary>
        /// <param name="name">The worker, and the name of its study.</param>
        /// <param name="storage">Its storage.</param>
        private void StartOver(string name, BaseStorage storage)
        {
            if (_own.Remove(name))
                Optuna.DeleteStudy(name, storage);
            Study own = Optuna.CreateStudy(storage: storage, studyName: name, sampler: new RandomSampler(_simulation.Random.Next()));
            _own[name] = new List<double>();
            for (int left = _simulation.Random.Next(4); left > 0; left--)
            {
                var trial = own.Ask();
                double x = trial.SuggestFloat("x", -10, 10);
                own.Tell(trial, x);
                _own[name].Add(x);
            }
        }

        private void CheckOutcome()
        {
            _simulation.Pass(TimeSpan.FromMinutes(1)); // the last failover may still be going on, and opening a storage does not wait
            if (_workers.Count == 0)
                return; // all have been killed, and nobody was left to remember what the server forgot
            List<FrozenTrial> trials = Optuna.LoadStudy("s", Open(out _, 100_000)).Trials;
            for (int i = 0; i < trials.Count; i++)
                Check(trials[i].Number == i, $"the trial at {i} has the number {trials[i].Number}");

            var stored = new Dictionary<(double, double), FrozenTrial>();
            foreach (FrozenTrial trial in trials)
            {
                if (trial.State != TrialState.Complete)
                {
                    Check(trial.State is TrialState.Running or TrialState.Waiting, $"trial {trial.Number} is {trial.State}");
                    Orphans += trial.State == TrialState.Running ? 1 : 0;
                    continue;
                }
                Check(trial.Params.Count == 2, $"trial {trial.Number} has {trial.Params.Count} parameters");
                double x = (double)trial.Params["x"]!, y = (double)trial.Params["y"]!;
                Check(trial.Value == x * x + y && (double)trial.UserAttrs["product"]! == x * y && trial.IntermediateValues[0] == x,
                    $"trial {trial.Number} has another trial's values");
                Check(stored.TryAdd((x, y), trial), $"trial {trial.Number} is there twice, also as {stored.GetValueOrDefault((x, y))?.Number}");
                string worker = (string)trial.UserAttrs["worker"]!;
                Check(_told.GetValueOrDefault((x, y)) is { } told ? told == worker : _dead.Contains(worker),
                    $"trial {trial.Number} of {worker} is complete, and nobody knows of it");
            }
            // What a worker was told last and the server lost right after is gone when the worker dies before anybody has read it.
            foreach (var (result, worker) in _told)
                Check(stored.ContainsKey(result) || _dead.Contains(worker), $"a result of {worker} is lost: {result}");
            foreach (var (worker, x) in _enqueued)
            {
                List<FrozenTrial> made = trials.Where(t => t.SystemAttrs.TryGetValue("fixed_params", out object? given)
                    && (double)((OrderedDict<string, object?>)given!)["x"]! == x).ToList();
                Check(made.Count > 0 || _dead.Contains(worker), $"a trial that {worker} has enqueued is lost: {x}");
                // Taken by two workers after a loss it is there twice. But one that is taken gets done, unless its worker has died.
                Check(made.Count == 0 || made.Any(t => t.State != TrialState.Running) || _dead.Count > 0,
                    $"trial {made.FirstOrDefault()?.Number}, which {worker} has enqueued, was taken by nobody");
            }
            // Each worker can leave one trial behind at a loss, as at its death: one whose creation was put back by others while it made a new one.
            Check(Orphans <= _dead.Count + 2 * Failovers, $"{Orphans} trials are left running after {Failovers} failovers");

            // All see the same.
            foreach (var (worker, study) in _workers)
            {
                Repairs += ((JournalStorage)study.Storage).Repairs;
                List<FrozenTrial> own = study.Trials;
                Check(own.Count == trials.Count && own.Zip(trials).All(pair => pair.First.Equals(pair.Second)), $"{worker} sees other trials than a new one");
                if (_attrs.TryGetValue(worker, out int count))
                    Check(Convert.ToInt32(study.UserAttrs[worker], CultureInfo.InvariantCulture) == count,
                        $"{worker} has set its attribute to {count}, and it is {study.UserAttrs[worker]}");
                if (_own.TryGetValue(worker, out List<double>? results))
                {
                    Check(study.Storage.GetAllStudies().Any(s => s.StudyName == worker), $"{worker}'s own study is gone");
                    List<double> kept = Optuna.LoadStudy(worker, study.Storage).Trials.Where(t => t.State == TrialState.Complete).Select(t => t.Value!.Value).ToList();
                    Check(kept.Order().SequenceEqual(results.Order()), $"{worker}'s own study has {kept.Count} results, and it was told {results.Count}");
                }
            }
        }

        private static void Check(bool condition, string otherwise)
        {
            if (!condition)
                throw new InvalidOperationException(otherwise);
        }
    }
}
