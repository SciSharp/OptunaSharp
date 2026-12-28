using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using OptunaSharp.Internal;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storage;

/// <summary>A command that did not reach the simulated server, or whose answer did not come back.</summary>
/// <param name="message">What happened.</param>
internal sealed class ConnectionLost(string message) : Exception(message);

/// <summary>Ends a simulated worker at once, as a killed process ends: every further command throws it again.</summary>
internal sealed class WorkerDied() : Exception("this worker has been killed");

/// <summary>
///     Several workers of which only one runs at a time, and a clock of their own. Whenever a worker sends a command, gets an answer or makes a
///     pause, the simulation decides by a seeded random number who goes on. So one seed always gives the same run, whatever the machine is
///     doing, and many seeds try many orders of events, minutes of waiting included, in a few milliseconds each.
/// </summary>
/// <param name="seed">The run.</param>
internal sealed class Simulation(int seed) : WaitClock
{
    // No run needs as long as this. One that does has workers who wait for each other, or for something that never comes.
    private static readonly long _limit = 6 * 3600 * Stopwatch.Frequency;

    [ThreadStatic] private static Worker? _current;

    private readonly List<Worker> _workers = new();
    private readonly List<string> _errors = new();
    private readonly ManualResetEventSlim _over = new();
    private long _now = Stopwatch.Frequency; // above 0, which the code under test takes for "never"
    private long _turns;

    /// <summary>The run's random numbers. Only the worker whose turn it is may use them.</summary>
    public Random Random { get; } = new(seed);

    /// <inheritdoc />
    public override long Now => _now;

    /// <summary>The time since the beginning.</summary>
    public TimeSpan Time => Stopwatch.GetElapsedTime(Stopwatch.Frequency, _now);

    /// <summary>
    ///     The steps in which the time of day goes on; zero for microseconds. On Windows, Python before 3.13 has a clock with steps of 15.6 ms, by which
    ///     the trials of two workers often start at the same time.
    /// </summary>
    public TimeSpan ClockStep { get; set; }

    /// <summary>
    ///     The time of day for the trials. Commands happen at whole milliseconds here, so several workers do something at the same time all the time;
    ///     only one in a thousand of those pairs gets the same microsecond, which is still far more than in life.
    /// </summary>
    /// <returns>The time.</returns>
    public DateTime UtcNow() => new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc)
        + (ClockStep > TimeSpan.Zero ? ClockStep * Math.Floor(Time / ClockStep) : Time + TimeSpan.FromMicroseconds(Random.Next(1000)));

    /// <summary>What went wrong in the workers, with their names.</summary>
    public IReadOnlyList<string> Errors => _errors;

    /// <summary>Gets a line for everything that happens, for a look at one run; null for silence.</summary>
    public Action<string>? Trace { get; init; }

    /// <summary>Who is running now.</summary>
    public string Actor => _current?.Name ?? "the test";

    /// <inheritdoc />
    public override double Chance() => Random.NextDouble();

    /// <inheritdoc />
    public override bool Sleep(TimeSpan length)
    {
        Pass(length);
        return true;
    }

    /// <summary>Adds a worker. It begins when it is its turn; also while others are running.</summary>
    /// <param name="name">Its name for the errors.</param>
    /// <param name="work">What it does.</param>
    public void Start(string name, Action work)
    {
        var worker = new Worker { Name = name, Wakes = _now };
        _workers.Add(worker);
        new Thread(() =>
        {
            _current = worker;
            worker.Turn.WaitOne();
            try
            {
                work();
            }
            catch (WorkerDied)
            {
            }
            catch (Exception e)
            {
                _errors.Add($"{name} at {Time}: {e}");
            }
            worker.Ended = true;
            if (Next() is { } next)
                next.Turn.Set();
            else
                _over.Set();
        }, maxStackSize: 1024 * 1024) { IsBackground = true, Name = name }.Start();
    }

    /// <summary>Lets the workers run until all have ended.</summary>
    /// <exception cref="TimeoutException">Nobody has had a turn for half a minute of real time: a worker waits for something outside the simulation.</exception>
    public void Run()
    {
        Next()!.Turn.Set();
        // A large fleet takes long on a busy machine, so the time of the whole run says nothing.
        for (long turns = -1; !_over.Wait(TimeSpan.FromSeconds(30)); turns = Volatile.Read(ref _turns))
            if (turns == Volatile.Read(ref _turns))
                throw new TimeoutException($"The simulation stands still at {Time}.");
    }

    /// <summary>Lets some time pass, in which others go on.</summary>
    /// <param name="length">The time.</param>
    /// <exception cref="TimeoutException">The run has taken more simulated time than any run needs.</exception>
    public void Pass(TimeSpan length)
    {
        long until = _now + (long)(length.TotalSeconds * Stopwatch.Frequency);
        if (until > _limit)
            throw new TimeoutException("this worker has not come to an end in six simulated hours");
        if (_current is not { } me)
        {
            _now = until; // the test itself, before and after the workers
            return;
        }
        me.Wakes = until;
        Worker next = Next()!;
        if (next == me)
            return;
        next.Turn.Set();
        me.Turn.WaitOne();
    }

    /// <summary>Picks who goes on: any worker whose pause is over. When all pause, the clock goes on to the end of the first pause.</summary>
    /// <returns>The worker; null when all have ended.</returns>
    private Worker? Next()
    {
        _turns++;
        List<Worker> alive = _workers.Where(worker => !worker.Ended).ToList();
        if (alive.Count == 0)
            return null;
        _now = Math.Max(_now, alive.Min(worker => worker.Wakes));
        List<Worker> ready = alive.Where(worker => worker.Wakes <= _now).ToList();
        return ready[Random.Next(ready.Count)];
    }

    /// <summary>One worker.</summary>
    private sealed class Worker
    {
        /// <summary>What the errors call it.</summary>
        public required string Name { get; init; }

        /// <summary>Lets it go on. Not one of the slim kinds: they would keep a processor busy for a while at each of the many thousand turns.</summary>
        public readonly AutoResetEvent Turn = new(false);

        /// <summary>When its present pause ends.</summary>
        public long Wakes;

        /// <summary>Whether it is through.</summary>
        public bool Ended;
    }
}

/// <summary>
///     A Redis server in memory, or a cluster of three, whose replicas are behind. It knows the commands and scripts of the journal and remembers
///     what every command replaced, so that a failover can take it back to where the replica was: counter, records, snapshot and all.
/// </summary>
/// <param name="simulation">The clock and the random numbers.</param>
/// <param name="nodes">1 for a single server, more for a cluster in which every key belongs to one of them.</param>
internal sealed class SimulatedRedis(Simulation simulation, int nodes = 1)
{
    private readonly Dictionary<string, (byte[] Value, long Expires)> _keys = new();
    private readonly List<List<(string Key, (byte[] Value, long Expires)? Before)>>[] _undo =
        Enumerable.Range(0, nodes).Select(_ => new List<List<(string, (byte[], long)?)>>()).ToArray();
    private readonly long[] _awayUntil = new long[nodes];
    private readonly List<(string Key, (byte[] Value, long Expires)? Before)>?[] _open = new List<(string, (byte[], long)?)>?[nodes];

    /// <summary>How often each node has been replaced.</summary>
    public int[] Failovers { get; } = new int[nodes];

    /// <summary>How many connections were lost, for a client library that counts them.</summary>
    public int Disruptions => Failovers.Sum();

    /// <summary>Runs whenever a snapshot has been stored that was compared with the journal; gets it and the number of the first record after it.</summary>
    public Action<byte[], long>? SnapshotStored { get; set; }

    /// <summary>How many commands the node could lose now.</summary>
    /// <param name="node">The node.</param>
    /// <returns>The commands that have written something and were not lost yet.</returns>
    public int Written(int node) => _undo[node].Count;

    /// <summary>The number of nodes.</summary>
    public int Nodes => nodes;

    /// <summary>
    ///     A replica takes over that has not received the last commands.
    /// </summary>
    /// <param name="node">The node.</param>
    /// <param name="commands">How many commands that had written something are lost.</param>
    /// <param name="away">How long the node does not answer meanwhile.</param>
    public void FailOver(int node, int commands, TimeSpan away)
    {
        for (; commands > 0 && _undo[node].Count > 0; commands--)
        {
            List<(string Key, (byte[] Value, long Expires)? Before)> command = _undo[node][^1];
            _undo[node].RemoveAt(_undo[node].Count - 1);
            for (int i = command.Count - 1; i >= 0; i--)
            {
                if (command[i].Before is { } before)
                    _keys[command[i].Key] = before;
                else
                    _keys.Remove(command[i].Key);
            }
        }
        Failovers[node]++;
        _awayUntil[node] = simulation.Now + (long)(away.TotalSeconds * Stopwatch.Frequency);
    }

    /// <summary>The node that has a key.</summary>
    /// <param name="key">The key; what stands in its first braces decides, as in a real cluster.</param>
    /// <returns>The node's number.</returns>
    public int NodeOf(string key)
    {
        if (nodes == 1)
            return 0;
        Match tag = Regex.Match(key, @"\{([^}]+)\}");
        int sum = 0;
        foreach (char c in tag.Success ? tag.Groups[1].Value : key)
            sum = sum * 31 + c;
        return (int)((uint)sum % (uint)nodes);
    }

    /// <summary>Whether a node answers now.</summary>
    /// <param name="node">The node.</param>
    /// <returns><c>false</c> during its failover.</returns>
    public bool Answers(int node) => simulation.Now >= _awayUntil[node];

    /// <summary>Carries out one command in one step.</summary>
    /// <typeparam name="T">Its result.</typeparam>
    /// <param name="node">The node that gets it.</param>
    /// <param name="command">The command.</param>
    /// <returns>The result.</returns>
    public T Do<T>(int node, Func<T> command)
    {
        _open[node] = new List<(string, (byte[], long)?)>();
        try
        {
            return command();
        }
        finally
        {
            if (_open[node]!.Count > 0)
                _undo[node].Add(_open[node]!);
            _open[node] = null;
        }
    }

    /// <summary><c>GET</c>.</summary>
    /// <param name="key">The key.</param>
    /// <returns>The value, or null.</returns>
    public byte[]? Get(string key) => _keys.TryGetValue(key, out var found) && found.Expires > simulation.Now ? found.Value : null;

    /// <summary><c>SET</c>, for a command that <see cref="Do{T}" /> carries out.</summary>
    /// <param name="key">The key.</param>
    /// <param name="value">The value.</param>
    /// <param name="lifetime">Its lifetime; null for ever.</param>
    public void Set(string key, byte[] value, TimeSpan? lifetime = null)
    {
        Note(key);
        _keys[key] = (value, lifetime is { } time ? simulation.Now + (long)(time.TotalSeconds * Stopwatch.Frequency) : long.MaxValue);
    }

    /// <summary><c>APPEND</c>, for a command that <see cref="Do{T}" /> carries out.</summary>
    /// <param name="key">The key.</param>
    /// <param name="value">What to add.</param>
    /// <returns>The length of the whole value.</returns>
    public long Append(string key, byte[] value)
    {
        Note(key);
        byte[] whole = [.. Get(key) ?? [], .. value];
        _keys[key] = (whole, Get(key) is null ? long.MaxValue : _keys[key].Expires);
        return whole.Length;
    }

    private void Note(string key) => _open[NodeOf(key)]!.Add((key, _keys.TryGetValue(key, out var before) ? before : null));

    /// <summary>The journal's scripts, in C#. That the real ones do the same is what the tests on real servers are for.</summary>
    /// <param name="script">The script's text.</param>
    /// <param name="args">Its arguments.</param>
    /// <returns>Its reply.</returns>
    /// <exception cref="NotSupportedException">The script is not the journal's.</exception>
    public byte[][] Evaluate(string script, byte[][] args)
    {
        switch (script)
        {
            case RedisJournalProtocol.AppendLogScript:
            {
                if (CheckHistory(args, out long last, out _) is { } refused)
                    return refused;
                long first = Number(args[1]);
                string how = Text(args[3]);
                if (how == "exact" && last != Number(args[4]))
                    return Reply("moved", last);
                if (how == "again")
                    for (long i = first; i <= last; i++)
                        if (Get(Log(args, i)) is { } there && (there.AsSpan().SequenceEqual(args[5])
                            || (args[4].Length > 0 && there.AsSpan().IndexOf(args[4]) >= 0 && there.AsSpan().IndexOf("-repair"u8) >= 0)))
                            return Reply("ok", i + args.Length - 6);
                string counter = Text(args[0]) + ":log_number";
                if (Get(counter) is null)
                    Set(counter, Bytes("-1"));
                for (int i = 5; i < args.Length; i++)
                {
                    last = Number(Get(counter)!) + 1;
                    Set(counter, Bytes(last));
                    Set(Log(args, last), args[i]);
                }
                return Reply("ok", last);
            }
            case RedisJournalProtocol.ReadLogsScript:
            {
                if (CheckHistory(args, out long last, out bool raised) is { } refused)
                    return refused;
                if (args[4].Length > 0)
                    last = Math.Min(last, Number(args[4]));
                List<byte[]> reply = [Bytes("ok"), Bytes(last), Bytes(raised ? "1" : "")];
                long size = 0;
                for (long i = Number(args[1]), most = i + Number(args[3]) - 1; i <= Math.Min(last, most) && size < Number(args[5]); i++)
                {
                    if (Get(Log(args, i)) is not { } record)
                    {
                        reply[0] = Bytes("hole");
                        break;
                    }
                    reply.Add(record);
                    size += record.Length;
                }
                return reply.ToArray();
            }
            case RedisJournalProtocol.SaveSnapshotScript:
            {
                if (CheckHistory(args, out _, out _) is { } refused)
                    return refused;
                if (args[4].Length == 0 || Get(Text(args[4]))?.Length == Number(args[5]))
                    Set(Text(args[3]) + ":mark", Bytes(Text(args[1]) + " " + Text(args[2])));
                byte[][] stored = PutSnapshot(args);
                if (stored.Length == 1 && Text(stored[0]) == "ok")
                    SnapshotStored?.Invoke(Get(Text(args[3]))!, Number(args[1]));
                return stored;
            }
            case RedisJournalProtocol.SwapSnapshotScript:
                return PutSnapshot(args);
            case RedisJournalProtocol.EmptyKeyScript:
                Set(Text(args[0]), [], TimeSpan.FromMilliseconds(Number(args[1])));
                return Reply("ok");
            case RedisJournalProtocol.TakeTurnScript:
            {
                byte[]? holder = Get(Text(args[0]));
                if (holder is not null)
                    return Reply(holder.AsSpan().SequenceEqual(args[1]) ? "ok" : "wait");
                Set(Text(args[0]), args[1], TimeSpan.FromMilliseconds(Number(args[2])));
                return Reply("ok");
            }
            case RedisJournalProtocol.EndTurnScript:
                if (Get(Text(args[0])) is { } mine && mine.AsSpan().SequenceEqual(args[1]))
                    Set(Text(args[0]), [], TimeSpan.Zero);
                return Reply("ok");
            case RedisJournalProtocol.MemoryInfoScript:
                return [Bytes("maxmemory:0\r\nmaxmemory_policy:noeviction\r\n")];
            case RedisJournalProtocol.AllocateScript:
            {
                if (Get(Text(args[1])) is { } receipt)
                    return [receipt];
                string countKey = Text(args[0]);
                byte[] allocated = Bytes(Number(Get(countKey)!) + 1);
                Set(countKey, allocated);
                Set(Text(args[1]), allocated, TimeSpan.FromMilliseconds(Number(args[2])));
                return [allocated];
            }
            case RedisJournalProtocol.RaiseCounterScript:
                if (Get(Text(args[0])) is not { } there2 || Number(there2) < Number(args[1]))
                    Set(Text(args[0]), args[1]);
                return Reply("ok");
            default:
                throw new NotSupportedException("The simulated server does not know this script: " + script);
        }
    }

    private byte[][] PutSnapshot(byte[][] args)
    {
        if (args[4].Length == 0)
        {
            Set(Text(args[3]), args[5]);
            return Reply("ok");
        }
        if (Get(Text(args[4])) is not { } parts || parts.Length != Number(args[5]))
            return Reply("incomplete");
        Set(Text(args[3]), parts);
        Note(Text(args[4]));
        _keys.Remove(Text(args[4]));
        return Reply("ok");
    }

    private byte[][]? CheckHistory(byte[][] args, out long last, out bool raised)
    {
        string counter = Text(args[0]) + ":log_number";
        long first = Number(args[1]);
        last = Get(counter) is { } value ? Number(value) : -1;
        raised = false;
        if (first > 0)
        {
            string[] mark = args[2].Length == 0 ? [] : Text(args[2]).Split(':');
            using var row = new MemoryStream();
            for (long i = first - (mark.Length == 0 ? 1 : long.Parse(mark[0], CultureInfo.InvariantCulture)); i < first; i++)
            {
                if (Get(Log(args, i)) is not { } record)
                    return Reply("rewound", last);
                if (record.Length > 1024)
                    record = [.. record.AsSpan(0, 1024), .. record.AsSpan(record.Length - 64)];
                row.Write(record);
            }
            if (mark.Length > 0 && Convert.ToHexString(SHA1.HashData(row.ToArray())).ToLowerInvariant() != mark[1])
                return Reply("rewound", last);
        }
        if (last >= first - 1 && last >= 0)
            return null;
        long found = first - 1;
        while (Get(Log(args, found + 1)) is not null)
            found++;
        for (long i = found + 2; i <= found + 1000; i++)
            if (Get(Log(args, i)) is not null)
                return Reply("torn", found + 1);
        if (found > last)
        {
            Set(counter, Bytes(found));
            (last, raised) = (found, true);
        }
        return null;
    }

    private static string Log(byte[][] args, long number) => string.Create(CultureInfo.InvariantCulture, $"{Text(args[0])}:log:{number}");

    private static byte[][] Reply(string word, long? number = null) => number is null ? [Bytes(word)] : [Bytes(word), Bytes(number.Value)];

    private static string Text(byte[] bytes) => Encoding.UTF8.GetString(bytes);

    private static long Number(byte[] bytes) => long.Parse(Text(bytes), CultureInfo.InvariantCulture);

    private static byte[] Bytes(string text) => Encoding.UTF8.GetBytes(text);

    private static byte[] Bytes(long number) => Bytes(number.ToString(CultureInfo.InvariantCulture));
}

/// <summary>One worker's connection to the simulated server: commands take their time, and what fails on a real line can fail here.</summary>
/// <param name="simulation">The simulation.</param>
/// <param name="server">The server.</param>
/// <param name="repeats">
///     Whether the client library repeats a command by itself when its answer is lost, as ServiceStack.Redis does, instead of telling.
/// </param>
internal sealed class SimulatedCommands(Simulation simulation, SimulatedRedis server, bool repeats) : IRedisCommands
{
    /// <summary>One in how many commands loses its answer although the server has carried it out; 0 for none.</summary>
    public int LostAnswers { get; set; }

    /// <summary>After how many more commands the worker is killed; negative for never.</summary>
    public int DiesAfter { get; set; } = -1;

    public string Address => "the simulation";

    public bool RepeatsCommands => repeats;

    public int Disruptions => server.Disruptions;

    public byte[][] Evaluate(string script, string? route, params byte[][] args)
        => Send(server.NodeOf(route ?? Encoding.UTF8.GetString(args[0])), () =>
        {
            byte[][] reply = server.Evaluate(script, args);
            simulation.Trace?.Invoke($"{simulation.Time} {simulation.Actor}: {NameOf(script)} {Show(args)} -> {Show(reply)}");
            return reply;
        });

    private static string NameOf(string script) => script switch
    {
        RedisJournalProtocol.AppendLogScript => "append",
        RedisJournalProtocol.ReadLogsScript => "read",
        RedisJournalProtocol.TakeTurnScript => "take turn",
        RedisJournalProtocol.EndTurnScript => "end turn",
        RedisJournalProtocol.SaveSnapshotScript => "save snapshot",
        _ => "script",
    };

    private static string Show(byte[][] parts)
        => string.Join(" | ", parts.Select(part => part.Length == 0 ? "''" : part.AsSpan().StartsWith("OSJS"u8) ? $"({part.Length} bytes)" : Encoding.UTF8.GetString(part)));

    public byte[]? Get(string key) => Send(server.NodeOf(key), () => server.Get(key));

    public byte[]?[] GetMany(IReadOnlyList<string> keys)
    {
        // All keys of a node with one command, one node after the other: the cluster does not stand still in between.
        var found = new byte[]?[keys.Count];
        foreach (var group in Enumerable.Range(0, keys.Count).GroupBy(i => server.NodeOf(keys[i])))
        {
            byte[]?[] some = Send(group.Key, () => group.Select(i => server.Get(keys[i])).ToArray());
            foreach (var (i, value) in group.Zip(some))
                found[i] = value;
        }
        return found;
    }

    public byte[] GetRange(string key, long start, long end)
        => Send(server.NodeOf(key), () => server.Get(key) is { } value && start < value.Length ? value[(int)start..(int)Math.Min(end + 1, value.Length)] : []);

    public void Set(string key, byte[] value)
        => Send(server.NodeOf(key), () =>
        {
            server.Set(key, value);
            return true;
        });

    public bool SetIfAbsent(string key, byte[] value)
        => Send(server.NodeOf(key), () =>
        {
            if (server.Get(key) is not null)
                return false;
            server.Set(key, value);
            return true;
        });

    public long Append(string key, byte[] value) => Send(server.NodeOf(key), () => server.Append(key, value));

    public long Increment(string key)
        => Send(server.NodeOf(key), () =>
        {
            long next = (server.Get(key) is { } value ? long.Parse(Encoding.ASCII.GetString(value), CultureInfo.InvariantCulture) : 0) + 1;
            server.Set(key, Encoding.ASCII.GetBytes(next.ToString(CultureInfo.InvariantCulture)));
            return next;
        });

    public StorageFailure Classify(Exception failure) => failure is ConnectionLost ? StorageFailure.Outage : StorageFailure.Permanent;

    public void Renew()
    {
    }

    public Exception CannotOpen(string server, Exception failure) => failure;

    private T Send<T>(int node, Func<T> command)
    {
        for (int attempt = 0; ; attempt++)
        {
            Live();
            simulation.Pass(TimeSpan.FromMilliseconds(simulation.Random.Next(1, 4)));
            int failovers = server.Failovers[node];
            bool reached = server.Answers(node);
            T reply = reached ? server.Do(node, command) : default!;
            simulation.Pass(TimeSpan.FromMilliseconds(simulation.Random.Next(3)));
            Live();
            // A failover cuts the connection. Nobody knows then whether the server had carried the command out, and whether the replica has heard of it.
            bool lost = !reached || server.Failovers[node] != failovers || (LostAnswers > 0 && simulation.Random.Next(LostAnswers) == 0);
            if (!lost)
                return reply;
            if (!repeats || attempt == 3)
                throw new ConnectionLost(reached ? "connection reset by peer" : "connection refused");
            simulation.Pass(TimeSpan.FromMilliseconds(50));
        }
    }

    private void Live()
    {
        if (DiesAfter > 0)
            DiesAfter--;
        if (DiesAfter == 0)
            throw new WorkerDied();
    }
}

/// <summary>A worker's backend in the simulation, with the times of production.</summary>
internal sealed class SimulatedBackend : JournalRedisBackend
{
    /// <summary>Creates the backend.</summary>
    /// <param name="commands">The worker's connection.</param>
    /// <param name="simulation">The clock.</param>
    /// <param name="prefix">The journal's prefix.</param>
    /// <param name="cluster">Whether to work as on a cluster.</param>
    /// <param name="quiet">How long nothing new is written after a loss.</param>
    public SimulatedBackend(SimulatedCommands commands, Simulation simulation, string prefix, bool cluster, TimeSpan quiet) : base(commands, cluster, prefix)
    {
        Clock = simulation;
        QuietTime = quiet;
    }
}
