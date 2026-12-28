using System;
using System.Linq;
using System.Reflection;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;
using Row = OptunaSharp.Collections.OrderedDict<string, object?>;

namespace OptunaSharp.Tests.Storage;

[TestClass]
public sealed class RedisDurabilityTests
{
    // Keep the real client backends and record their calls without requiring a Redis daemon in CI.
    public class Commands : DispatchProxy
    {
        internal IDatabase? Db;
        internal int Increments;
        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            switch (method!.Name)
            {
                case "GetDatabase": return Db;
                case "ScriptEvaluate" when args![0] is string script && script == RedisJournalProtocol.AllocateScript:
                    return RedisResult.Create(new RedisValue[] { Increments++ });
                case "StringIncrement": return (long)Increments++;
                case "StringSet": return true;
                case "GetEndPoints": return Array.Empty<System.Net.EndPoint>();
                default: throw new InvalidOperationException(method.Name);
            }
        }
    }

    private static BaseJournalBackend Backend(bool nredis, out Commands commands)
    {
        var mux = DispatchProxy.Create<IConnectionMultiplexer, Commands>();
        var db = DispatchProxy.Create<IDatabase, Commands>();
        ((Commands)(object)mux).Db = db;
        commands = (Commands)(object)db;
        return nredis ? new NRedisStackJournalRedisBackend(mux, useCluster: true)
            : new StackExchangeJournalRedisBackend(mux, useCluster: true);
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void InvalidBatch_ReservesNoSequenceNumbers(bool nredis)
    {
        var backend = Backend(nredis, out var commands);
        Assert.ThrowsExactly<NumSharp.TypeError>(() => backend.AppendLogs(new[]
        {
            new Row { ["good"] = 1 },
            new Row { ["bad"] = new object() }
        }));
        Assert.AreEqual(0, commands.Increments);
        backend.AppendLogs(new[] { new Row { ["good"] = 2 } });
        Assert.AreEqual(1, commands.Increments);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ReplacedSnapshot_CannotChangeTheStudyAtTheSameCursor(bool cluster)
    {
        var clock = new Simulation(2);
        var server = new SimulatedRedis(clock);
        var commands = new SimulatedCommands(clock, server, repeats: false);
        clock.Start("reader", () =>
        {
            SimulatedBackend Backend(string prefix) => new(commands, clock, prefix, cluster, TimeSpan.Zero);
            foreach (string prefix in new[] { "old", "current" })
            {
                var storage = new JournalStorage(Backend(prefix), snapshotInterval: 1);
                int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, prefix);
                for (int i = 0; i < 10; i++)
                    storage.CreateNewTrial(study);
            }
            byte[] snapshot = commands.Get(RedisJournalProtocol.OwnSnapshotKey("old"))!;
            Assert.IsNotNull(snapshot);
            commands.Set(RedisJournalProtocol.OwnSnapshotKey("current"), snapshot);
            var reopened = new JournalStorage(Backend("current"));
            Assert.AreEqual("current", reopened.GetStudyNameFromId(0));
        });
        clock.Run();
        Assert.AreEqual(0, clock.Errors.Count, string.Join(Environment.NewLine, clock.Errors));
    }

    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(false)]
    [DataRow(true)]
    public void LostJournal_CanStillRecoverFromACheckedSnapshot(bool cluster)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var connection = RedisSession.RawConnection();
        IDatabase db = connection.GetDatabase();
        var commands = new HookedCommands(db);
        var writer = new JournalStorage(new HookedBackend(commands, prefix, cluster), snapshotInterval: 1);
        int study = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "kept");
        writer.CreateNewTrial(study);
        writer.CreateNewTrial(study);
        string counter = RedisJournalProtocol.LogNumberKey(prefix);
        long last = (long)db.StringGet(counter);
        for (long i = 0; i <= last; i++)
            db.KeyDelete(RedisJournalProtocol.LogKey(prefix, i));
        db.KeyDelete(counter);
        commands.Disruptions++;
        var reopened = new JournalStorage(new HookedBackend(commands, prefix, cluster));
        Assert.AreEqual("kept", reopened.GetStudyNameFromId(0));
        Assert.AreEqual(2, reopened.GetAllTrials(0).Count);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void MissingRecord_StopsAtTheGapAndCanBeReadAfterRecovery(bool cluster)
    {
        var clock = new Simulation(1);
        var server = new SimulatedRedis(clock);
        var commands = new SimulatedCommands(clock, server, repeats: false);
        var backend = new SimulatedBackend(commands, clock, "p", cluster, TimeSpan.Zero);
        clock.Start("reader", () =>
        {
            string key = RedisJournalProtocol.LogKey("p", 0);
            commands.Set(RedisJournalProtocol.LogNumberKey("p"), "0"u8.ToArray());
            var failure = Assert.ThrowsExactly<TimeoutException>(() => backend.ReadLogs(0).Count());
            StringAssert.Contains(failure.Message, "record 0");
            Assert.IsTrue(clock.Time.TotalSeconds is >= 10 and < 11);
            Assert.IsNull(commands.Get(key));
            commands.Set(key, "{\"op\": 23}"u8.ToArray());
            Assert.AreEqual(23L, backend.ReadLogs(0).Single()["op"]);
        });
        clock.Run();
        Assert.AreEqual(0, clock.Errors.Count, string.Join(Environment.NewLine, clock.Errors));
    }
}
