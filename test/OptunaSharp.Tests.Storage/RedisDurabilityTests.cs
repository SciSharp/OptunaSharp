using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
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
        internal volatile bool SupplyMissingRecord;
        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            switch (method!.Name)
            {
                case "GetDatabase": return Db;
                case "StringIncrement": return (long)Increments++;
                case "StringSet": return true;
                case "StringGet":
                    if (args![0]!.ToString()!.EndsWith(":log_number", StringComparison.Ordinal))
                        return (RedisValue)0L;
                    return SupplyMissingRecord ? (RedisValue)"{}" : RedisValue.Null;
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
    public async Task MissingRecord_StopsAtTheGapAndCanBeReadAfterRecovery()
    {
        var backend = Backend(false, out var commands);
        var pending = Task.Run(() => backend.ReadLogs(0).Count());
        try
        {
            Assert.AreSame(pending, await Task.WhenAny(pending, Task.Delay(TimeSpan.FromSeconds(14))));
            var failure = await Assert.ThrowsExactlyAsync<TimeoutException>(async () => { await pending; });
            StringAssert.Contains(failure.Message, "0");
        }
        finally
        {
            commands.SupplyMissingRecord = true;
        }
        Assert.AreEqual(1, backend.ReadLogs(0).Count());
    }
}
