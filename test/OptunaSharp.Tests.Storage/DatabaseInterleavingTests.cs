using System;
using System.Collections.Generic;
using System.Data.Common;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.EntityFrameworkCore.Diagnostics;
using OptunaSharp.Distributions;
using OptunaSharp.Storages;
using OptunaSharp.Storages.EFCore;
using Database = OptunaSharp.Storages.EFCore.RDBStorage;

namespace OptunaSharp.Tests.Storage;

// Interleave two independent connections at a particular statement. Only the first
// connection has an interceptor. Both connections run the ordinary database code.
[TestClass]
public sealed class DatabaseInterleavingTests
{
    private sealed class Probe : DbCommandInterceptor
    {
        private string _fragment = "";
        private Action? _action;
        private bool _after;

        public void Arm(string fragment, Action action, bool after = false)
            => (_fragment, _action, _after) = (fragment, action, after);

        public void Verify() => Assert.IsNull(_action, $"No matching SQL for {_fragment}");

        private void Match(DbCommand command, bool after)
        {
            if (after == _after && command.CommandText.Contains(_fragment, StringComparison.OrdinalIgnoreCase))
                Interlocked.Exchange(ref _action, null)?.Invoke();
        }

        public override InterceptionResult<DbDataReader> ReaderExecuting(DbCommand command,
            CommandEventData eventData, InterceptionResult<DbDataReader> result)
        {
            Match(command, false);
            return result;
        }

        public override DbDataReader ReaderExecuted(DbCommand command, CommandExecutedEventData eventData, DbDataReader result)
        {
            Match(command, true);
            return result;
        }

        public override InterceptionResult<int> NonQueryExecuting(DbCommand command,
            CommandEventData eventData, InterceptionResult<int> result)
        {
            Match(command, false);
            return result;
        }
    }

    private readonly Probe _probe = new();
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(20);

    private Database Open(RdbProvider provider)
    {
        EFCoreDbSession.EnsureAvailable(provider);
        EFCoreDbSession.Reset(provider);
        return new Database(provider, EFCoreDbSession.ConnectionString(provider),
            new EFCoreRdbOptions { ConfigureDbContext = options => options.AddInterceptors(_probe) });
    }

    private static Database Peer(RdbProvider provider) => new(provider, EFCoreDbSession.ConnectionString(provider));

    [TestMethod]
    [DataRow(RdbProvider.PostgreSql, "single")]
    [DataRow(RdbProvider.MySql, "single")]
    [DataRow(RdbProvider.PostgreSql, "all")]
    [DataRow(RdbProvider.MySql, "all")]
    [DataRow(RdbProvider.PostgreSql, "partial")]
    [DataRow(RdbProvider.MySql, "partial")]
    [DataRow(RdbProvider.PostgreSql, "cache")]
    [DataRow(RdbProvider.MySql, "cache")]
    public void TrialAndChildrenUseOneSnapshot(RdbProvider provider, string read)
    {
        using var reader = Open(provider);
        using var writer = Peer(provider);
        var cache = new CachedStorage(reader);
        int study = writer.CreateNewStudy(new[] { StudyDirection.Minimize });
        int id = writer.CreateNewTrial(study);
        double target = Math.BitIncrement(0.25);
        FrozenTrial Read() => read switch
        {
            "single" => reader.GetTrial(id),
            "all" => reader.GetAllTrials(study).Single(),
            "partial" => reader.GetTrialsPartial(study, null, Array.Empty<int>(), -1).Single(),
            "cache" => cache.GetAllTrials(study).Single(),
            _ => throw new ArgumentException(read)
        };
        _probe.Arm("trial_params", () => writer.SetTrialStateValues(id, TrialState.Complete, new[] { target }));
        var trial = Read();
        _probe.Verify();
        Assert.AreEqual(TrialState.Running, trial.State);
        Assert.IsNull(trial.Values, "An earlier state was combined with a later objective.");
        var complete = Read();
        Assert.AreEqual(TrialState.Complete, complete.State);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(target), BitConverter.DoubleToInt64Bits(complete.Value!.Value));
    }

    [TestMethod]
    [DataRow(RdbProvider.PostgreSql, "all")]
    [DataRow(RdbProvider.MySql, "all")]
    [DataRow(RdbProvider.PostgreSql, "directions")]
    [DataRow(RdbProvider.MySql, "directions")]
    [DataRow(RdbProvider.PostgreSql, "user")]
    [DataRow(RdbProvider.MySql, "user")]
    [DataRow(RdbProvider.PostgreSql, "system")]
    [DataRow(RdbProvider.MySql, "system")]
    public void ConcurrentDeleteCannotStripStudyMetadata(RdbProvider provider, string read)
    {
        using var reader = Open(provider);
        using var writer = Peer(provider);
        int id = writer.CreateNewStudy(new[] { StudyDirection.Maximize });
        writer.SetStudyUserAttr(id, "tag", "user");
        writer.SetStudySystemAttr(id, "tag", "system");
        _probe.Arm(read switch
        {
            "user" => "study_user_attributes",
            "system" => "study_system_attributes",
            _ => "study_directions"
        }, () => writer.DeleteStudy(id));
        int count = read switch
        {
            "all" => reader.GetAllStudies().Single().Directions.Count,
            "directions" => reader.GetStudyDirections(id).Count,
            "user" => reader.GetStudyUserAttrs(id).Count,
            "system" => reader.GetStudySystemAttrs(id).Count,
            _ => throw new ArgumentException(read)
        };
        _probe.Verify();
        Assert.AreEqual(1, count);
        Assert.AreEqual(0, reader.GetAllStudies().Count);
    }

    // Give the peer a chance to write while the first transaction has already
    // decided what to do. A serialized peer completes after the first commit.
    private void Race(string sql, Action first, Action peer, bool after = true)
    {
        using var started = new ManualResetEventSlim();
        Task? task = null;
        _probe.Arm(sql, () =>
        {
            task = Task.Factory.StartNew(() =>
            {
                started.Set();
                peer();
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(started.Wait(Limit));
            SpinWait.SpinUntil(() => task.IsCompleted, TimeSpan.FromMilliseconds(500));
        }, after);
        try { first(); }
        finally { task?.WaitAsync(Limit).GetAwaiter().GetResult(); }
        _probe.Verify();
    }

    [TestMethod]
    [DataRow(RdbProvider.PostgreSql)]
    [DataRow(RdbProvider.MySql)]
    public void DifferentTrialsCannotEstablishConflictingDistributions(RdbProvider provider)
    {
        using var first = Open(provider);
        using var second = Peer(provider);
        int study = first.CreateNewStudy(new[] { StudyDirection.Minimize });
        int a = first.CreateNewTrial(study);
        int b = second.CreateNewTrial(study);
        Race("trial_params", () => first.SetTrialParam(a, "x", 0.25, new FloatDistribution(0, 1)),
            () => Assert.ThrowsExactly<NumSharp.ValueError>(() => second.SetTrialParam(b, "x", 1, new IntDistribution(0, 2))));
        Assert.AreEqual(0.25, first.GetTrialParam(a, "x"));
        Assert.AreEqual(0, first.GetTrial(b).Params.Count);
    }

    [TestMethod]
    [DataRow(RdbProvider.PostgreSql, true, false)]
    [DataRow(RdbProvider.PostgreSql, true, true)]
    [DataRow(RdbProvider.PostgreSql, false, false)]
    [DataRow(RdbProvider.PostgreSql, false, true)]
    [DataRow(RdbProvider.MySql, true, false)]
    [DataRow(RdbProvider.MySql, true, true)]
    [DataRow(RdbProvider.MySql, false, false)]
    [DataRow(RdbProvider.MySql, false, true)]
    public void ConcurrentStudyAttributeUpsertsBothSucceed(RdbProvider provider, bool batch, bool user)
    {
        using var first = Open(provider);
        using var second = Peer(provider);
        int id = first.CreateNewStudy(new[] { StudyDirection.Minimize });
        void Set(Database db, string text)
        {
            var attrs = new Dictionary<string, object?> { ["key"] = text, [text] = text };
            if (batch && user) db.SetStudyUserAttrs(id, attrs);
            else if (batch) db.SetStudySystemAttrs(id, attrs);
            else if (user) db.SetStudyUserAttr(id, "key", text);
            else db.SetStudySystemAttr(id, "key", text);
        }
        Race(user ? "study_user_attributes" : "study_system_attributes",
            () => Set(first, "first"), () => Set(second, "second"));
        var saved = user ? first.GetStudyUserAttrs(id) : first.GetStudySystemAttrs(id);
        Assert.AreEqual(batch ? 3 : 1, saved.Count);
        Assert.AreEqual("second", saved["key"]);
    }

    [TestMethod]
    [DataRow(RdbProvider.PostgreSql)]
    [DataRow(RdbProvider.MySql)]
    public void DeletePreventsNewChildrenAfterSweepingTheTrial(RdbProvider provider)
    {
        using var first = Open(provider);
        using var second = Peer(provider);
        int study = first.CreateNewStudy(new[] { StudyDirection.Minimize });
        int trial = first.CreateNewTrial(study);
        Race("DELETE FROM trials WHERE", () => first.DeleteStudy(study),
            () => Assert.ThrowsExactly<NumSharp.KeyError>(() => second.SetTrialUserAttr(trial, "late", true)), after: false);
        Assert.AreEqual(0, first.GetAllStudies().Count);
    }
}
