using System;
using System.IO;
using System.Linq;
using Microsoft.Data.Sqlite;
using OptunaSharp.Distributions;
using OptunaSharp.Storages;
using SQLitePCL;

namespace OptunaSharp.Tests.Storage;

[TestClass]
public sealed class SqliteInterleavingTests
{
    private readonly string _dir = Directory.CreateTempSubdirectory("storage-snapshot-").FullName;
    private SqliteConnectionStringBuilder Settings => new()
    {
        DataSource = Path.Combine(_dir, "shared.db"), Pooling = false, DefaultTimeout = 3
    };

    [TestCleanup]
    public void Cleanup() => Directory.Delete(_dir, recursive: true);

    private RDBStorage Open() => new(Settings, new SqliteRdbOptions { JournalMode = SqliteJournalMode.Wal });

    // Trigger a real commit on the other connection just as the reader starts the next statement.
    // Nothing is thrown across the SQLite callback boundary.
    private static T Interleave<T>(SqliteConnection reader, string statement, Action commit, Func<T> read)
    {
        bool reached = false;
        Exception? error = null;
        strdelegate_trace callback = (_, sql) =>
        {
            if (reached || !sql.Contains(statement, StringComparison.OrdinalIgnoreCase))
                return;
            reached = true;
            try { commit(); }
            catch (Exception e) { error = e; }
        };
        raw.sqlite3_trace(reader.Handle!, callback, null);
        try
        {
            var result = read();
            Assert.IsTrue(reached, $"The trace did not see {statement}.");
            Assert.IsNull(error, error?.ToString());
            return result;
        }
        finally
        {
            raw.sqlite3_trace(reader.Handle!, (strdelegate_trace)null!, null);
        }
    }

    [TestMethod]
    [DataRow("single")]
    [DataRow("all")]
    [DataRow("partial")]
    [DataRow("cached")]
    public void CompletionDuringRead_CannotMixRunningStateAndFinalValue(string method)
    {
        using var reader = Open();
        using var writer = Open();
        var cached = new CachedStorage(reader);
        int study = writer.CreateNewStudy(new[] { StudyDirection.Minimize });
        int id = writer.CreateNewTrial(study);
        double value = Math.BitIncrement(0.5);
        FrozenTrial Read() => method switch
        {
            "single" => reader.GetTrial(id),
            "all" => reader.GetAllTrials(study).Single(),
            "partial" => reader.GetTrialsPartial(study, null, Array.Empty<int>(), -1).Single(),
            "cached" => cached.GetAllTrials(study).Single(),
            _ => throw new ArgumentException(method)
        };
        var before = Interleave(reader.Connection, "FROM trial_params",
            () => writer.SetTrialStateValues(id, TrialState.Complete, new[] { value }), Read);
        Assert.AreEqual(TrialState.Running, before.State);
        Assert.IsNull(before.Values, "A running record acquired the following commit's objective.");
        var after = Read();
        Assert.AreEqual(TrialState.Complete, after.State);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(after.Value!.Value));
    }

    [TestMethod]
    [DataRow("all")]
    [DataRow("directions")]
    [DataRow("user")]
    [DataRow("system")]
    public void DeletionDuringRead_CannotStripTheStudyOfItsData(string method)
    {
        using var reader = Open();
        using var writer = Open();
        int id = writer.CreateNewStudy(new[] { StudyDirection.Maximize }, "original");
        writer.SetStudyUserAttr(id, "key", 42);
        writer.SetStudySystemAttr(id, "key", 43);
        string query = method switch
        {
            "user" => "FROM study_user_attributes",
            "system" => "FROM study_system_attributes",
            _ => "FROM study_directions"
        };
        var count = Interleave(reader.Connection, query, () => writer.DeleteStudy(id), () => method switch
        {
            "all" => reader.GetAllStudies().Single().Directions.Count,
            "directions" => reader.GetStudyDirections(id).Count,
            "user" => reader.GetStudyUserAttrs(id).Count,
            "system" => reader.GetStudySystemAttrs(id).Count,
            _ => throw new ArgumentException(method)
        });
        Assert.AreEqual(1, count);
        Assert.AreEqual(0, reader.GetAllStudies().Count);
    }

    [TestMethod]
    public void SimultaneousOpen_OnlyOneConnectionStampsTheVersion()
    {
        using var reader = new SqliteConnection(Settings.ConnectionString);
        reader.Open();
        using (var init = Open())
        using (var command = init.Connection.CreateCommand())
        {
            command.CommandText = "DELETE FROM alembic_version";
            command.ExecuteNonQuery();
        }

        using var first = Interleave(reader, "INSERT INTO alembic_version", () =>
        {
            using var second = Open();
        }, () => new RDBStorage(reader));
        Assert.AreEqual(first.GetHeadVersion(), first.GetCurrentVersion());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void BestTrial_CannotReadTheRecordOfAReplacementStudy(bool cached)
    {
        using var reader = Open();
        BaseStorage storage = cached ? new CachedStorage(reader) : reader;
        using var writer = Open();
        int id = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "first");
        writer.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.25));
        var best = Interleave(reader.Connection, "SELECT trial_id FROM trials WHERE trial_id", () =>
        {
            writer.DeleteStudy(id);
            int next = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "replacement");
            writer.CreateNewTrial(next, FrozenTrial.CreateTrial(value: 6.0));
            writer.CreateNewTrial(next, FrozenTrial.CreateTrial(value: 2.0));
        }, () => storage.GetBestTrial(id));
        Assert.AreEqual(1.25, best.Value);
        Assert.AreEqual(2.0, reader.GetBestTrial(writer.GetStudyIdFromName("replacement")).Value);
    }

    [TestMethod]
    [DataRow("name")]
    [DataRow("directions")]
    [DataRow("single")]
    [DataRow("all")]
    [DataRow("view")]
    [DataRow("number")]
    [DataRow("best")]
    [DataRow("sibling")]
    public void ReusedIdentifiers_DoNotReviveDeletedRecords(string method)
    {
        using var reader = Open();
        using var other = Open();
        var cached = new CachedStorage(reader);
        BaseStorage writer = method == "sibling" ? new CachedStorage(reader) : other;
        int id = cached.CreateNewStudy(new[] { StudyDirection.Minimize }, "first");
        int trial = cached.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.25));
        cached.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 0.125));
        Assert.AreEqual(2, cached.GetAllTrials(id).Count);
        writer.DeleteStudy(id);
        Assert.AreEqual(id, writer.CreateNewStudy(new[] { StudyDirection.Maximize }, "replacement"));
        Assert.AreEqual(trial, writer.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 6.0)));

        switch (method)
        {
            case "name": Assert.AreEqual("replacement", cached.GetStudyNameFromId(id)); break;
            case "directions": Assert.AreEqual(StudyDirection.Maximize, cached.GetStudyDirections(id).Single()); break;
            case "single":
            case "sibling": Assert.AreEqual(6.0, cached.GetTrial(trial).Value); break;
            case "all": Assert.AreEqual(6.0, cached.GetAllTrials(id).Single().Value); break;
            case "view": Assert.AreEqual(6.0, cached.GetTrialsPrefixView(id).Single().Value); break;
            case "number": Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetTrialIdFromStudyIdTrialNumber(id, 1)); break;
            case "best": Assert.AreEqual(6.0, cached.GetBestTrial(id).Value); break;
            default: throw new ArgumentException(method);
        }
    }

    [TestMethod]
    public void ReusedIdentifiers_DoNotBypassDistributionChecks()
    {
        using var reader = Open();
        using var writer = Open();
        var cached = new CachedStorage(reader);
        int id = cached.CreateNewStudy(new[] { StudyDirection.Minimize });
        int first = cached.CreateNewTrial(id);
        cached.SetTrialParam(first, "x", 0.5, new FloatDistribution(0, 1));
        writer.DeleteStudy(id);
        Assert.AreEqual(id, writer.CreateNewStudy(new[] { StudyDirection.Minimize }));
        writer.SetTrialParam(writer.CreateNewTrial(id), "x", 2, new IntDistribution(1, 3));
        int next = cached.CreateNewTrial(id);
        Assert.ThrowsExactly<NumSharp.ValueError>(() => cached.SetTrialParam(next, "x", 0.75, new FloatDistribution(0, 1)));
        Assert.AreEqual(0, writer.GetTrial(next).Params.Count);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ReplacementDuringRefresh_DoesNotJoinTwoStudies(bool view)
    {
        using var reader = Open();
        using var writer = Open();
        var cached = new CachedStorage(reader);
        int id = cached.CreateNewStudy(new[] { StudyDirection.Minimize });
        cached.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.25));
        Assert.AreEqual(1, cached.GetAllTrials(id).Count);

        var values = Interleave(reader.Connection, "FROM studies WHERE study_id", () =>
        {
            writer.DeleteStudy(id);
            int next = writer.CreateNewStudy(new[] { StudyDirection.Minimize });
            writer.CreateNewTrial(next, FrozenTrial.CreateTrial(value: 6.0));
            writer.CreateNewTrial(next, FrozenTrial.CreateTrial(value: 2.0));
        }, () => (view ? cached.GetTrialsPrefixView(id) : cached.GetAllTrials(id))
            .Select(t => t.Value!.Value).ToArray());
        CollectionAssert.AreEqual(new[] { 6.0, 2.0 }, values);
    }

    [TestMethod]
    public void ReadsOnACallerTransaction_LeaveItsLifetimeWithTheCaller()
    {
        using var connection = new SqliteConnection(Settings.ConnectionString);
        connection.Open();
        using var storage = new RDBStorage(connection);
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize });
        int trial = storage.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.25));
        using var tx = connection.BeginTransaction();
        Assert.AreEqual(1.25, storage.GetTrial(trial).Value);
        Assert.AreEqual(1.25, storage.GetBestTrial(id).Value);
        Assert.AreEqual(id, storage.GetAllStudies().Single().StudyId);
        tx.Rollback();
    }
}
