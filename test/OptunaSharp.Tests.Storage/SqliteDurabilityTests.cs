using System;
using System.IO;
using Microsoft.Data.Sqlite;
using OptunaSharp.Distributions;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storage;

[TestClass]
public sealed class SqliteDurabilityTests
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"optuna-sqlite-{Guid.NewGuid():N}.db");
    private string Url => "sqlite:///" + _path.Replace('\\', '/');

    [TestCleanup]
    public void Cleanup()
    {
        using var c = new SqliteConnection(new SqliteConnectionStringBuilder { DataSource = _path }.ConnectionString);
        SqliteConnection.ClearPool(c);
        File.Delete(_path);
    }

    private static object? Sql(RDBStorage storage, string sql)
    {
        using var statement = storage.Connection.CreateCommand();
        statement.CommandText = sql;
        return statement.ExecuteScalar();
    }

    private RDBStorage OpenLegacy()
    {
        File.Copy(Path.Combine(SqliteRdbUpgradeTests.UpgradeAssetsDir(), "2.4.0.a.db"), _path);
        return new RDBStorage(Url, new SqliteRdbOptions
        {
            SkipTableCreation = true, SkipCompatibilityCheck = true, Pooling = false
        });
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void Upgrade_FailedRenameOrVersionUpdate_PreservesRowsAndCanRetry(bool version)
    {
        using var db = OpenLegacy();
        var parameters = Sql(db, "SELECT group_concat(param_id || '/' || trial_id || '/' || param_name) FROM (SELECT * FROM trial_params ORDER BY param_id)");
        Sql(db, version
            ? "CREATE TRIGGER stop BEFORE UPDATE ON alembic_version WHEN NEW.version_num='v3.0.0.d' BEGIN SELECT RAISE(ABORT, 'stop'); END"
            : "CREATE VIEW stop AS SELECT * FROM trial_params");
        Assert.ThrowsExactly<SqliteException>(() => db.Upgrade());
        Assert.AreEqual(13L, Sql(db, "SELECT count(*) FROM trial_params"));
        Assert.AreEqual(0L, Sql(db, "SELECT count(*) FROM sqlite_master WHERE name GLOB '_optunasharp_new_*'"));
        Sql(db, version ? "DROP TRIGGER stop" : "DROP VIEW stop");
        db.Upgrade();
        Assert.AreEqual(db.GetHeadVersion(), db.GetCurrentVersion());
        Assert.AreEqual(parameters, Sql(db, "SELECT group_concat(param_id || '/' || trial_id || '/' || param_name) FROM (SELECT * FROM trial_params ORDER BY param_id)"));
    }

    [TestMethod]
    public void Upgrade_NeverDropsAnExistingRecoveryTable()
    {
        using var db = OpenLegacy();
        Sql(db, "ALTER TABLE trial_params RENAME TO _optunasharp_new_trial_params");
        Assert.ThrowsExactly<InvalidOperationException>(() => db.Upgrade());
        Assert.AreEqual(13L, Sql(db, "SELECT count(*) FROM _optunasharp_new_trial_params"));
        Assert.AreEqual("v2.4.0.a", db.GetCurrentVersion());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void Pool_DoesNotPassDisabledSyncToTheNextDefaultStorage(bool custom)
    {
        object? baseline;
        using (var clean = new RDBStorage(Url, new SqliteRdbOptions { Pooling = false }))
            baseline = Sql(clean, "PRAGMA synchronous");
        using (var first = new RDBStorage(Url, custom
            ? new SqliteRdbOptions { AdditionalPragmas = new[] { "synchronous=OFF" } }
            : new SqliteRdbOptions { Synchronous = SqliteSynchronous.Off }))
            Assert.AreEqual(0L, Sql(first, "PRAGMA synchronous"));
        using var second = new RDBStorage(Url);
        Assert.AreEqual(baseline, Sql(second, "PRAGMA synchronous"));
    }

    [TestMethod]
    public void UnrelatedUniqueIndex_CannotSilentlyRejectAParameter()
    {
        using var db = new RDBStorage("sqlite:///:memory:");
        int study = db.CreateNewStudy(new[] { StudyDirection.Minimize });
        int trial = db.CreateNewTrial(study);
        Sql(db, "CREATE UNIQUE INDEX user_constraint ON trial_params(param_value)");
        var distribution = new FloatDistribution(0, 1);
        db.SetTrialParam(trial, "x", 0.5, distribution);
        db.SetTrialParam(trial, "x", 0.6, distribution);
        Assert.AreEqual(0.5, db.GetTrialParam(trial, "x"));
        Assert.ThrowsExactly<SqliteException>(() => db.SetTrialParam(trial, "y", 0.5, distribution));
    }

    [TestMethod]
    public void ConstraintFailures_AreNotClassifiedAsDuplicates()
    {
        using var db = new RDBStorage("sqlite:///:memory:");
        int study = db.CreateNewStudy(new[] { StudyDirection.Minimize });
        int trial = db.CreateNewTrial(study);
        Sql(db, "CREATE TRIGGER reject_param BEFORE INSERT ON trial_params BEGIN SELECT RAISE(ABORT, 'blocked'); END");
        Assert.ThrowsExactly<SqliteException>(() => db.SetTrialParam(trial, "x", 0.5, new FloatDistribution(0, 1)));
        Sql(db, "CREATE TRIGGER reject_state BEFORE UPDATE OF state ON trials BEGIN SELECT RAISE(ABORT, 'blocked'); END");
        Assert.ThrowsExactly<SqliteException>(() => db.SetTrialStateValues(trial, TrialState.Complete, new[] { 2.0 }));
        Assert.AreEqual(TrialState.Running, db.GetTrial(trial).State);
        Assert.IsNull(db.GetTrial(trial).Values);
    }
}
