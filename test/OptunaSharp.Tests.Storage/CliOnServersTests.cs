using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AwesomeAssertions;
using OptunaSharp.Cli;
using OptunaSharp.Storages.EFCore;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     The <c>optunasharp</c> tool on PostgreSQL and MySQL, which it opens since 1.3.0. The tool's own suite has no servers; this one starts them with
///     Testcontainers, and the cases skip themselves without Docker.
/// </summary>
[TestClass]
[TestCategory("Integration")]
[DoNotParallelize] // the tool writes to the console
public class CliOnServersTests
{
    private const string Space =
        "{\"x\": {\"name\": \"FloatDistribution\", \"attributes\": {\"low\": -10.0, \"high\": 10.0, \"log\": false, \"step\": null}}, "
        + "\"kind\": {\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [\"a\", \"ä\", null]}}}";

    /// <summary>Runs a command of the tool.</summary>
    /// <param name="url">The storage.</param>
    /// <param name="command">The command and its options.</param>
    /// <returns>What it has printed.</returns>
    private static string Run(string url, params string[] command)
    {
        TextWriter original = Console.Out;
        var printed = new StringWriter();
        Console.SetOut(printed);
        try
        {
            CliProgram.Run([.. command, "--storage", url]).Should().Be(0, string.Join(' ', command));
        }
        finally
        {
            Console.SetOut(original);
        }
        return printed.ToString();
    }

    /// <summary>Runs a small study command by command, as a shell script does.</summary>
    /// <param name="url">The storage.</param>
    /// <returns>Everything that was printed, without the times.</returns>
    private static string Session(string url)
    {
        string all = Run(url, "create-study", "--study-name", "cli", "--direction", "maximize");
        for (int i = 0; i < 3; i++)
        {
            all += Run(url, "ask", "--study-name", "cli", "--sampler", "RandomSampler", "--sampler-kwargs", $"{{\"seed\": {i}}}", "--search-space", Space);
            all += Run(url, "tell", "--study-name", "cli", "--trial-number", $"{i}", "--values", i == 1 ? "0.1" : $"-{i}.5e-3");
        }
        all += Run(url, "study", "set-user-attr", "--study-name", "cli", "--key", "owner", "--value", "größe");
        foreach (string format in new[] { "json", "table", "value", "yaml" })
            all += Run(url, "studies", "-f", format) + Run(url, "trials", "--study-name", "cli", "-f", format) + Run(url, "best-trial", "--study-name", "cli", "-f", format);
        // MySQL keeps whole seconds, and YAML only quotes a duration that has a fraction, because it could be read as a number then.
        return Regex.Replace(Regex.Replace(all, @"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?", "TIME"), @"'?\d:\d\d:\d\d(\.\d+)?'?", "DURATION");
    }

    /// <summary>Every command prints on a server exactly what it prints on SQLite, where the output is compared with Python's.</summary>
    /// <param name="provider">The server.</param>
    [TestMethod]
    [DataRow(RdbProvider.PostgreSql)]
    [DataRow(RdbProvider.MySql)]
    public void ASession_PrintsWhatItPrintsOnSqlite(RdbProvider provider)
    {
        EFCoreDbSession.EnsureAvailable(provider);
        EFCoreDbSession.Reset(provider);
        string file = Path.Combine(Path.GetTempPath(), $"cli-on-servers-{Guid.NewGuid():N}.db");
        try
        {
            string server = Session(EFCoreDbSession.SqlUrl(provider)), sqlite = Session("sqlite:///" + file.Replace('\\', '/'));
            // The width of a table's columns depends on the number of digits in a time, which is not the same twice.
            string[] Lines(string text) => text.Split('\n').Where(line => !line.StartsWith('+')).Select(line => Regex.Replace(line, " +", " ")).ToArray();
            Lines(server).Should().Equal(Lines(sqlite));
            server.Should().Contain("0.1").And.Contain("größe");
        }
        finally
        {
            Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
            File.Delete(file);
        }
    }

    /// <summary>
    ///     <c>storage upgrade</c> has nothing to do on a new database. For one with an older schema it says what can upgrade it, and fails, because a script must
    ///     not go on as if it were done.
    /// </summary>
    /// <param name="provider">The server.</param>
    [TestMethod]
    [DataRow(RdbProvider.PostgreSql)]
    [DataRow(RdbProvider.MySql)]
    public void StorageUpgrade_SaysWhatCanBeDone(RdbProvider provider)
    {
        EFCoreDbSession.EnsureAvailable(provider);
        EFCoreDbSession.Reset(provider);
        string url = EFCoreDbSession.SqlUrl(provider);
        using (RDBStorage storage = EFCoreDbSession.NewStorage(provider))
            storage.GetAllStudies().Should().BeEmpty();
        using var log = new LogCapture();
        Run(url, "storage", "upgrade");
        log.Lines.Should().Contain(line => line.Contains("This storage is up-to-date."));

        EFCoreDbSession.Execute(provider, "UPDATE alembic_version SET version_num = 'v3.0.0.d'");
        try
        {
            CliProgram.Run(["storage", "upgrade", "--storage", url]).Should().Be(1);
            log.Lines.Should().Contain(line => line.Contains("optunasharp upgrades SQLite databases only"));
        }
        finally
        {
            EFCoreDbSession.Execute(provider, "UPDATE alembic_version SET version_num = 'v3.2.0.a'");
        }
    }
}
