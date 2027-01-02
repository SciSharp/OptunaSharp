using System;
using System.Collections.Generic;
using System.IO;
using Microsoft.Data.Sqlite;
using OptunaSharp.Artifacts;
using OptunaSharp.Collections;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;
using OptunaSharp.Storages.Grpc;
using EF = OptunaSharp.Storages.EFCore;

namespace OptunaSharp.StorageProbe;

/// <summary>Pauses a real operation after its last check and before its write.</summary>
public static class StorageWorker
{
    public static BaseStorage Open(string kind, string path) => kind switch
    {
        "postgres" => new EF.RDBStorage(EF.RdbProvider.PostgreSql, path),
        "mysql" => new EF.RDBStorage(EF.RdbProvider.MySql, path),
        "shared-memory" => new RDBStorage(new SqliteConnectionStringBuilder
        {
            DataSource = path, Mode = SqliteOpenMode.Memory, Cache = SqliteCacheMode.Shared, Pooling = false
        }),
        "uri-memory" => new RDBStorage(new SqliteConnectionStringBuilder
        {
            DataSource = $"file:{path}?mode=memory&cache=shared", Pooling = false
        }),
        "sqlite" => new RDBStorage(new SqliteConnectionStringBuilder { DataSource = path, Pooling = false }),
        "journal" => new JournalStorage(new JournalFileBackend(path)),
        "grpc" => new GrpcStorageProxy("127.0.0.1", int.Parse(path, System.Globalization.CultureInfo.InvariantCulture)),
        "redis" => new JournalStorage(new StackExchangeJournalRedisBackend(
            Environment.GetEnvironmentVariable("OPTUNASHARP_REDIS_URL") is { Length: > 0 } url ? url : "redis://localhost:6379",
            prefix: path)),
        _ => throw new ArgumentException(kind)
    };

    public static void Run(string kind, string path, string operation, Action pause)
    {
        var backend = Open(kind, path);
        using var lifetime = backend as IDisposable;
        if (operation == "replace")
        {
            backend.DeleteStudy(backend.GetStudyIdFromName("shared"));
            int id = backend.CreateNewStudy(new[] { StudyDirection.Maximize }, "shared");
            backend.CreateNewTrial(id, FrozenTrial.CreateTrial(value: Math.BitIncrement(3.0)));
            return;
        }

        var study = new PausedStudy(backend, operation, pause);
        if (operation == "enqueue")
            study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = Math.BitIncrement(1.0) }, skipIfExists: true);
        else
            study.Tell(0, Math.BitIncrement(0.5));
    }

    private static void Main(string[] args)
    {
        OptunaLogging.SetVerbosity(LogLevel.Error);
        string endpoint = args[0] is "postgres" or "mysql"
            ? Environment.GetEnvironmentVariable("OPTUNASHARP_PROBE_CONNECTION")!
            : args[1];
        if (args[0] == "download")
        {
            int rounds = int.Parse(args[2], System.Globalization.CultureInfo.InvariantCulture);
            for (int i = 0; i < rounds; i++)
            {
                try
                {
                    ArtifactFunctions.DownloadArtifact(new Download(), endpoint + i, "model");
                    Console.WriteLine("won");
                }
                catch (NumSharp.FileExistsError) { Console.WriteLine("lost"); }
            }
            return;
        }
        Run(args[0], endpoint, args[2], Pause);
    }

    private static void Pause()
    {
        Console.WriteLine("inside");
        if (Console.ReadLine() != "release")
            throw new EndOfStreamException();
    }

    private sealed class Download : IArtifactStore
    {
        public Stream OpenReader(string artifactId) => new ReadyStream();
        public void Write(string artifactId, Stream contentBody) => throw new NotSupportedException();
        public void Remove(string artifactId) => throw new NotSupportedException();

        private sealed class ReadyStream() : MemoryStream(BitConverter.GetBytes(Environment.ProcessId))
        {
            public override void CopyTo(Stream destination, int bufferSize)
            {
                base.CopyTo(destination, bufferSize);
                ((FileStream)destination).Flush(flushToDisk: true);
                Pause();
            }
        }
    }

    private sealed class PausedStudy(BaseStorage backend, string operation, Action pause)
        : Study("shared", backend, sampler: new PausedSampler(operation, pause))
    {
        public override List<FrozenTrial> GetTrials(bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
        {
            var trials = base.GetTrials(deepcopy, states);
            if (operation == "enqueue")
                pause();
            return trials;
        }
    }

    private sealed class PausedSampler(string operation, Action pause) : RandomSampler(7)
    {
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
        {
            if (operation == "tell")
                pause();
        }
    }
}
