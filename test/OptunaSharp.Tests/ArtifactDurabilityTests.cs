using System;
using System.IO;
using OptunaSharp.Internal;
using System.Text;
using OptunaSharp.Artifacts;

namespace OptunaSharp.Tests;

[TestClass]
public sealed class ArtifactDurabilityTests
{
    private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory();
    private string FilePath => Path.Combine(_dir.FullName, "model");

    [TestCleanup]
    public void Cleanup() => _dir.Delete(true);

    [TestMethod]
    [DataRow(45, true)]  // ENOTSUP
    [DataRow(102, true)] // EOPNOTSUPP
    [DataRow(22, true)]  // EINVAL
    [DataRow(5, false)]  // EIO
    [DataRow(28, false)] // ENOSPC
    public void DarwinFullSync_OnlyFallsBackForUnsupportedOperations(int error, bool fallback)
        => Assert.AreEqual(fallback, DurableFile.CanFallBackToFsync(error));

    [TestMethod]
    public void UnixPublication_ChecksParentDirectoryErrors()
    {
        if (!(OperatingSystem.IsLinux() || OperatingSystem.IsMacOS()))
            Assert.Inconclusive("Unix directory synchronization.");
        DurableFile.SyncParent(FilePath);
        var ex = Assert.ThrowsExactly<IOException>(() => DurableFile.SyncParent(Path.Combine(FilePath, "missing")));
        Assert.AreEqual(2, ex.HResult);
    }

    [TestMethod]
    public void ModelPublisher_RetainsItsThreeArgumentEntryPoint()
    {
        // A previously compiled trainer cannot bind to an added optional parameter.
        Action<string, Action<Stream>, bool> publish = DurableFile.Publish;
        publish(FilePath, stream => stream.WriteByte(42), false);
        CollectionAssert.AreEqual(new byte[] { 42 }, File.ReadAllBytes(FilePath));
        Assert.ThrowsExactly<IOException>(() => publish(FilePath, stream => stream.WriteByte(43), false));
        CollectionAssert.AreEqual(new byte[] { 42 }, File.ReadAllBytes(FilePath));
    }

    [TestMethod]
    public void InterruptedReplacement_PreservesPriorBytes()
    {
        File.WriteAllText(FilePath, "original");
        var store = new FileSystemArtifactStore(_dir.FullName);
        using var source = new InterruptedStream();
        Assert.ThrowsExactly<IOException>(() => store.Write("model", source));
        Assert.AreEqual("original", File.ReadAllText(FilePath));
        Assert.AreEqual(1, _dir.GetFiles().Length);
    }

    [TestMethod]
    public void FailedDownload_DoesNotLeaveDestination()
    {
        var store = new InterruptOnce();
        Assert.ThrowsExactly<IOException>(() => ArtifactFunctions.DownloadArtifact(store, FilePath, "item"));
        Assert.AreEqual(0, _dir.GetFiles().Length);
        ArtifactFunctions.DownloadArtifact(store, FilePath, "item");
        Assert.AreEqual("complete", File.ReadAllText(FilePath));
    }

    [TestMethod]
    public void FailedUpload_DoesNotAdvertiseMissingBytes()
    {
        var store = new InterruptOnce();
        var study = Optuna.CreateStudy();
        File.WriteAllText(FilePath, "model");
        Assert.ThrowsExactly<IOException>(() => ArtifactFunctions.UploadArtifact(store, FilePath, study));
        Assert.AreEqual(0, ArtifactFunctions.GetAllArtifactMeta(study).Count);
    }

    [TestMethod]
    public void Retry_PreservesTheOriginalStreamPosition()
    {
        var store = new InterruptOnce();
        using var stream = new MemoryStream("skip-model"u8.ToArray()) { Position = 5 };
        new Backoff(store, maxRetries: 2, minDelay: 0.001).Write("item", stream);
        Assert.AreEqual("model", store.Content);
    }

    private sealed class InterruptOnce : IArtifactStore
    {
        private bool _failed;
        public string? Content;

        public Stream OpenReader(string id)
        {
            if (_failed)
                return new MemoryStream("complete"u8.ToArray());
            _failed = true;
            return new InterruptedStream();
        }

        public void Write(string id, Stream source)
        {
            using var data = new MemoryStream();
            source.CopyTo(data);
            if (!_failed)
            {
                _failed = true;
                throw new IOException("interrupted");
            }
            Content = Encoding.UTF8.GetString(data.ToArray());
        }

        public void Remove(string id) { }
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void DownloadLosingPublicationRace_ReportsExistingFileAndPreservesWinner(bool retry)
    {
        var competing = new FileSystemArtifactStore(_dir.FullName);
        IArtifactStore reader = new InterleavedRead(() =>
        {
            using var source = new MemoryStream("winner"u8.ToArray());
            competing.Write("model", source);
        });
        if (retry)
            reader = new Backoff(reader, maxRetries: 2, minDelay: 0.001);
        var error = Assert.ThrowsExactly<NumSharp.FileExistsError>(() =>
            ArtifactFunctions.DownloadArtifact(reader, FilePath, "a"));
        Assert.AreEqual($"File already exists: {FilePath}", error.Message);
        Assert.AreEqual("winner", File.ReadAllText(FilePath));
        Assert.AreEqual(1, _dir.GetFiles().Length);
    }

    [TestMethod]
    [DoNotParallelize]
    [DataRow(false)]
    [DataRow(true)]
    public void RelativeDownloadDestination_IsResolvedBeforeOpeningTheSource(bool retry)
    {
        string original = Environment.CurrentDirectory;
        try
        {
            Environment.CurrentDirectory = _dir.FullName;
            var other = _dir.CreateSubdirectory("other");
            IArtifactStore reader = new InterleavedRead(() => Environment.CurrentDirectory = other.FullName);
            if (retry)
                reader = new Backoff(reader, maxRetries: 2, minDelay: 0.001);
            ArtifactFunctions.DownloadArtifact(reader, "model", "a");
            Assert.IsTrue(File.Exists(FilePath), "The source changed the directory while the transfer was starting.");
            Assert.AreEqual(0, other.GetFiles().Length);
        }
        finally
        {
            Environment.CurrentDirectory = original;
        }
    }

    private sealed class InterleavedRead(Action beforeOpen) : IArtifactStore
    {
        public Stream OpenReader(string artifactId)
        {
            beforeOpen();
            return new MemoryStream("incoming"u8.ToArray());
        }

        public void Write(string artifactId, Stream contentBody) => throw new NotSupportedException();
        public void Remove(string artifactId) => throw new NotSupportedException();
    }

    private sealed class InterruptedStream : MemoryStream
    {
        public override void CopyTo(Stream destination, int bufferSize)
        {
            destination.Write("part"u8);
            throw new IOException("interrupted");
        }
    }
}
