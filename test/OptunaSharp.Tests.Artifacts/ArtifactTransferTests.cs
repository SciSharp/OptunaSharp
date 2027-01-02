using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Amazon.S3;
using AwesomeAssertions;
using OptunaSharp.Artifacts;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Tests.Artifacts;

/// <summary>Collects the library's log lines for the length of a test, from any thread.</summary>
internal sealed class LogCapture : ILogHandler, IDisposable
{
    private readonly ConcurrentQueue<string> _lines = new();

    /// <summary>Starts to listen.</summary>
    public LogCapture() => OptunaLogging.AddHandler(this);

    /// <summary>The messages so far, in order.</summary>
    public string[] Lines => _lines.ToArray();

    /// <summary>Keeps one record's message.</summary>
    /// <param name="record">The record.</param>
    public void Emit(in LogRecord record) => _lines.Enqueue(record.Message);

    /// <summary>Stops listening.</summary>
    public void Dispose() => OptunaLogging.RemoveHandler(this);
}

/// <summary>
///     How the S3 and R2 stores move bytes, against a server that is as strict as the real ones and can fail on request
///     (production review 2026-12-25: CLOUD-1, CLOUD-2, CLOUD-5, CLOUD-14, CLOUD-17).
/// </summary>
[TestClass]
public class S3TransferTests
{
    private const int Large = 40 * 1024 * 1024;

    private static byte[] Bytes(int length)
    {
        var bytes = new byte[length];
        new Random(length).NextBytes(bytes);
        return bytes;
    }

    private static string TempFile(byte[] content)
    {
        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}.html");
        File.WriteAllBytes(path, content);
        return path;
    }

    private static byte[] Read(IArtifactStore store, string id)
    {
        using Stream reader = store.OpenReader(id);
        using var copy = new MemoryStream();
        reader.CopyTo(copy);
        return copy.ToArray();
    }

    /// <summary>
    ///     Cloudflare R2 refuses content that is signed in chunks, which is how the AWS client uploads unless told otherwise: every
    ///     upload to R2 failed (CLOUD-1). The R2 store sends it whole, small and in parts, also through a client of the
    ///     application; the S3 store does so with <see cref="Boto3ArtifactStore.UnsignedPayload" />.
    /// </summary>
    /// <param name="size">The artifact's size.</param>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    [DataRow(0)]
    [DataRow(3)]
    [DataRow(100_000)]
    [DataRow(Large)]
    public async Task R2_AcceptsWhatTheStoreSends(int size)
    {
        await using var server = new StrictS3Server { RefusesChunkSignatures = true };
        using AmazonS3Client client = server.NewClient();
        byte[] content = Bytes(size);
        string path = TempFile(content);
        try
        {
            var study = Optuna.CreateStudy();
            var r2 = new R2ArtifactStore(client, "models");
            string id = ArtifactFunctions.UploadArtifact(r2, path, study);
            server.Objects["models/" + id].Should().Equal(content);
            server.LastForm.Should().Be("UNSIGNED-PAYLOAD");
            r2.Write("stream", new MemoryStream(content));
            Read(r2, "stream").Should().Equal(content);

            new Boto3ArtifactStore("models", client) { UnsignedPayload = true }.Write("s3", new MemoryStream(content));
            server.Objects["models/s3"].Should().Equal(content);
            if (size > 0)
                new Boto3ArtifactStore("models", client).Invoking(s => s.Write("refused", new MemoryStream(content)))
                    .Should().Throw<AmazonS3Exception>("otherwise the server is not strict enough for this test")
                    .WithMessage("STREAMING-*not implemented*");
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    ///     A server older than the checksums at the end of an upload refuses the AWS client's default (CLOUD-17); the same setting
    ///     helps.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    public async Task AServerThatDoesNotKnowTrailers_IsServedWithUnsignedPayload()
    {
        await using var server = new StrictS3Server { RefusesTrailers = true };
        using AmazonS3Client client = server.NewClient();
        new Boto3ArtifactStore("b", client).Invoking(s => s.Write("a", new MemoryStream(new byte[] { 1 }))).Should().Throw<AmazonS3Exception>();
        new Boto3ArtifactStore("b", client) { UnsignedPayload = true }.Write("a", new MemoryStream(new byte[] { 1 }));
        server.Objects["b/a"].Should().Equal(1);
    }

    /// <summary>
    ///     A large artifact goes in parts, so that Amazon's limit for a single request does not apply, whether it comes from a file
    ///     or from a stream (CLOUD-2). Its content type is neutral: a file named <c>.html</c> must not become a web page.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    public async Task ALargeArtifact_IsSentInParts()
    {
        await using var server = new StrictS3Server { SingleUploadLimit = 16 * 1024 * 1024 };
        using AmazonS3Client client = server.NewClient();
        byte[] content = Bytes(Large);
        string path = TempFile(content);
        try
        {
            var store = new Boto3ArtifactStore("b", client);
            string id = ArtifactFunctions.UploadArtifact(store, path, Optuna.CreateStudy());
            server.Objects["b/" + id].Should().Equal(content);
            server.ContentTypes["b/" + id].Should().Be("application/octet-stream");
            server.Requests.Count(r => r.Contains("partNumber=")).Should().BeGreaterThan(2);

            var source = new MemoryStream(content);
            store.Write("stream", source);
            server.Objects["b/stream"].Should().Equal(content);
            source.CanRead.Should().BeTrue("the caller's stream stays open");

            store.Write("small", new MemoryStream(new byte[] { 7 }));
            server.ContentTypes["b/small"].Should().Be("application/octet-stream");

            // A file that this stream also writes is read through the stream: the disk may not have everything yet.
            using var written = new FileStream(path, FileMode.Create, FileAccess.ReadWrite);
            written.Write(content);
            written.Position = 0;
            store.Write("written", written);
            server.Objects["b/written"].Should().Equal(content);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    ///     What is uploaded is the rest of the stream from its position, as in Python, small or large, and also from a stream that
    ///     cannot seek (CLOUD-14).
    /// </summary>
    /// <param name="size">The whole stream's size.</param>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    [DataRow(1000)]
    [DataRow(Large)]
    public async Task AStreamThatIsNotAtItsStart_IsUploadedFromItsPosition(int size)
    {
        await using var server = new StrictS3Server();
        using AmazonS3Client client = server.NewClient();
        var store = new Boto3ArtifactStore("b", client);
        byte[] content = Bytes(size), rest = content[500..];

        store.Write("memory", new MemoryStream(content) { Position = 500 });
        server.Objects["b/memory"].Should().Equal(rest);

        store.Write("network", new OneWay(content) { Skip = 500 });
        server.Objects["b/network"].Should().Equal(rest);

        string path = TempFile(content);
        try
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read) { Position = 500 };
            store.Write("file", file);
            server.Objects["b/file"].Should().Equal(rest);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    ///     A server that takes an upload and never answers held the trial forever (CLOUD-5). The store gives up after its limit and
    ///     tries again: twice, then the error says what happened.
    /// </summary>
    /// <param name="size">The artifact's size, in one request or in parts.</param>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    [DataRow(1000)]
    [DataRow(Large)]
    public async Task AnUploadWithoutAnAnswer_IsRepeated_AndGivenUpInTheEnd(int size)
    {
        using var log = new LogCapture();
        await using var server = new StrictS3Server { Faults = (r, n) => r.Method == "PUT" && n == 0 ? Fault.Silence : Fault.None };
        using AmazonS3Client client = server.NewClient();
        var store = new Boto3ArtifactStore("b", client) { Timeout = TimeSpan.FromSeconds(1) };
        byte[] content = Bytes(size);
        store.Write("a", new MemoryStream(content));
        server.Objects["b/a"].Should().Equal(content);
        log.Lines.Should().ContainSingle(l =>
            l == "The upload of artifact a to bucket b failed (no answer for 1 s). Trying again, attempt 2 of 3.");

        server.Faults = (_, _) => Fault.Silence;
        var clock = Stopwatch.StartNew();
        store.Invoking(s => s.Write("never", new MemoryStream(content))).Should().Throw<TimeoutException>()
            .WithMessage("The upload of artifact never to bucket b got no answer for 1 s.");
        clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(3)).And.BeLessThan(TimeSpan.FromSeconds(40));
        store.Invoking(s => s.Remove("never")).Should().Throw<TimeoutException>();
    }

    /// <summary>
    ///     A download that stands still or breaks half way goes on from where it was, and the file is complete (CLOUD-5). Without
    ///     an answer at all it is given up after three attempts.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    public async Task ADownloadThatStopsHalfWay_GoesOn()
    {
        using var log = new LogCapture();
        await using var server = new StrictS3Server
        {
            Faults = (_, n) => n switch { 0 => Fault.SilenceHalfWay, 1 => Fault.BreakHalfWay, 2 => Fault.Silence, _ => Fault.None },
        };
        using AmazonS3Client client = server.NewClient();
        var store = new Boto3ArtifactStore("b", client) { Timeout = TimeSpan.FromSeconds(1) };
        byte[] content = Bytes(3_000_000);
        server.Objects["b/a"] = content;

        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}");
        try
        {
            ArtifactFunctions.DownloadArtifact(store, path, "a");
            File.ReadAllBytes(path).Should().Equal(content);
        }
        finally
        {
            File.Delete(path);
        }
        server.Requests.Should().HaveCount(4);
        log.Lines.Where(l => l.StartsWith("The download of artifact a from bucket b failed (")).Should().HaveCount(3);

        server.Faults = (_, _) => Fault.Silence;
        store.Invoking(s => s.OpenReader("a")).Should().Throw<TimeoutException>();
        store.Invoking(s => s.OpenReader("missing")).Should().Throw<TimeoutException>();
        server.Faults = (_, _) => Fault.None;
        store.Invoking(s => s.OpenReader("missing")).Should().Throw<ArtifactNotFound>();
    }

    /// <summary>
    ///     When the artifact is replaced while its download is interrupted, the rest of the new version must not be joined to the
    ///     beginning of the old one. The failed download leaves no file.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    public async Task AnArtifactReplacedDuringItsDownload_IsAnError()
    {
        await using var server = new StrictS3Server();
        using AmazonS3Client client = server.NewClient();
        server.Objects["b/a"] = Bytes(1_000_000);
        server.Faults = (_, n) =>
        {
            if (n == 0)
                return Fault.BreakHalfWay;
            server.Objects["b/a"] = Bytes(1_000_001);
            return Fault.None;
        };
        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}");
        ((Action)(() => ArtifactFunctions.DownloadArtifact(new Boto3ArtifactStore("b", client), path, "a")))
            .Should().Throw<AmazonS3Exception>().Which.ErrorCode.Should().Be("PreconditionFailed");
        File.Exists(path).Should().BeFalse();
    }

    /// <summary>The limit has to be positive, or none.</summary>
    [TestMethod]
    public void ALimitOfZero_IsRefused()
    {
        using var client = new AmazonS3Client("k", "s", new AmazonS3Config { ServiceURL = "http://localhost:1" });
        var store = new Boto3ArtifactStore("b", client);
        store.Timeout.Should().Be(TimeSpan.FromSeconds(60));
        store.Invoking(s => s.Timeout = TimeSpan.Zero).Should().Throw<ArgumentOutOfRangeException>();
        store.Timeout = Timeout.InfiniteTimeSpan;
        new R2ArtifactStore(client, "b") { Timeout = TimeSpan.FromSeconds(5) }.Timeout.Should().Be(TimeSpan.FromSeconds(5));
    }

    /// <summary>A stream that can only be read once, like one from a network.</summary>
    /// <param name="content">Its content.</param>
    internal sealed class OneWay(byte[] content) : Stream
    {
        private readonly MemoryStream _inner = new(content);

        /// <summary>How many bytes somebody has read already.</summary>
        public int Skip
        {
            init => _inner.Position = value;
        }

        /// <inheritdoc />
        public override bool CanRead => true;

        /// <inheritdoc />
        public override bool CanSeek => false;

        /// <inheritdoc />
        public override bool CanWrite => false;

        /// <inheritdoc />
        public override long Length => throw new NotSupportedException();

        /// <inheritdoc />
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        /// <inheritdoc />
        public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);

        /// <inheritdoc />
        public override void Flush() { }

        /// <inheritdoc />
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        /// <inheritdoc />
        public override void SetLength(long value) => throw new NotSupportedException();

        /// <inheritdoc />
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

/// <summary>The streams and rules that the stores share, without a server.</summary>
[TestClass]
public class ArtifactTransferTests
{
    /// <summary>A store whose downloads break after some bytes, the first few times.</summary>
    /// <param name="content">The artifact.</param>
    /// <param name="failures">How many downloads break.</param>
    private sealed class BreakingStore(byte[] content, int failures) : IArtifactStore
    {
        /// <summary>How often an artifact was opened.</summary>
        public int Opened { get; private set; }

        /// <inheritdoc />
        public Stream OpenReader(string artifactId)
        {
            Opened++;
            return Opened <= failures ? new Breaking(content) : new MemoryStream(content);
        }

        /// <inheritdoc />
        public void Write(string artifactId, Stream contentBody) => throw new IOException("no space");

        /// <inheritdoc />
        public void Remove(string artifactId)
        {
        }

        private sealed class Breaking(byte[] content) : MemoryStream(content)
        {
            /// <inheritdoc />
            public override void CopyTo(Stream destination, int bufferSize)
            {
                destination.Write(ToArray(), 0, (int)Length / 2);
                throw new IOException("connection reset");
            }
        }
    }

    private static string NewPath() => Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}");

    /// <summary>
    ///     A failed download leaves nothing behind that looks like the artifact and blocks the next attempt; a file that was there
    ///     before is not touched.
    /// </summary>
    [TestMethod]
    public void AFailedDownload_LeavesNoFile()
    {
        string path = NewPath();
        var store = new BreakingStore(new byte[100], failures: 1);
        ((Action)(() => ArtifactFunctions.DownloadArtifact(store, path, "a"))).Should().Throw<IOException>().WithMessage("connection reset");
        File.Exists(path).Should().BeFalse();
        try
        {
            ArtifactFunctions.DownloadArtifact(store, path, "a");
            new FileInfo(path).Length.Should().Be(100);
            ((Action)(() => ArtifactFunctions.DownloadArtifact(store, path, "a"))).Should().Throw<NumSharp.FileExistsError>();
            File.Exists(path).Should().BeTrue();
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    ///     <see cref="Backoff" /> around a store repeats a download that breaks half way, too; before, it covered the opening only.
    /// </summary>
    [TestMethod]
    public void Backoff_RepeatsADownloadThatBreaksHalfWay()
    {
        byte[] content = Enumerable.Range(0, 1000).Select(i => (byte)i).ToArray();
        var store = new BreakingStore(content, failures: 2);
        string path = NewPath();
        try
        {
            ArtifactFunctions.DownloadArtifact(new Backoff(store, minDelay: 0.01, maxDelay: 0.02), path, "a");
            File.ReadAllBytes(path).Should().Equal(content);
            store.Opened.Should().Be(3);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    ///     What is written comes back, below and above the limit for memory; the temporary file is gone after the stream, and on
    ///     Unix nobody else can read it.
    /// </summary>
    [TestMethod]
    public void ASpooledStream_MovesToAFile_AndDeletesIt()
    {
        byte[] content = Enumerable.Range(0, 5000).Select(i => (byte)(i * 7)).ToArray();
        string[] before = Directory.GetFiles(Path.GetTempPath(), "optunasharp-*");
        using (var stream = new SpooledStream(inMemory: 2000))
        {
            stream.Write(content, 0, 2000);
            stream.OnDisk.Should().BeFalse();
            stream.Write(content.AsSpan(2000));
            stream.OnDisk.Should().BeTrue();
            stream.Flush();
            if (!OperatingSystem.IsWindows())
            {
                string file = Directory.GetFiles(Path.GetTempPath(), "optunasharp-*").Except(before).Single(f => new FileInfo(f).Length == 5000);
                File.GetUnixFileMode(file).Should().Be(UnixFileMode.UserRead | UnixFileMode.UserWrite);
            }
            stream.Length.Should().Be(5000);
            stream.Position = 0;
            using var copy = new MemoryStream();
            stream.CopyTo(copy);
            copy.ToArray().Should().Equal(content);

            stream.SetLength(0);
            stream.Position = 0;
            stream.Write(content.AsSpan(0, 10));
            stream.Length.Should().Be(10);
        }
        Directory.GetFiles(Path.GetTempPath(), "optunasharp-*").Except(before).Where(f => !f.EndsWith(".html")).Should().BeEmpty();
    }

    /// <summary>The rest of a stream behaves like a stream of its own, and leaves the caller's open.</summary>
    [TestMethod]
    public void TheRestOfAStream_BeginsAtZero()
    {
        var source = new MemoryStream(new byte[] { 0, 1, 2, 3, 4, 5 }) { Position = 2 };
        using (Stream rest = ArtifactTransfer.RestOf(source))
        {
            rest.Position.Should().Be(0);
            rest.Length.Should().Be(4);
            rest.ReadByte().Should().Be(2);
            rest.Seek(-1, SeekOrigin.End).Should().Be(3);
            rest.ReadByte().Should().Be(5);
            rest.Seek(1, SeekOrigin.Begin);
            rest.ReadByte().Should().Be(3);
            rest.Invoking(r => r.Seek(-5, SeekOrigin.Current)).Should().Throw<IOException>();
        }
        source.CanRead.Should().BeTrue();
    }
}
