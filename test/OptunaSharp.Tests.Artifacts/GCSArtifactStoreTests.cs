using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using Google;
using Google.Apis.Download;
using Google.Apis.Upload;
using Google.Cloud.Storage.V1;
using Moq;
using OptunaSharp.Artifacts;

namespace OptunaSharp.Tests.Artifacts;

/// <summary>
///     Unit tests for the GCS backend (<see cref="GCSArtifactStore" />), driven by a mocked
///     <see cref="StorageClient" />. Covers success, the not-found mapping, error propagation, upload
///     delegation, the Optuna-faithful "remove of a missing object raises" behavior, and what is
///     repeated. Live round-trips are in <see cref="GcsIntegrationTests" /> (fake-gcs-server).
/// </summary>
[TestClass]
public class GCSArtifactStoreTests
{
    [TestMethod]
    public void TransientObject_GcsDoesNotDeleteAReplacement()
    {
        var client = new Mock<StorageClient>();
        client.SetupSequence(c => c.DeleteObjectAsync("b", "a", It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()))
            .ThrowsAsync(GcsError(HttpStatusCode.GatewayTimeout)).Returns(Task.CompletedTask);
        client.Setup(c => c.GetObjectAsync("b", "a", It.IsAny<GetObjectOptions>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new Google.Apis.Storage.v1.Data.Object { Generation = 42 });
        Assert.ThrowsExactly<InvalidOperationException>(() => new GCSArtifactStore("b", client.Object).Remove("a"));
        client.Verify(c => c.DeleteObjectAsync("b", "a", It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()), Times.Once);
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void TransientTransfer_SilenceBoundAppliesToMutations(bool upload)
    {
        var client = new Mock<StorageClient>();
        int attempts = 0;
        async Task Wait(CancellationToken token)
        {
            if (Interlocked.Increment(ref attempts) == 1)
                await Task.Delay(2400, token);
        }
        client.Setup(c => c.UploadObjectAsync("bucket", "item", null, It.IsAny<Stream>(),
                It.IsAny<UploadObjectOptions>(), It.IsAny<CancellationToken>(), It.IsAny<IProgress<IUploadProgress>>()))
            .Returns(async (string _, string _, string _, Stream source, UploadObjectOptions _, CancellationToken stop,
                IProgress<IUploadProgress> _) =>
            {
                Assert.AreEqual(23, source.ReadByte());
                await Wait(stop);
                return new Google.Apis.Storage.v1.Data.Object();
            });
        client.Setup(c => c.DeleteObjectAsync("bucket", "item", It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()))
            .Returns((string _, string _, DeleteObjectOptions _, CancellationToken stop) => Wait(stop));
        client.Setup(c => c.GetObjectAsync("bucket", "item", It.IsAny<GetObjectOptions>(), It.IsAny<CancellationToken>()))
            .Returns(() =>
            {
                attempts++;
                throw GcsError(HttpStatusCode.NotFound);
            });
        var store = new GCSArtifactStore("bucket", client.Object) { Timeout = TimeSpan.FromMilliseconds(150) };
        using var body = new MemoryStream([23]);
        if (upload)
            store.Write("item", body);
        else
            store.Remove("item");
        Assert.AreEqual(2, attempts);
    }

    [TestMethod]
    public void TransientTransfer_DoesNotReuseAStreamStillInUse()
    {
        int attempts = 0;
        using var release = new CancellationTokenSource();
        var store = new GCSArtifactStore("bucket", Downloads(async (_, output, _) =>
        {
            if (Interlocked.Increment(ref attempts) == 1)
                await Task.Delay(TimeSpan.FromSeconds(10), release.Token);
            else
                output.WriteByte(99);
        }).Object) { Timeout = TimeSpan.FromMilliseconds(90) };
        try
        {
            Assert.ThrowsExactly<TimeoutException>(() => store.OpenReader("item").Dispose());
            Assert.AreEqual(1, attempts);
        }
        finally { release.Cancel(); }
    }

    [TestMethod]
    public void TransientTransfer_ExplicitCancellationStopsBackoff()
    {
        using var stop = new CancellationTokenSource();
        using var scope = OptunaSharp.Internal.OutageWatch.UseStopToken(stop.Token);
        int attempts = 0;
        var store = new GCSArtifactStore("bucket", Downloads((_, _, _) =>
        {
            if (++attempts == 1)
            {
                stop.Cancel();
                throw new TaskCanceledException();
            }
            return Task.CompletedTask;
        }).Object);
        Assert.Throws<OperationCanceledException>(() => store.OpenReader("item").Dispose());
        Assert.AreEqual(1, attempts);
    }

    private static GoogleApiException GcsError(HttpStatusCode status)
        => new("storage", "err") { HttpStatusCode = status };

    /// <summary>A client whose downloads do what a function says.</summary>
    /// <param name="download">Gets the number of the call, from 0, the destination and the cancellation token.</param>
    /// <returns>The mocked client.</returns>
    private static Mock<StorageClient> Downloads(Func<int, Stream, CancellationToken, Task> download)
    {
        int calls = 0;
        var client = new Mock<StorageClient>();
        client.Setup(c => c.DownloadObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<Stream>(),
                  It.IsAny<DownloadObjectOptions>(), It.IsAny<CancellationToken>(), It.IsAny<IProgress<IDownloadProgress>>()))
              .Returns(async (string _, string _, Stream destination, DownloadObjectOptions _, CancellationToken stop,
                  IProgress<IDownloadProgress> _) =>
              {
                  await download(calls++, destination, stop);
                  return new Google.Apis.Storage.v1.Data.Object();
              });
        return client;
    }

    private static Mock<StorageClient> DownloadThrows(GoogleApiException ex) => Downloads((_, _, _) => throw ex);

    [TestMethod]
    public void OpenReader_ReturnsContent_OnSuccess()
    {
        byte[] data = { 4, 5, 6 };
        var store = new GCSArtifactStore("bucket", Downloads((_, destination, _) =>
        {
            destination.Write(data, 0, data.Length);
            return Task.CompletedTask;
        }).Object);

        using var reader = store.OpenReader("art-1");
        reader.CanSeek.Should().BeTrue("Python hands out a BytesIO");
        using var ms = new MemoryStream();
        reader.CopyTo(ms);

        ms.ToArray().Should().Equal(data);
    }

    /// <summary>
    ///     Google answers some requests with 429 or a 5xx code and expects them to be repeated, which its .NET client does not do: one
    ///     of them used to end the worker (CLOUD-9). What a failed attempt has written is taken back.
    /// </summary>
    /// <param name="status">The code.</param>
    [TestMethod]
    [DataRow(HttpStatusCode.RequestTimeout)]
    [DataRow(HttpStatusCode.TooManyRequests)]
    [DataRow(HttpStatusCode.InternalServerError)]
    [DataRow(HttpStatusCode.BadGateway)]
    [DataRow(HttpStatusCode.ServiceUnavailable)]
    [DataRow(HttpStatusCode.GatewayTimeout)]
    public void APassingFailure_IsRepeated(HttpStatusCode status)
    {
        byte[] data = { 4, 5, 6 }, uploaded = Array.Empty<byte>();
        int uploads = 0, deletions = 0;
        var client = Downloads((call, destination, _) =>
        {
            destination.Write(call == 0 ? new byte[] { 9, 9, 9, 9, 9 } : data);
            return call == 0 ? throw GcsError(status) : Task.CompletedTask;
        });
        client.Setup(c => c.UploadObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<string>(), It.IsAny<Stream>(),
                  It.IsAny<UploadObjectOptions>(), It.IsAny<CancellationToken>(), It.IsAny<IProgress<IUploadProgress>>()))
              .Returns((string _, string _, string _, Stream source, UploadObjectOptions _, CancellationToken _,
                  IProgress<IUploadProgress> _) =>
              {
                  using var copy = new MemoryStream();
                  source.CopyTo(copy);
                  uploaded = copy.ToArray();
                  return uploads++ == 0 ? throw GcsError(status) : Task.FromResult(new Google.Apis.Storage.v1.Data.Object());
              });
        client.Setup(c => c.DeleteObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()))
              .Returns(() => throw GcsError(deletions++ == 0 ? status : HttpStatusCode.NotFound));
        client.Setup(c => c.GetObjectAsync("bucket", "a", It.IsAny<GetObjectOptions>(), It.IsAny<CancellationToken>()))
              .ThrowsAsync(GcsError(HttpStatusCode.NotFound));
        var store = new GCSArtifactStore("bucket", client.Object);

        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}");
        try
        {
            ArtifactFunctions.DownloadArtifact(store, path, "a");
            File.ReadAllBytes(path).Should().Equal(data);
        }
        finally
        {
            File.Delete(path);
        }

        store.Write("a", new MemoryStream(new byte[] { 0, 1, 2, 3 }) { Position = 1 });
        uploaded.Should().Equal(new byte[] { 1, 2, 3 }, "the source is read again from where it was");
        uploads.Should().Be(2);

        store.Invoking(s => s.Remove("a")).Should().NotThrow("the first attempt deleted it, and only its answer was an error");
        deletions.Should().Be(1, "only a read can safely establish the outcome of the delete");
        client.Verify(c => c.GetObjectAsync("bucket", "a", It.IsAny<GetObjectOptions>(), It.IsAny<CancellationToken>()), Times.Once);
        client.Verify(c => c.UploadObjectAsync("bucket", "a", null, It.IsAny<Stream>(),
            It.Is<UploadObjectOptions>(o => o != null && o.IfGenerationMatch == 0), It.IsAny<CancellationToken>(),
            It.IsAny<IProgress<IUploadProgress>>()), Times.Once);
    }

    /// <summary>A broken connection and the client's own time limit are repeated; five attempts are made in all.</summary>
    [TestMethod]
    public void ABrokenConnection_IsRepeated_FiveTimesInAll()
    {
        int calls = 0;
        var store = new GCSArtifactStore("bucket", Downloads((call, _, _) =>
        {
            calls++;
            throw call % 2 == 0 ? new HttpRequestException("connection refused") : new TaskCanceledException("100 seconds");
        }).Object);
        store.Invoking(s => s.OpenReader("a")).Should().Throw<HttpRequestException>();
        calls.Should().Be(5);
    }

    /// <summary>A download that stands still is given up after the store's limit and made again (CLOUD-5).</summary>
    [TestMethod]
    public void ASilentDownload_IsRepeated()
    {
        using var log = new LogCapture();
        var store = new GCSArtifactStore("bucket", Downloads(async (call, destination, stop) =>
        {
            destination.WriteByte((byte)call);
            if (call == 0)
                await Task.Delay(Timeout.Infinite, stop);
        }).Object) { Timeout = TimeSpan.FromSeconds(0.5) };
        using (Stream reader = store.OpenReader("a"))
        {
            reader.Length.Should().Be(1);
            reader.ReadByte().Should().Be(1);
        }
        log.Lines.Should().Contain("The download of artifact a from bucket bucket failed (no answer for 0.5 s). Trying again, attempt 2 of 5.");
    }

    /// <summary>
    ///     An artifact above the limit for memory comes through a temporary file, which is gone with the stream. Above 2 GB the
    ///     download used to fail (CLOUD-3); here 70 MB have to do.
    /// </summary>
    [TestMethod]
    public void ALargeArtifact_IsNotKeptInMemory()
    {
        var chunk = new byte[1024 * 1024];
        var store = new GCSArtifactStore("bucket", Downloads((_, destination, _) =>
        {
            for (int i = 0; i < 70; i++)
            {
                chunk[0] = (byte)i;
                destination.Write(chunk);
            }
            return Task.CompletedTask;
        }).Object);
        using Stream reader = store.OpenReader("a");
        reader.Should().BeOfType<OptunaSharp.Internal.SpooledStream>().Which.OnDisk.Should().BeTrue();
        reader.Length.Should().Be(70L * chunk.Length);
        reader.Position = 69L * chunk.Length;
        reader.ReadByte().Should().Be(69);
    }

    [TestMethod]
    public void OpenReader_NotFound_ThrowsArtifactNotFound()
    {
        var store = new GCSArtifactStore("bucket", DownloadThrows(GcsError(HttpStatusCode.NotFound)).Object);

        Action act = () => store.OpenReader("missing");

        act.Should().Throw<ArtifactNotFound>();
    }

    [TestMethod]
    public void OpenReader_OtherError_Propagates()
    {
        var store = new GCSArtifactStore("bucket", DownloadThrows(GcsError(HttpStatusCode.Forbidden)).Object);

        Action act = () => store.OpenReader("x");

        act.Should().Throw<GoogleApiException>();
    }

    [TestMethod]
    public void Write_DelegatesToUploadObject_WithNullContentType()
    {
        var client = new Mock<StorageClient>();
        client.Setup(c => c.UploadObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<string>(), It.IsAny<Stream>(),
                          It.IsAny<UploadObjectOptions>(), It.IsAny<CancellationToken>(), It.IsAny<IProgress<IUploadProgress>>()))
              .ReturnsAsync(new Google.Apis.Storage.v1.Data.Object());
        var store = new GCSArtifactStore("bucket", client.Object);

        store.Write("art-2", new MemoryStream(new byte[] { 1, 2, 3 }));

        client.Verify(c => c.UploadObjectAsync("bucket", "art-2", null, It.IsAny<Stream>(),
            It.IsAny<UploadObjectOptions>(), It.IsAny<CancellationToken>(), It.IsAny<IProgress<IUploadProgress>>()), Times.Once);
    }

    [TestMethod]
    public void Remove_DelegatesToDeleteObject()
    {
        var client = new Mock<StorageClient>();
        client.Setup(c => c.DeleteObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()))
              .Returns(Task.CompletedTask);
        var store = new GCSArtifactStore("bucket", client.Object);

        store.Remove("art-3");

        client.Verify(c => c.DeleteObjectAsync("bucket", "art-3", It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()), Times.Once);
    }

    [TestMethod]
    public void Remove_MissingObject_PropagatesGoogleApiException()
    {
        // Matches Optuna's _gcs.py: delete_blob raises when the object is missing — the port does NOT
        // map it to ArtifactNotFound.
        var client = new Mock<StorageClient>();
        client.Setup(c => c.DeleteObjectAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<DeleteObjectOptions>(), It.IsAny<CancellationToken>()))
              .ThrowsAsync(GcsError(HttpStatusCode.NotFound));
        var store = new GCSArtifactStore("bucket", client.Object);

        Action act = () => store.Remove("missing");

        act.Should().Throw<GoogleApiException>();
    }
}
