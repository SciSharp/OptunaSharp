using System;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Threading.Tasks;
using Google;
using Google.Apis.Download;
using Google.Cloud.Storage.V1;
using OptunaSharp.Internal;

namespace OptunaSharp.Artifacts;

/// <summary>
///     An artifact backend for Google Cloud Storage (GCS).
///     Port of <c>optuna/artifacts/_gcs.py: GCSArtifactStore</c>.
///     (Marked <c>@experimental_class("3.4.0")</c> in Optuna.)
/// </summary>
/// <example>
///     <code>
///     var artifactStore = new GCSArtifactStore("my-bucket");
///     ArtifactFunctions.UploadArtifact(artifactStore, filePath, trial);
///     </code>
///     Before running, install the Google Cloud SDK and run
///     <c>gcloud auth application-default login</c> so the client can find credentials.
/// </example>
/// <remarks>
///     Google answers some requests with 429 or a 5xx code in normal operation and expects them to be repeated; its Python client
///     does that by itself, its .NET client does not. The store therefore tries every operation up to five times. An artifact
///     may be larger than 2 GB, and <see cref="ArtifactFunctions.DownloadArtifact" /> writes it straight to its file.
/// </remarks>
public class GCSArtifactStore : IArtifactStore, IArtifactDownload
{
    private const int Attempts = 5;

    private readonly string _bucketName;
    private readonly StorageClient _client;
    private TimeSpan _timeout = ArtifactTransfer.DefaultTimeout;

    /// <summary>Creates a GCS artifact store using a supplied client or Application Default Credentials.</summary>
    /// <param name="bucketName">The name of the bucket to store artifacts.</param>
    /// <param name="client">
    ///     A <see cref="StorageClient" /> to use for storage operations. If not specified, a new
    ///     one is created with default settings (Application Default Credentials).
    /// </param>
    public GCSArtifactStore(string bucketName, StorageClient? client = null)
    {
        _bucketName = bucketName;
        _client = client ?? StorageClient.Create();
    }

    /// <summary>
    ///     How long a download may stand still before it is given up and tried again: 60 seconds unless changed, as in
    ///     google-cloud-storage. <see cref="System.Threading.Timeout.InfiniteTimeSpan" /> waits forever.
    /// </summary>
    /// <remarks>
    ///     Counts from the last byte that arrived, so a large artifact on a slow line may take as long as it needs. An upload has the
    ///     time limit of the client's own requests, 100 seconds for each part of 10 MB unless the client was configured otherwise.
    ///     Set it before the store is used.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is zero or negative.</exception>
    public TimeSpan Timeout
    {
        get => _timeout;
        set => _timeout = ArtifactTransfer.CheckTimeout(value);
    }

    /// <summary>Downloads an artifact into an independent, seekable stream.</summary>
    /// <param name="artifactId">The GCS object name assigned to the artifact.</param>
    /// <returns>
    ///     A stream positioned at zero; the caller must dispose it. It is complete, and lies in memory up to 64 MB and in a
    ///     temporary file above that.
    /// </returns>
    /// <remarks>To get a file, use <see cref="ArtifactFunctions.DownloadArtifact" />, which needs neither.</remarks>
    /// <exception cref="ArtifactNotFound">GCS returns an HTTP 404 response.</exception>
    /// <exception cref="GoogleApiException">GCS rejects the download for another reason.</exception>
    /// <exception cref="TimeoutException">Nothing arrived within <see cref="Timeout" />, five times.</exception>
    /// <exception cref="IOException">The content does not match its checksum, or the temporary file cannot be written.</exception>
    public Stream OpenReader(string artifactId)
    {
        // Python downloads the whole blob (download_as_bytes) and wraps it in a BytesIO; mirror
        // that with a buffer of our own so the returned stream is seekable and self-contained.
        var body = new SpooledStream();
        try
        {
            Download(artifactId, body);
        }
        catch
        {
            body.Dispose();
            throw;
        }

        body.Seek(0, SeekOrigin.Begin);
        return body;
    }

    /// <summary>Downloads an artifact into a stream of the caller's, with the client's checksum over the whole content.</summary>
    /// <param name="artifactId">The GCS object name assigned to the artifact.</param>
    /// <param name="destination">An empty stream that can be written and truncated.</param>
    /// <exception cref="ArtifactNotFound">GCS returns an HTTP 404 response.</exception>
    /// <exception cref="GoogleApiException">GCS rejects the download for another reason.</exception>
    /// <exception cref="TimeoutException">Nothing arrived within <see cref="Timeout" />, five times.</exception>
    /// <exception cref="IOException">The content does not match its checksum, or the destination cannot be written.</exception>
    void IArtifactDownload.Download(string artifactId, Stream destination) => Download(artifactId, destination);

    /// <summary>Downloads an object, again from the start when the line goes silent; shared by both ways of reading an artifact.</summary>
    /// <param name="artifactId">The object's name.</param>
    /// <param name="destination">An empty stream that can be truncated, so that a second attempt does not append to the first.</param>
    /// <exception cref="ArtifactNotFound">GCS returns an HTTP 404 response.</exception>
    /// <exception cref="GoogleApiException">GCS rejects the download for another reason.</exception>
    /// <exception cref="TimeoutException">Nothing arrived within <see cref="Timeout" />, five times.</exception>
    /// <exception cref="IOException">The content does not match its checksum, or the destination cannot be written.</exception>
    private void Download(string artifactId, Stream destination)
    {
        try
        {
            ArtifactTransfer.Run($"The download of artifact {artifactId} from bucket {_bucketName}", _timeout, Attempts,
                watch => _client.DownloadObjectAsync(_bucketName, artifactId, destination,
                    // The client reports progress once per chunk. With its default of 10 MB a slow line would look like a
                    // silent one.
                    new DownloadObjectOptions { ChunkSize = 1024 * 1024 }, watch.Token, new Progress(watch)),
                MayPass,
                undo: () =>
                {
                    destination.SetLength(0);
                    destination.Position = 0;
                });
        }
        catch (GoogleApiException e) when (e.HttpStatusCode == HttpStatusCode.NotFound)
        {
            throw new ArtifactNotFound(
                $"Artifact storage with bucket: {_bucketName}, artifact_id: {artifactId} was not found", e);
        }
    }

    /// <summary>Uploads the source's bytes, from its current position on, to the artifact's GCS object.</summary>
    /// <param name="artifactId">The destination object name.</param>
    /// <param name="contentBody">
    ///     A readable source stream, owned and disposed by the caller. One that cannot seek is copied first, above 64 MB into a
    ///     temporary file, so that a failed upload can be repeated.
    /// </param>
    /// <exception cref="GoogleApiException">GCS rejects the upload.</exception>
    /// <exception cref="IOException">Reading the source stream fails.</exception>
    public void Write(string artifactId, Stream contentBody)
    {
        // Optuna calls blob.upload_from_string(data) (content_type defaults to text/plain in
        // google-cloud-storage). The stored object's content-type is not observable through the
        // IArtifactStore round-trip, so the port passes null and lets GCS default it — a
        // deliberate, invisible divergence.
        using Stream content = ArtifactTransfer.RestOf(contentBody);
        ArtifactTransfer.Run($"The upload of artifact {artifactId} to bucket {_bucketName}",
            System.Threading.Timeout.InfiniteTimeSpan, Attempts, // the client's own requests have a limit already
            watch => _client.UploadObjectAsync(_bucketName, artifactId, contentType: null, source: content,
                cancellationToken: watch.Token),
            MayPass, undo: () => content.Position = 0);
    }

    /// <summary>Deletes an artifact from GCS.</summary>
    /// <param name="artifactId">The object name to delete.</param>
    /// <exception cref="GoogleApiException">The object does not exist, or GCS rejects the request for another reason.</exception>
    public void Remove(string artifactId)
    {
        // Matches Optuna: delete_blob raises when the object is missing (google's NotFound). The
        // port lets the SDK's GoogleApiException propagate rather than mapping it to ArtifactNotFound.
        bool again = false;
        try
        {
            ArtifactTransfer.Run($"The deletion of artifact {artifactId} from bucket {_bucketName}",
                System.Threading.Timeout.InfiniteTimeSpan, Attempts,
                watch => _client.DeleteObjectAsync(_bucketName, artifactId, cancellationToken: watch.Token),
                MayPass, undo: () => again = true);
        }
        catch (GoogleApiException e) when (again && e.HttpStatusCode == HttpStatusCode.NotFound)
        {
            // Deleted by the attempt before, whose answer did not arrive.
        }
    }

    /// <summary>
    ///     Whether an operation may succeed when it is repeated: the codes that Google's documentation asks clients to repeat, a
    ///     broken connection, and the client's own time limit. Repeating is safe, because an artifact's name is used once.
    /// </summary>
    /// <param name="e">The failure.</param>
    /// <returns><c>true</c> when it is worth another attempt.</returns>
    private static bool MayPass(Exception e) => e switch
    {
        GoogleApiException google => (int)google.HttpStatusCode is 408 or 429 or 500 or 502 or 503 or 504,
        HttpRequestException or IOException or TaskCanceledException => true,
        _ => false,
    };

    /// <summary>Hands the client's progress on at once; <see cref="Progress{T}" /> would do it later, on another thread.</summary>
    /// <param name="watch">The download's watch.</param>
    private sealed class Progress(TransferWatch watch) : IProgress<IDownloadProgress>
    {
        /// <summary>Something arrived.</summary>
        /// <param name="value">Not needed.</param>
        public void Report(IDownloadProgress value) => watch.Moved();
    }
}
