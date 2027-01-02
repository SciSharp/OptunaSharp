using System;
using System.IO;
using System.Net;
using System.Net.Http.Headers;
using System.Threading;
using System.Threading.Tasks;
using Amazon.S3;
using Amazon.S3.Model;
using Amazon.S3.Transfer;
using OptunaSharp.Internal;

namespace OptunaSharp.Artifacts;

/// <summary>
///     An artifact backend for Amazon S3 (and S3-compatible object stores), backed by the AWS SDK
///     for .NET. Port of <c>optuna/artifacts/_boto3.py: Boto3ArtifactStore</c>.
///
///     The Python class is named after boto3 (the AWS SDK for Python); the C# port keeps the
///     <c>Boto3ArtifactStore</c> name so the two cross-reference, even though this package is
///     <c>OptunaSharp.Artifacts.S3</c> and it is built on the AWS SDK for .NET.
/// </summary>
/// <remarks>
///     An artifact is never held in memory as a whole, and one of 16 MB or more is sent in parts, which S3 requires above
///     5 GB; boto3 does the same. A server that falls silent is given up after <see cref="Timeout" /> and asked again, twice, and a
///     download goes on where it broke. Every other failure is repeated by the client itself, as its configuration says.
/// </remarks>
/// <example>
///     <code>
///     var artifactStore = new Boto3ArtifactStore("my-bucket");
///     // inside an objective:
///     ArtifactFunctions.UploadArtifact(artifactStore, filePath, trial);
///     </code>
/// </example>
public class Boto3ArtifactStore : IArtifactStore, IArtifactRetryOwner
{
    private readonly string _bucket;
    private readonly IAmazonS3 _client;
    private TimeSpan _timeout = ArtifactTransfer.DefaultTimeout;

    /// <summary>Creates an S3 artifact store using the supplied client or the AWS default client configuration.</summary>
    /// <param name="bucketName">The name of the bucket to store artifacts.</param>
    /// <param name="client">
    ///     An S3 client to use for storage operations. If not specified, a new
    ///     <see cref="AmazonS3Client" /> is created with the ambient AWS credentials/region
    ///     (the analog of Python <c>boto3.client("s3")</c>).
    /// </param>
    /// <param name="avoidBufCopy">
    ///     Has no effect, and is there so that code written after Optuna's signature compiles. Python's
    ///     <c>avoid_buf_copy</c> skips a copy that works around boto3 closing the source file object. The port never
    ///     lets the SDK close the caller's stream, so it makes no copy in the first place: until 1.2.0 it did by
    ///     default, which took two to three times the artifact's size in memory and failed above 2 GB.
    /// </param>
    public Boto3ArtifactStore(string bucketName, IAmazonS3? client = null, bool avoidBufCopy = false)
    {
        _bucket = bucketName;
        _client = client ?? RetryWindow.Poll(() => new AmazonS3Client(), RetryWindow.Transport);
    }

    /// <summary>
    ///     How long a transfer may stand still before it is given up and tried again, three times in all: 60 seconds unless
    ///     changed, as in boto3. <see cref="System.Threading.Timeout.InfiniteTimeSpan" /> waits as long as the client does, which
    ///     by default is forever.
    /// </summary>
    /// <remarks>
    ///     Counts from the last byte that moved, so a large artifact on a slow line may take as long as it needs. Set it before the
    ///     store is used.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is zero or negative.</exception>
    public TimeSpan Timeout
    {
        get => _timeout;
        set => _timeout = ArtifactTransfer.CheckTimeout(value);
    }

    /// <summary>
    ///     Sends uploads in the plain form that every S3-compatible server knows: the content is neither signed in chunks nor
    ///     followed by a checksum. Set it when a server refuses uploads with an error that names <c>STREAMING-…-PAYLOAD</c> or
    ///     <c>…-TRAILER</c>. <c>false</c> by default, which is right for Amazon S3; the R2 store sets it by itself.
    /// </summary>
    /// <remarks>
    ///     Over HTTPS the content stays protected on its way by the connection. Over plain HTTP the content is still signed, only the
    ///     checksum at its end is left out.
    /// </remarks>
    public bool UnsignedPayload { get; set; }

    /// <summary>Opens the S3 object for reading.</summary>
    /// <param name="artifactId">The object key assigned to the artifact.</param>
    /// <returns>
    ///     A stream that reads from the network, front to back; the caller must dispose it after reading. When the connection
    ///     breaks or stands still, it goes on from where it was with a new request for the rest of the same version.
    /// </returns>
    /// <exception cref="ArtifactNotFound">S3 reports a missing key or an HTTP 404 response.</exception>
    /// <exception cref="AmazonS3Exception">S3 rejects the download for another reason, such as authorization or a service failure.</exception>
    /// <exception cref="TimeoutException">The server did not answer within <see cref="Timeout" />, three times.</exception>
    public Stream OpenReader(string artifactId)
    {
        string? version = null;
        long? length = null;
        try
        {
            return new ResumingDownload($"The download of artifact {artifactId} from bucket {_bucket}", _timeout,
                async (position, stop) =>
                {
                    var request = new GetObjectRequest { BucketName = _bucket, Key = artifactId };
                    if (position > 0)
                    {
                        if (string.IsNullOrEmpty(version))
                            throw new InvalidOperationException("The interrupted object has no version to resume.");
                        request.ByteRange = new ByteRange(FormattableString.Invariant($"bytes={position}-"));
                        request.EtagToMatch = version; // two halves of different versions would be worse than an error
                    }
                    GetObjectResponse response = await _client.GetObjectAsync(request, stop).ConfigureAwait(false);
                    if (position == 0)
                    {
                        version = response.ETag;
                        length = response.ContentLength > 0 ? response.ContentLength : null;
                    }
                    else if (response.ETag != version ||
                             !ContentRangeHeaderValue.TryParse(response.ContentRange, out var range) ||
                             range.Unit != "bytes" || range.From != position || range.Length is null ||
                             range.To != range.Length - 1 || (length is not null && range.Length != length))
                    {
                        response.Dispose();
                        throw new InvalidOperationException("The resumed object version or range differs from the original.");
                    }
                    else
                        length ??= range.Length;
                    return (response.ResponseStream, length);
                }, MayPass);
        }
        catch (AmazonS3Exception e) when (IsNotFoundError(e))
        {
            throw new ArtifactNotFound(
                $"Artifact storage with bucket: {_bucket}, artifact_id: {artifactId} was not found", e);
        }
    }

    /// <summary>Uploads bytes from the source's current position, replacing an existing object with the same key.</summary>
    /// <param name="artifactId">The destination object key.</param>
    /// <param name="contentBody">
    ///     The readable source stream, which remains owned by the caller. A file opened for reading is sent in ten parts at once
    ///     when it is large; any other stream one part after the other. A stream that cannot seek is copied first, above 64 MB
    ///     into a temporary file.
    /// </param>
    /// <exception cref="AmazonS3Exception">S3 rejects the upload.</exception>
    /// <exception cref="TimeoutException">The server did not answer within <see cref="Timeout" />, three times.</exception>
    /// <exception cref="IOException">Reading the source stream fails.</exception>
    /// <exception cref="System.ObjectDisposedException">The source stream has already been disposed.</exception>
    /// <exception cref="System.NotSupportedException">The source stream does not support reading.</exception>
    public void Write(string artifactId, Stream contentBody)
    {
        using Stream content = ArtifactTransfer.RestOf(contentBody);
        bool retry = false;
        ArtifactTransfer.Run($"The upload of artifact {artifactId} to bucket {_bucket}", _timeout, 3,
            watch => Upload(artifactId, content, watch, retry), MayPass,
            undo: () => { content.Position = 0; retry = true; });
    }

    /// <summary>Makes one attempt at an upload.</summary>
    /// <param name="artifactId">The destination object key.</param>
    /// <param name="content">The content, at its start.</param>
    /// <param name="watch">Gets the progress, and cancels the attempt when there is none.</param>
    /// <param name="retry">Require an empty key on another attempt.</param>
    /// <returns>The upload.</returns>
    private async Task Upload(string artifactId, Stream content, TransferWatch watch, bool retry)
    {
        // Without a signature the content needs the protection of HTTPS, and the client insists on it.
        bool unsigned = UnsignedPayload, unsignedContent = unsigned && !IsPlainHttp();
        if (content.Length < PartsFrom)
        {
            var single = new PutObjectRequest
            {
                BucketName = _bucket,
                Key = artifactId,
                ContentType = Neutral,
                InputStream = content,
                // Never let the SDK dispose the caller's stream. This is the .NET-side answer to boto3 issue #929.
                AutoCloseStream = false,
                AutoResetStreamPosition = false,
            };
            if (retry)
                single.IfNoneMatch = "*";
            if (unsigned)
                (single.DisableDefaultChecksumValidation, single.DisablePayloadSigning) = (true, unsignedContent);
            single.StreamTransferProgress += (_, _) => watch.Moved();
            await _client.PutObjectAsync(single, watch.Token).ConfigureAwait(false);
            return;
        }

        var request = new TransferUtilityUploadRequest { BucketName = _bucket, Key = artifactId, ContentType = Neutral };
        if (retry)
            request.IfNoneMatch = "*";
        if (!retry && FileToRead(content) is { } path)
            request.FilePath = path;
        else
            (request.InputStream, request.AutoCloseStream, request.AutoResetStreamPosition) = (content, false, false);
        if (unsigned)
            (request.DisableDefaultChecksumValidation, request.DisablePayloadSigning) = (true, unsignedContent);
        request.UploadProgressEvent += (_, progress) =>
        {
            // S3 needs minutes to put a very large artifact's parts together, and nothing moves meanwhile.
            if (progress.TransferredBytes >= progress.TotalBytes
                && _timeout != System.Threading.Timeout.InfiniteTimeSpan && _timeout < Assembling)
                watch.Allow(Assembling);
            else
                watch.Moved();
        };
        using var transfer = new TransferUtility(_client, new TransferUtilityConfig { MinSizeBeforePartUpload = PartsFrom });
        await transfer.UploadAsync(request, watch.Token).ConfigureAwait(false);
    }

    /// <summary>
    ///     The content type of every object. The artifact's own type is in the study; the client would guess one from the file's
    ///     name otherwise, and a browser would run an uploaded HTML page.
    /// </summary>
    private const string Neutral = "application/octet-stream";

    /// <summary>The size from which an artifact is sent in parts: the AWS client's own default.</summary>
    private const long PartsFrom = 16 * 1024 * 1024;

    /// <summary>How long S3 may take to put the parts together once the last one has arrived.</summary>
    private static readonly TimeSpan Assembling = TimeSpan.FromMinutes(10);

    /// <summary>
    ///     The path of the file behind a stream, when the upload may open it a second time: with a path the client reads several
    ///     parts at once, each through a handle of its own, and with a stream one after the other.
    /// </summary>
    /// <param name="content">The content to upload.</param>
    /// <returns>The path, or null to upload the stream.</returns>
    private static string? FileToRead(Stream content)
    {
        // A file that is also written to may hold changes that are not on the disk yet.
        if (content is not StreamRest { Start: 0, Source: FileStream { CanWrite: false } file })
            return null;
        try
        {
            using var second = File.OpenHandle(file.Name);
            // On Unix the name may lead to another file by now, or to none.
            return RandomAccess.GetLength(second) == file.Length ? file.Name : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return null; // opened for this stream alone, or not by a name
        }
    }

    /// <summary>Whether the client talks to its server without encryption, as to a test server or one inside a cluster.</summary>
    /// <returns><c>false</c> when it cannot be told.</returns>
    private bool IsPlainHttp()
        => _client.Config is { } config
           && (config.ServiceURL?.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ?? config.UseHttp);

    /// <summary>Deletes the object; an already absent key is treated as success by S3.</summary>
    /// <param name="artifactId">The object key to delete.</param>
    /// <exception cref="AmazonS3Exception">S3 rejects the delete request.</exception>
    /// <exception cref="TimeoutException">The server did not answer within <see cref="Timeout" />, three times.</exception>
    public void Remove(string artifactId)
    {
        // S3 delete_object is idempotent — deleting a missing key succeeds (no ArtifactNotFound),
        // matching boto3's behavior.
        ArtifactTransfer.Delete($"The deletion of artifact {artifactId} from bucket {_bucket}", _timeout, 3,
            stop => _client.DeleteObjectAsync(new DeleteObjectRequest { BucketName = _bucket, Key = artifactId }, stop),
            stop => _client.GetObjectMetadataAsync(new GetObjectMetadataRequest { BucketName = _bucket, Key = artifactId }, stop),
            e => e is AmazonS3Exception s3 && IsNotFoundError(s3), MayPass);
    }

    /// <summary>Recognizes transient service or transport errors.</summary>
    /// <param name="e">The failure.</param>
    /// <returns>Whether a guarded retry or status check may succeed.</returns>
    private static bool MayPass(Exception e)
        => e is AmazonS3Exception s3 ? RetryWindow.RetryableStatus((int)s3.StatusCode) ||
           (s3.StatusCode == 0 && s3.InnerException is { } cause && RetryWindow.Transport(cause)) : RetryWindow.Transport(e);

    /// <summary>Port of <c>optuna/artifacts/_boto3.py: _is_not_found_error</c>.</summary>
    /// <param name="e">The SDK failure to classify.</param>
    /// <returns>Whether the error denotes a missing artifact.</returns>
    private static bool IsNotFoundError(AmazonS3Exception e) =>
        e.ErrorCode == "NoSuchKey" || e.StatusCode == HttpStatusCode.NotFound;
}
