using System;
using System.IO;
using OptunaSharp.Internal;
using Amazon.S3;

namespace OptunaSharp.Artifacts;

/// <summary>
///     An artifact backend for Cloudflare R2. <b>OptunaSharp extension</b> — Optuna itself ships no
///     R2 backend.
///
///     R2 exposes an S3-compatible API and Cloudflare publishes no official .NET SDK for it; their
///     guidance is to use the AWS S3 SDK against <c>https://&lt;accountId&gt;.r2.cloudflarestorage.com</c>.
///     This store therefore delegates to <see cref="Boto3ArtifactStore" /> (the
///     <c>OptunaSharp.Artifacts.S3</c> backend) with an S3 client pre-configured for the R2 endpoint, and
///     sends uploads the way R2 accepts them (<see cref="Boto3ArtifactStore.UnsignedPayload" />): R2 refuses the
///     AWS client's usual form with "STREAMING-AWS4-HMAC-SHA256-PAYLOAD-TRAILER not implemented".
/// </summary>
/// <example>
///     <code>
///     var artifactStore = new R2ArtifactStore(
///         accountId: "&lt;cloudflare-account-id&gt;",
///         accessKeyId: "&lt;r2-access-key-id&gt;",
///         secretAccessKey: "&lt;r2-secret-access-key&gt;",
///         bucketName: "my-bucket");
///     ArtifactFunctions.UploadArtifact(artifactStore, filePath, trial);
///     </code>
/// </example>
public class R2ArtifactStore : IArtifactStore, IArtifactRetryOwner
{
    private readonly Boto3ArtifactStore _inner;

    /// <summary>Build an R2 store from an account id and R2 S3-API-token credentials.</summary>
    /// <param name="accountId">The Cloudflare account id (the R2 endpoint subdomain).</param>
    /// <param name="accessKeyId">The R2 access key id.</param>
    /// <param name="secretAccessKey">The R2 secret access key.</param>
    /// <param name="bucketName">The name of the R2 bucket to store artifacts.</param>
    /// <param name="avoidBufCopy">Has no effect; see <see cref="Boto3ArtifactStore" />.</param>
    public R2ArtifactStore(
        string accountId,
        string accessKeyId,
        string secretAccessKey,
        string bucketName,
        bool avoidBufCopy = false)
        : this(CreateClient(accountId, accessKeyId, secretAccessKey), bucketName, avoidBufCopy)
    {
    }

    /// <summary>
    ///     Build an R2 store from a pre-configured S3 client — for full control over the endpoint,
    ///     credentials, or S3 config.
    /// </summary>
    /// <param name="client">An S3 client already configured for the R2 endpoint.</param>
    /// <param name="bucketName">The name of the R2 bucket to store artifacts.</param>
    /// <param name="avoidBufCopy">Has no effect; see <see cref="Boto3ArtifactStore" />.</param>
    public R2ArtifactStore(IAmazonS3 client, string bucketName, bool avoidBufCopy = false)
    {
        _inner = new Boto3ArtifactStore(bucketName, client, avoidBufCopy) { UnsignedPayload = true };
    }

    /// <inheritdoc cref="Boto3ArtifactStore.Timeout" />
    public TimeSpan Timeout
    {
        get => _inner.Timeout;
        set => _inner.Timeout = value;
    }

    /// <summary>Creates the AWS SDK client configured for the selected R2 account.</summary>
    /// <param name="accountId">The account identifier used in the endpoint hostname.</param>
    /// <param name="accessKeyId">The R2 access key identifier.</param>
    /// <param name="secretAccessKey">The R2 secret access key.</param>
    /// <returns>A client retained by the artifact store for its lifetime.</returns>
    private static AmazonS3Client CreateClient(string accountId, string accessKeyId, string secretAccessKey)
        => new(accessKeyId, secretAccessKey, BuildR2Config(accountId));

    /// <summary>
    ///     The <see cref="AmazonS3Config" /> for a Cloudflare R2 account: the account endpoint,
    ///     path-style addressing, and the SigV4 <c>"auto"</c> region R2 expects. Exposed to the test
    ///     suite so the endpoint format is pinned.
    /// </summary>
    /// <param name="accountId">The account identifier used in the endpoint hostname.</param>
    /// <returns>The endpoint, addressing mode, and signing region required by R2.</returns>
    internal static AmazonS3Config BuildR2Config(string accountId) => new()
    {
        ServiceURL = $"https://{accountId}.r2.cloudflarestorage.com",
        // R2 addresses buckets path-style off the account endpoint.
        ForcePathStyle = true,
        // R2 ignores the region, but the SigV4 signer needs one; Cloudflare's docs use "auto".
        AuthenticationRegion = "auto",
    };

    /// <inheritdoc cref="Boto3ArtifactStore.OpenReader" />
    public Stream OpenReader(string artifactId) => _inner.OpenReader(artifactId);

    /// <inheritdoc cref="Boto3ArtifactStore.Write" />
    public void Write(string artifactId, Stream contentBody) => _inner.Write(artifactId, contentBody);

    /// <inheritdoc cref="Boto3ArtifactStore.Remove" />
    public void Remove(string artifactId) => _inner.Remove(artifactId);
}
