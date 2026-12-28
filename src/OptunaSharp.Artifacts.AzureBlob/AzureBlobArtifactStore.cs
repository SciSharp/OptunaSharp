using System;
using System.IO;
using Azure;
using Azure.Core;
using Azure.Identity;
using Azure.Storage.Blobs;
using Azure.Storage.Blobs.Models;
using System.Net.Http.Headers;
using System.Threading.Tasks;
using OptunaSharp.Internal;

namespace OptunaSharp.Artifacts;

/// <summary>
///     An artifact backend for Azure Blob Storage. <b>OptunaSharp extension</b> — Optuna itself
///     ships no Azure backend. Backed by <c>Azure.Storage.Blobs</c>.
///
///     A blob container is the analog of an S3/GCS bucket. Three construction paths are offered:
///     a caller-supplied <see cref="BlobContainerClient" /> (the analog of Optuna's "pass your own
///     client"), a storage connection string, and a service endpoint with a Microsoft Entra ID
///     credential.
/// </summary>
/// <example>
///     <code>
///     var artifactStore = new AzureBlobArtifactStore(connectionString, "my-container");
///     ArtifactFunctions.UploadArtifact(artifactStore, filePath, trial);
///     </code>
/// </example>
public class AzureBlobArtifactStore : IArtifactStore, IArtifactRetryOwner
{
    private readonly BlobContainerClient _container;
    private TimeSpan _timeout = ArtifactTransfer.DefaultTimeout;

    /// <summary>Time limit for a request or stalled read. Defaults to sixty seconds.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The supplied timeout is invalid.</exception>
    public TimeSpan Timeout
    {
        get => _timeout;
        set => _timeout = ArtifactTransfer.CheckTimeout(value);
    }

    /// <summary>Use a caller-supplied container client (full control over auth and configuration).</summary>
    /// <param name="container">The container client retained for subsequent requests.</param>
    public AzureBlobArtifactStore(BlobContainerClient container)
    {
        _container = container;
    }

    /// <summary>Connect with a storage account connection string.</summary>
    /// <param name="connectionString">An Azure Storage connection string.</param>
    /// <param name="containerName">The name of the blob container to store artifacts.</param>
    public AzureBlobArtifactStore(string connectionString, string containerName)
    {
        _container = new BlobServiceClient(connectionString).GetBlobContainerClient(containerName);
    }

    /// <summary>
    ///     Connect to a blob service endpoint with a Microsoft Entra ID credential. When
    ///     <paramref name="credential" /> is <c>null</c> a <see cref="DefaultAzureCredential" /> is
    ///     used (managed identity, environment, Azure CLI, ... — the analog of GCS Application
    ///     Default Credentials / boto3's default credential chain).
    /// </summary>
    /// <param name="serviceUri">The blob service endpoint, e.g. <c>https://&lt;account&gt;.blob.core.windows.net</c>.</param>
    /// <param name="containerName">The name of the blob container to store artifacts.</param>
    /// <param name="credential">A token credential; defaults to <see cref="DefaultAzureCredential" />.</param>
    public AzureBlobArtifactStore(Uri serviceUri, string containerName, TokenCredential? credential = null)
    {
        var service = new BlobServiceClient(serviceUri, credential ?? new DefaultAzureCredential());
        _container = service.GetBlobContainerClient(containerName);
    }

    /// <summary>Opens a streaming download of the artifact blob.</summary>
    /// <param name="artifactId">The blob name assigned to the artifact.</param>
    /// <returns>The download stream, which the caller must dispose.</returns>
    /// <exception cref="ArtifactNotFound">Azure returns HTTP 404 for the blob or container.</exception>
    /// <exception cref="RequestFailedException">Azure rejects the request for another reason.</exception>
    public Stream OpenReader(string artifactId)
    {
        BlobClient blob = _container.GetBlobClient(artifactId);
        ETag? version = null;
        long? length = null;
        try
        {
            return new ResumingDownload($"The download of artifact {artifactId} from container {_container.Name}",
                _timeout, (position, stop) =>
                {
                    var options = new BlobDownloadOptions();
                    if (position > 0)
                    {
                        if (version is null)
                            throw new InvalidOperationException("The interrupted blob has no version to resume.");
                        options.Range = new HttpRange(position);
                        options.Conditions = new BlobRequestConditions { IfMatch = version };
                    }
                    var response = blob.DownloadStreaming(options, stop).Value;
                    try
                    {
                        var details = response.Details;
                        if (position > 0 && (details.ETag != version ||
                            !ContentRangeHeaderValue.TryParse(details.ContentRange, out var range) ||
                            range.From != position || range.Length != length || range.To != length - 1))
                            throw new InvalidOperationException("The resumed blob version or range differs from the original.");
                        if (position == 0)
                        {
                            version = details.ETag == default ? null : details.ETag;
                            length = details.ContentLength;
                        }
                        return Task.FromResult((response.Content, length));
                    }
                    catch
                    {
                        response.Dispose();
                        throw;
                    }
                }, MayPass);
        }
        catch (RequestFailedException e) when (e.Status == 404)
        {
            throw new ArtifactNotFound(
                $"Artifact storage with container: {_container.Name}, artifact_id: {artifactId} was not found", e);
        }
    }

    /// <summary>Uploads source bytes, overwriting a blob that already uses the artifact name.</summary>
    /// <param name="artifactId">The destination blob name.</param>
    /// <param name="contentBody">The readable source stream; its lifetime remains the caller's responsibility.</param>
    /// <exception cref="RequestFailedException">Azure rejects the upload.</exception>
    /// <exception cref="IOException">Reading the source stream fails.</exception>
    public void Write(string artifactId, Stream contentBody)
    {
        BlobClient blob = _container.GetBlobClient(artifactId);
        using Stream content = ArtifactTransfer.RestOf(contentBody);
        bool retry = false;
        ArtifactTransfer.Run($"The upload of artifact {artifactId} to container {_container.Name}", _timeout, 3,
            watch =>
            {
                if (!retry)
                    blob.Upload(content, overwrite: true, watch.Token);
                else
                    blob.Upload(content, new BlobUploadOptions
                    {
                        Conditions = new BlobRequestConditions { IfNoneMatch = ETag.All }
                    }, watch.Token);
                return Task.CompletedTask;
            }, MayPass, () => { content.Position = 0; retry = true; });
    }

    /// <summary>Deletes the artifact blob.</summary>
    /// <param name="artifactId">The blob name to delete.</param>
    /// <exception cref="ArtifactNotFound">Azure returns HTTP 404 for the blob or container.</exception>
    /// <exception cref="RequestFailedException">Azure rejects the delete request for another reason.</exception>
    public void Remove(string artifactId)
    {
        BlobClient blob = _container.GetBlobClient(artifactId);
        try
        {
            ArtifactTransfer.Delete($"The deletion of artifact {artifactId} from container {_container.Name}", _timeout, 3,
                stop => { blob.Delete(cancellationToken: stop); return Task.CompletedTask; },
                stop => { blob.GetProperties(cancellationToken: stop); return Task.CompletedTask; },
                e => e is RequestFailedException { Status: 404 }, MayPass);
        }
        catch (RequestFailedException e) when (e.Status == 404)
        {
            throw new ArtifactNotFound(
                $"Artifact storage with container: {_container.Name}, artifact_id: {artifactId} was not found", e);
        }
    }

    /// <summary>Classifies service responses and underlying transport errors.</summary>
    /// <param name="failure">The failed request.</param>
    /// <returns>Whether the service may recover.</returns>
    private static bool MayPass(Exception failure) => failure is RequestFailedException failed
        ? RetryWindow.RetryableStatus(failed.Status) : RetryWindow.Transport(failure);
}
