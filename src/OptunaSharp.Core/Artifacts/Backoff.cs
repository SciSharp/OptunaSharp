using System;
using System.Globalization;
using System.IO;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Artifacts;

/// <summary>
///     Exponential backoff for replay-safe custom stores. Built-in stores own their
///     recovery so an exhausted request cannot be replayed by an outer wrapper.
///     Port of <c>optuna/artifacts/_backoff.py: Backoff</c>.
/// </summary>
/// <example>
///     <code>
///     var artifactStore = new Backoff(new FileSystemArtifactStore("./artifacts"));
///     </code>
/// </example>
public class Backoff : IArtifactStore, IArtifactRetryOwner, IArtifactDownload
{
    /// <summary>Only opt-in replayable operations can repeat an interrupted stream.</summary>
    /// <param name="error">The store's failure.</param>
    /// <returns>Whether the configured backoff may make a fresh attempt.</returns>
    private bool CanRetry(Exception error)
        => _backend is not IArtifactRetryOwner && !OutageWatch.CurrentStop.IsCancellationRequested && (RetryWindow.Transport(error)
            || error is IOException and not (FileNotFoundException or DirectoryNotFoundException or PathTooLongException)
                && (error.HResult == unchecked((int)0x80131620) || RetryWindow.FileBusy(error)));

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.artifacts._backoff");

    private readonly IArtifactStore _backend;
    private readonly int _maxRetries;
    private readonly double _multiplier;
    private readonly double _minDelay;
    private readonly double _maxDelay;

    // Default sleep seconds:
    // 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 30
    /// <summary>Wraps an artifact store with bounded exponential retry delays.</summary>
    /// <param name="backend">Shared store to call; ownership remains with the caller.</param>
    /// <param name="maxRetries">Maximum total attempts, including the first; must be positive.</param>
    /// <param name="multiplier">Positive factor applied to the delay after each failed attempt.</param>
    /// <param name="minDelay">Positive first retry delay in seconds.</param>
    /// <param name="maxDelay">Delay cap in seconds; must exceed minDelay.</param>
    /// <exception cref="ArgumentException">
    ///     <paramref name="maxRetries" />, <paramref name="multiplier" /> or <paramref name="minDelay" /> is not positive,
    ///     or <paramref name="maxDelay" /> does not exceed <paramref name="minDelay" /> (NaN included): Optuna's
    ///     <c>AssertionError</c>. The message is the condition as Optuna asserts it, which is what its traceback shows.
    /// </exception>
    /// <remarks>
    ///     <para><c>maxRetries</c> counts every attempt, the first included, so 0 is not "no retries": Optuna rejects it,
    ///     and before QA-109 the port's retry loop then ran zero times, so <c>Write</c> returned without writing and
    ///     <c>UploadArtifact</c> recorded an artifact whose content was never stored.</para>
    ///     <para>ArtifactNotFound is never retried, and the final provider exception is rethrown.</para>
    /// </remarks>
    public Backoff(
        IArtifactStore backend,
        int maxRetries = 10,
        double multiplier = 2,
        double minDelay = 0.1,
        double maxDelay = 30)
    {
        _backend = backend;
        // Optuna's bare asserts, which raise AssertionError in every Python run; Debug.Assert, which these were, is compiled
        // out of the Release build that ships (QA-109). AssertionError maps to ArgumentException, as in QA-80's Cma checks;
        // the comparisons are negated so a NaN fails them, as it fails Python's.
        if (!(maxRetries > 0))
            throw new ArgumentException("max_retries > 0", nameof(maxRetries));
        if (!(multiplier > 0))
            throw new ArgumentException("multiplier > 0", nameof(multiplier));
        if (!(minDelay > 0))
            throw new ArgumentException("min_delay > 0", nameof(minDelay));
        if (!(maxDelay > minDelay))
            throw new ArgumentException("max_delay > min_delay", nameof(maxDelay));
        _maxRetries = maxRetries;
        _multiplier = multiplier;
        _minDelay = minDelay;
        _maxDelay = maxDelay;
    }

    /// <summary>Calculates the capped delay after a failed attempt.</summary>
    /// <param name="nRetry">Zero-based failed-attempt index.</param>
    /// <returns>Delay in seconds after applying the multiplier and cap.</returns>
    private double GetSleepSecs(int nRetry) => Math.Min(_minDelay * Math.Pow(_multiplier, nRetry), _maxDelay);

    /// <summary>Waits once within the remaining operation budget.</summary>
    /// <param name="attempt">The zero-based attempt number.</param>
    /// <returns>Whether another request can start.</returns>
    private bool Pause(int attempt)
    {
        var delay = TimeSpan.FromSeconds(GetSleepSecs(attempt));
        return delay < RetryWindow.Remaining && OutageWatch.Sleep(delay) && RetryWindow.Remaining > TimeSpan.Zero;
    }

    /// <param name="artifactId">Identifier of the artifact within the configured store.</param>
    /// <summary>Opens binary artifact content for reading.</summary>
    /// <returns>A readable stream owned by the caller; dispose it after reading.</returns>
    /// <exception cref="OptunaSharp.Artifacts.ArtifactNotFound">The artifact does not exist.</exception>
    /// <exception cref="System.Exception">The configured store cannot retrieve the artifact.</exception>
    /// <exception cref="System.InvalidOperationException">The attempt limit is not positive, violating the constructor precondition.</exception>
    public Stream OpenReader(string artifactId)
    {
        using var budget = new RetryWindow(Storages.StorageOutage.DefaultTolerance);
        for (int i = 0; i < _maxRetries; i++)
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            try
            {
                return _backend.OpenReader(artifactId);
            }
            catch (ArtifactNotFound)
            {
                throw;
            }
            catch (Exception e) when (CanRetry(e))
            {
                if (i == _maxRetries - 1)
                    throw;
                _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                    $"Failed to open artifact={artifactId} n_retry={i}"), e);
                if (!Pause(i))
                    throw;
            }
        }
        throw new InvalidOperationException("must not reach here");
    }

    /// <param name="artifactId">Identifier of the artifact within the configured store.</param>
    /// <param name="contentBody">Readable content stream; ownership stays with the caller.</param>
    /// <summary>Copies artifact content into the store without taking ownership of the input stream.</summary>
    /// <exception cref="System.Exception">The backend or input stream fails during the upload.</exception>
    /// <remarks>
    ///     Retries start at the position at which the stream was handed over. A stream that cannot seek gets a single attempt. A failed
    ///     attempt can leave partial backend content.
    /// </remarks>
    public void Write(string artifactId, Stream contentBody)
    {
        long? start = contentBody.CanSeek ? contentBody.Position : null;
        using var budget = new RetryWindow(Storages.StorageOutage.DefaultTolerance);
        for (int i = 0; i < _maxRetries; i++)
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            try
            {
                _backend.Write(artifactId, contentBody);
                break;
            }
            catch (ArtifactNotFound)
            {
                throw;
            }
            catch (Exception e) when (CanRetry(e))
            {
                if (i == _maxRetries - 1)
                    throw;
                if (start is null)
                    throw;
                _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                    $"Failed to write artifact={artifactId} n_retry={i}"), e);
                // A failed attempt may have consumed part of the stream. Restart where the first one
                // did, so retrying does not silently upload only the unconsumed suffix.
                contentBody.Seek(start.Value, SeekOrigin.Begin);
                if (!Pause(i))
                    throw;
            }
        }
    }

    /// <summary>
    ///     Downloads into a file with the same retries. Unlike those of <see cref="OpenReader" /> they cover the whole transfer,
    ///     since what a failed attempt has written can be taken back here.
    /// </summary>
    /// <param name="artifactId">Identifier of the artifact within the configured store.</param>
    /// <param name="destination">An empty stream that can be written and truncated; stays open.</param>
    /// <exception cref="OptunaSharp.Artifacts.ArtifactNotFound">The backend reports that the artifact is absent.</exception>
    /// <exception cref="System.Exception">The last attempt's failure.</exception>
    void IArtifactDownload.Download(string artifactId, Stream destination)
    {
        using var budget = new RetryWindow(Storages.StorageOutage.DefaultTolerance);
        for (int i = 0; ; i++)
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            try
            {
                if (_backend is IArtifactDownload direct)
                {
                    direct.Download(artifactId, destination);
                    return;
                }
                using Stream reader = _backend.OpenReader(artifactId);
                reader.CopyTo(destination);
                return;
            }
            catch (ArtifactNotFound)
            {
                throw;
            }
            catch (Exception e) when (CanRetry(e))
            {
                if (i == _maxRetries - 1)
                    throw;
                _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                    $"Failed to open artifact={artifactId} n_retry={i}"), e);
                destination.SetLength(0);
                destination.Position = 0;
                if (!Pause(i))
                    throw;
            }
        }
    }

    /// <param name="artifactId">Identifier of the artifact within the configured store.</param>
    /// <summary>Deletes the artifact identified by its store key.</summary>
    /// <exception cref="OptunaSharp.Artifacts.ArtifactNotFound">The backend reports that the artifact is absent.</exception>
    /// <exception cref="System.Exception">The backend cannot delete the artifact.</exception>
    public void Remove(string artifactId)
    {
        // Python's loop retries even after a successful remove (missing `break`); the port
        // breaks after success — the retry-on-success is a Python bug, not behavior to keep.
        using var budget = new RetryWindow(Storages.StorageOutage.DefaultTolerance);
        for (int i = 0; i < _maxRetries; i++)
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            try
            {
                _backend.Remove(artifactId);
                break;
            }
            catch (ArtifactNotFound)
            {
                throw;
            }
            catch (Exception e) when (CanRetry(e))
            {
                if (i == _maxRetries - 1)
                    throw;
                _logger.Warning($"Failed to delete artifact={artifactId}", e);
                if (!Pause(i))
                    throw;
            }
        }
    }
}
