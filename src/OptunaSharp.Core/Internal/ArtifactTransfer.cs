using System;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Artifacts;
using OptunaSharp.Logging;

namespace OptunaSharp.Internal;

/// <summary>The backend owns recovery. Wrappers must not replay an exhausted mutation.</summary>
internal interface IArtifactRetryOwner { }

/// <summary>
///     An artifact store that can write an artifact straight into the file it is meant for, without holding it in memory or
///     in a temporary file first. <see cref="ArtifactFunctions.DownloadArtifact" /> uses it where a store offers it.
/// </summary>
internal interface IArtifactDownload
{
    /// <summary>Writes a whole artifact.</summary>
    /// <param name="artifactId">The artifact.</param>
    /// <param name="destination">
    ///     An empty stream that can be written and truncated, because a failed attempt is taken back and repeated. Stays open.
    /// </param>
    /// <exception cref="ArtifactNotFound">The store has no such artifact.</exception>
    /// <exception cref="Exception">The provider's own exception for every other failure.</exception>
    void Download(string artifactId, Stream destination);
}

/// <summary>
///     Notices that a transfer has fallen silent, and cancels it. A client without a time limit waits forever for a server that
///     vanished without closing the connection, and a limit on the whole transfer would end a large file on a slow line; what
///     counts is the time since something last moved.
/// </summary>
internal sealed class TransferWatch : IDisposable
{
    private readonly CancellationTokenSource _silence = OutageWatch.CurrentStop.CanBeCanceled
        ? CancellationTokenSource.CreateLinkedTokenSource(OutageWatch.CurrentStop) : new();
    private readonly TimeSpan _limit;

    /// <summary>Starts to watch.</summary>
    /// <param name="limit">How long nothing may move; <see cref="Timeout.InfiniteTimeSpan" /> for no limit.</param>
    internal TransferWatch(TimeSpan limit)
    {
        _limit = limit;
        Moved();
    }

    /// <summary>Is cancelled when the time is up; to be passed to whatever does the transfer.</summary>
    internal CancellationToken Token => _silence.Token;

    /// <summary>Whether the time was up, which tells a silent server from any other reason for a cancelled operation.</summary>
    internal bool FellSilent => _silence.IsCancellationRequested;

    /// <summary>Reports that bytes moved: the time starts again.</summary>
    internal void Moved() => Allow(_limit);

    /// <summary>Allows another time than the usual, for a step in which nothing moves although all is well.</summary>
    /// <param name="time">The time from now on.</param>
    internal void Allow(TimeSpan time)
    {
        try
        {
            _silence.CancelAfter(time);
        }
        catch (ObjectDisposedException)
        {
            // A client may report progress once more after its transfer has ended.
        }
    }

    /// <summary>Stops watching.</summary>
    public void Dispose() => _silence.Dispose();
}

/// <summary>
///     How the cloud artifact stores move bytes: a silent transfer is ended and repeated, a passing failure of the service as
///     well, and large artifacts never sit in memory as a whole. Shared by the S3, R2 and Google packages.
/// </summary>
internal static class ArtifactTransfer
{
    /// <summary>After a lost delete reply, only check for absence. A later object at this key can belong to a different writer.</summary>
    /// <param name="what">Operation in diagnostics.</param>
    /// <param name="timeout">Silence limit per request.</param>
    /// <param name="attempts">Total attempts including status checks.</param>
    /// <param name="delete">The original delete.</param>
    /// <param name="lookup">Reads metadata for the key.</param>
    /// <param name="missing">The provider's missing object response.</param>
    /// <param name="mayPass">The provider's transient failure classifier.</param>
    internal static void Delete(string what, TimeSpan timeout, int attempts, Func<CancellationToken, Task> delete,
        Func<CancellationToken, Task> lookup, Func<Exception, bool> missing, Func<Exception, bool> mayPass)
    {
        bool verify = false;
        Run(what, timeout, attempts, async watch =>
        {
            if (!verify)
            {
                await delete(watch.Token).ConfigureAwait(false);
                return;
            }
            try { await lookup(watch.Token).ConfigureAwait(false); }
            catch (Exception error) when (missing(error)) { return; }
            throw new InvalidOperationException($"{what} could not be confirmed. An object is present and may have been replaced.");
        }, mayPass, () => verify = true);
    }

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.artifacts");

    /// <summary>The usual limit on silence: 60 seconds, as botocore and google-cloud-storage have it.</summary>
    internal static readonly TimeSpan DefaultTimeout = TimeSpan.FromSeconds(60);

    /// <summary>Checks a limit on silence that an application sets.</summary>
    /// <param name="timeout">The limit.</param>
    /// <returns>The same value.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is zero, or negative without being <see cref="Timeout.InfiniteTimeSpan" />.</exception>
    internal static TimeSpan CheckTimeout(TimeSpan timeout)
        => timeout > TimeSpan.Zero || timeout == Timeout.InfiniteTimeSpan
            ? timeout
            : throw new ArgumentOutOfRangeException(nameof(timeout), timeout, "The limit must be positive, or Timeout.InfiniteTimeSpan.");

    /// <summary>Runs a transfer, and repeats it when it falls silent or meets a failure that may pass.</summary>
    /// <param name="what">The transfer as the subject of a sentence, for the log and the error.</param>
    /// <param name="timeout">How long nothing may move.</param>
    /// <param name="attempts">How often it is tried in all.</param>
    /// <param name="transfer">Makes one attempt; reports progress to the watch and passes its token on.</param>
    /// <param name="mayPass">Whether another attempt could succeed after this failure.</param>
    /// <param name="undo">Takes a failed attempt back before the next one: rewinds a source, or empties a destination.</param>
    /// <exception cref="TimeoutException">The last attempt fell silent.</exception>
    /// <exception cref="Exception">The last attempt's failure, unchanged.</exception>
    internal static void Run(string what, TimeSpan timeout, int attempts, Func<TransferWatch, Task> transfer,
        Func<Exception, bool> mayPass, Action undo)
    {
        using var budget = new RetryWindow(Storages.StorageOutage.DefaultTolerance);
        for (int attempt = 1; ; attempt++)
        {
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            using var watch = new TransferWatch(timeout);
            string reason;
            Task pending = Task.Run(() => transfer(watch));
            try
            {
                Finish(pending, watch);
                return;
            }
            catch (Exception e)
            {
                if (!pending.IsCompleted)
                {
                    // A provider ignored cancellation. It may still be using this stream.
                    // Never rewind or start another transfer on top of it.
                    _ = pending.ContinueWith(static task => _ = task.Exception,
                        CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted |
                        TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
                    OutageWatch.CurrentStop.ThrowIfCancellationRequested();
                    throw Silence(what, timeout, e);
                }
                OutageWatch.CurrentStop.ThrowIfCancellationRequested();
                if (watch.FellSilent)
                {
                    if (attempt >= attempts || RetryWindow.Remaining <= TimeSpan.Zero)
                        throw Silence(what, timeout, e);
                    reason = "no answer for " + OutageWatch.Text(timeout);
                }
                else
                {
                    if (attempt >= attempts || !mayPass(e))
                        throw;
                    reason = e.Message.TrimEnd('.');
                }
                if (RetryWindow.Remaining <= TimeSpan.Zero)
                    throw;
                TimeSpan pause = Again(what, reason, attempt, attempts);
                if (pause >= RetryWindow.Remaining || !OutageWatch.Sleep(pause) || RetryWindow.Remaining <= TimeSpan.Zero)
                {
                    OutageWatch.CurrentStop.ThrowIfCancellationRequested();
                    throw;
                }
                undo();
            }
        }
    }

    /// <summary>The error for a transfer whose server did not answer in time.</summary>
    /// <param name="what">The transfer.</param>
    /// <param name="timeout">The limit that was exceeded.</param>
    /// <param name="cause">The cancelled operation's exception.</param>
    /// <returns>The exception to throw.</returns>
    internal static TimeoutException Silence(string what, TimeSpan timeout, Exception cause)
        => new($"{what} got no answer for {OutageWatch.Text(timeout)}.", cause);

    /// <summary>Logs that a transfer is about to be tried again.</summary>
    /// <param name="what">The transfer.</param>
    /// <param name="reason">Why the attempt failed.</param>
    /// <param name="attempt">The attempt that failed, counted from 1.</param>
    /// <param name="attempts">How many there are in all.</param>
    /// <returns>How long to wait first: about half a second, then twice as long each time, at most eight.</returns>
    internal static TimeSpan Again(string what, string reason, int attempt, int attempts)
    {
        _logger.Warning(string.Create(CultureInfo.InvariantCulture,
            $"{what} failed ({reason}). Trying again, attempt {attempt + 1} of {attempts}."));
        // The random part keeps workers that failed together from coming back together.
        return TimeSpan.FromSeconds(Math.Min(8, 0.5 * Math.Pow(2, attempt - 1)) * (0.75 + 0.5 * Random.Shared.NextDouble()));
    }

    /// <summary>
    ///     Waits for a transfer, but not for one that goes on after it has been cancelled: a multipart upload sends a last request
    ///     to clean up, to the very server that does not answer. It gets five seconds and is then left behind.
    /// </summary>
    /// <param name="transfer">The running transfer.</param>
    /// <param name="watch">Its watch.</param>
    /// <exception cref="Exception">The transfer's exception, or a cancellation when it was left behind.</exception>
    private static void Finish(Task transfer, TransferWatch watch)
    {
        using var leave = new CancellationTokenSource();
        using (watch.Token.Register(() => leave.CancelAfter(TimeSpan.FromSeconds(5))))
            transfer.WaitAsync(leave.Token).GetAwaiter().GetResult();
    }

    /// <summary>
    ///     The rest of a stream from its present position, as a stream of its own that begins at 0 and can be read again. Clients
    ///     disagree about a stream that is not at its start: some rewind it, some send what is left.
    /// </summary>
    /// <param name="source">The caller's stream. Stays the caller's, and is read to its end.</param>
    /// <returns>
    ///     What to upload. Dispose it after the upload; that never closes <paramref name="source" />. A source that cannot seek has
    ///     been copied, into memory or, above 64 MB, into a temporary file.
    /// </returns>
    /// <exception cref="IOException">Reading the source or writing the temporary file fails.</exception>
    /// <exception cref="NotSupportedException">The source cannot be read.</exception>
    internal static Stream RestOf(Stream source)
    {
        if (source.CanSeek)
            return new StreamRest(source);
        var copy = new SpooledStream();
        try
        {
            source.CopyTo(copy);
        }
        catch
        {
            copy.Dispose();
            throw;
        }
        copy.Position = 0;
        return copy;
    }
}

/// <summary>A seekable stream from one position to its end, seen as a stream that begins at 0.</summary>
/// <remarks>
///     <see cref="Source" /> and <see cref="Start" /> let a store recognize a file that is read from its beginning, which can
///     be sent in several parts at once through handles of their own.
/// </remarks>
internal sealed class StreamRest : Stream
{
    /// <summary>Looks at a stream from its present position on.</summary>
    /// <param name="source">A stream that can seek; it is not closed with this one.</param>
    internal StreamRest(Stream source)
    {
        Source = source;
        Start = source.Position;
    }

    /// <summary>The caller's stream.</summary>
    internal Stream Source { get; }

    /// <summary>The position in it that is 0 here.</summary>
    internal long Start { get; }

    /// <inheritdoc />
    public override bool CanRead => Source.CanRead;

    /// <inheritdoc />
    public override bool CanSeek => true;

    /// <summary>Always <c>false</c>: an upload has nothing to write here.</summary>
    public override bool CanWrite => false;

    /// <summary>The number of bytes from the start position to the end.</summary>
    public override long Length => Math.Max(0, Source.Length - Start);

    /// <inheritdoc />
    public override long Position
    {
        get => Source.Position - Start;
        set => Source.Position = value + Start;
    }

    /// <inheritdoc />
    public override int Read(byte[] buffer, int offset, int count) => Source.Read(buffer, offset, count);

    /// <inheritdoc />
    public override int Read(Span<byte> buffer) => Source.Read(buffer);

    /// <inheritdoc />
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => Source.ReadAsync(buffer, offset, count, cancellationToken);

    /// <inheritdoc />
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        => Source.ReadAsync(buffer, cancellationToken);

    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The origin is unknown.</exception>
    /// <exception cref="IOException">The target lies before the start.</exception>
    public override long Seek(long offset, SeekOrigin origin)
    {
        long target = origin switch
        {
            SeekOrigin.Begin => offset,
            SeekOrigin.Current => Position + offset,
            SeekOrigin.End => Length + offset,
            _ => throw new ArgumentOutOfRangeException(nameof(origin)),
        };
        if (target < 0)
            throw new IOException("An attempt was made to move the position before the beginning of the stream.");
        Position = target;
        return target;
    }

    /// <summary>Does nothing, since nothing is written.</summary>
    public override void Flush()
    {
    }

    /// <summary>Not supported.</summary>
    /// <param name="value">Ignored.</param>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void SetLength(long value) => throw new NotSupportedException();

    /// <summary>Not supported.</summary>
    /// <param name="buffer">Ignored.</param>
    /// <param name="offset">Ignored.</param>
    /// <param name="count">Ignored.</param>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}

/// <summary>
///     A stream that keeps up to 64 MB in memory and moves to a temporary file when more is written; what Python calls a
///     <c>SpooledTemporaryFile</c>. For artifacts that have to be complete before they can be handed on, without a limit of 2 GB
///     and without a worker's memory growing by the size of a model.
/// </summary>
/// <remarks>
///     The file lies in the system's folder for temporary files (<c>TMPDIR</c> on Unix), is readable by this user only, and is
///     deleted when the stream is disposed. A process that is killed leaves it behind.
/// </remarks>
internal sealed class SpooledStream : Stream
{
    private readonly int _inMemory;
    private Stream _inner = new MemoryStream();

    /// <summary>Creates an empty stream in memory.</summary>
    /// <param name="inMemory">How many bytes stay there.</param>
    internal SpooledStream(int inMemory = 64 * 1024 * 1024) => _inMemory = inMemory;

    /// <summary>Whether the content has moved to a file.</summary>
    internal bool OnDisk => _inner is FileStream;

    /// <inheritdoc />
    public override bool CanRead => _inner.CanRead;

    /// <inheritdoc />
    public override bool CanSeek => _inner.CanSeek;

    /// <inheritdoc />
    public override bool CanWrite => _inner.CanWrite;

    /// <inheritdoc />
    public override long Length => _inner.Length;

    /// <inheritdoc />
    public override long Position
    {
        get => _inner.Position;
        set => _inner.Position = value;
    }

    /// <inheritdoc />
    /// <exception cref="IOException">The temporary file cannot be created or written.</exception>
    public override void Write(ReadOnlySpan<byte> buffer)
    {
        if (_inner is MemoryStream memory && memory.Position + buffer.Length > _inMemory)
            MoveToDisk(memory);
        _inner.Write(buffer);
    }

    /// <inheritdoc />
    public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

    /// <inheritdoc />
    public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Write(buffer.Span);
        return ValueTask.CompletedTask;
    }

    /// <inheritdoc />
    public override Task WriteAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => WriteAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

    /// <inheritdoc />
    public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);

    /// <inheritdoc />
    public override int Read(Span<byte> buffer) => _inner.Read(buffer);

    /// <inheritdoc />
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => _inner.ReadAsync(buffer, offset, count, cancellationToken);

    /// <inheritdoc />
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        => _inner.ReadAsync(buffer, cancellationToken);

    /// <inheritdoc />
    public override long Seek(long offset, SeekOrigin origin) => _inner.Seek(offset, origin);

    /// <inheritdoc />
    public override void SetLength(long value) => _inner.SetLength(value);

    /// <inheritdoc />
    public override void Flush() => _inner.Flush();

    /// <summary>Releases the memory, or deletes the file.</summary>
    /// <param name="disposing">Whether it is called by <c>Dispose</c>.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
            _inner.Dispose();
        base.Dispose(disposing);
    }

    /// <summary>Goes over to a temporary file, which the system deletes with its handle, also when the process is killed.</summary>
    /// <param name="memory">What has been written so far; it is copied and released.</param>
    /// <exception cref="IOException">The folder for temporary files is full or cannot be written.</exception>
    private void MoveToDisk(MemoryStream memory)
    {
        var options = new FileStreamOptions
        {
            Mode = FileMode.CreateNew, Access = FileAccess.ReadWrite, Share = FileShare.None,
            BufferSize = 81920, Options = FileOptions.DeleteOnClose,
        };
        if (!OperatingSystem.IsWindows())
            options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite; // a model may be confidential
        var file = new FileStream(Path.Combine(Path.GetTempPath(), "optunasharp-" + Guid.NewGuid().ToString("N")), options);
        try
        {
            long position = memory.Position;
            memory.WriteTo(file);
            file.Position = position;
        }
        catch
        {
            file.Dispose(); // a full disk: the content stays in memory, and the caller sees why it failed
            throw;
        }
        _inner = file;
        memory.Dispose();
    }
}

/// <summary>
///     Reads an artifact from a server front to back, and goes on by itself where the connection broke or fell silent: it asks for
///     the rest from the position it has reached. The reader notices nothing but a pause.
/// </summary>
internal sealed class ResumingDownload : Stream
{
    // Counts attempts without a single byte in between, so a long download on a bad line may break more often than this.
    private const int Attempts = 3;

    private readonly string _what;
    private readonly TimeSpan _timeout;
    private readonly Func<long, CancellationToken, Task<(Stream Body, long? Length)>> _open;
    private readonly Func<Exception, bool> _mayPass;
    private Stream? _body;
    private TransferWatch? _watch;
    private long _position;
    private long? _length;
    private int _failures;
    private bool _disposed;

    /// <summary>Opens the download, so that an artifact that does not exist shows here and not at the first read.</summary>
    /// <param name="what">The download as the subject of a sentence, for the log and the error.</param>
    /// <param name="timeout">How long nothing may arrive.</param>
    /// <param name="open">
    ///     Opens the content from a position on; returns it with the length of the whole artifact, or null where the server does
    ///     not say. It has to make sure that a later call reads the same version of the artifact.
    /// </param>
    /// <param name="mayPass">Whether another attempt could succeed after this failure.</param>
    /// <exception cref="TimeoutException">The server does not answer.</exception>
    /// <exception cref="Exception">Whatever <paramref name="open" /> throws and another attempt would not cure.</exception>
    internal ResumingDownload(string what, TimeSpan timeout,
        Func<long, CancellationToken, Task<(Stream Body, long? Length)>> open, Func<Exception, bool> mayPass)
    {
        (_what, _timeout, _open, _mayPass) = (what, timeout, open, mayPass);
        while (!Try(Open).GetAwaiter().GetResult())
        {
        }
    }

    /// <inheritdoc />
    public override bool CanRead => !_disposed;

    /// <summary>Always <c>false</c>; copy the artifact to a file to read it in another order.</summary>
    public override bool CanSeek => false;

    /// <summary>Always <c>false</c>.</summary>
    public override bool CanWrite => false;

    /// <summary>Not supported, as on a network stream.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override long Length => throw new NotSupportedException();

    /// <summary>Not supported, as on a network stream.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override long Position
    {
        get => throw new NotSupportedException();
        set => throw new NotSupportedException();
    }

    /// <inheritdoc />
    /// <exception cref="TimeoutException">Nothing arrived for the allowed time, three times in a row.</exception>
    /// <exception cref="IOException">The connection broke three times in a row.</exception>
    public override int Read(byte[] buffer, int offset, int count)
        => ReadAsync(buffer.AsMemory(offset, count), CancellationToken.None).AsTask().GetAwaiter().GetResult();

    /// <inheritdoc />
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

    /// <inheritdoc />
    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (buffer.Length == 0)
            return 0;
        int read = 0;
        while (!await Try(async () =>
               {
                   if (_body is null)
                       await Open().ConfigureAwait(false);
                   _watch!.Moved(); // the time counts while a read is under way, not while the reader does something else
                   CancellationToken stop = _watch.Token;
                   using var both = cancellationToken.CanBeCanceled
                       ? CancellationTokenSource.CreateLinkedTokenSource(stop, cancellationToken)
                       : null;
                   read = await _body!.ReadAsync(buffer, both?.Token ?? stop).ConfigureAwait(false);
                   _watch.Allow(Timeout.InfiniteTimeSpan);
                   if (read == 0 && _length is { } length && _position < length)
                       throw new IOException(string.Create(CultureInfo.InvariantCulture,
                           $"The connection ended after {_position} of {length} bytes."));
               }, cancellationToken).ConfigureAwait(false))
        {
        }
        _position += read;
        _failures = 0;
        return read;
    }

    /// <summary>Not supported.</summary>
    /// <param name="offset">Ignored.</param>
    /// <param name="origin">Ignored.</param>
    /// <returns>Nothing.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

    /// <summary>Not supported.</summary>
    /// <param name="value">Ignored.</param>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void SetLength(long value) => throw new NotSupportedException();

    /// <summary>Not supported.</summary>
    /// <param name="buffer">Ignored.</param>
    /// <param name="offset">Ignored.</param>
    /// <param name="count">Ignored.</param>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    /// <summary>Does nothing, since nothing is written.</summary>
    public override void Flush()
    {
    }

    /// <summary>Closes the connection.</summary>
    /// <param name="disposing">Whether it is called by <c>Dispose</c>.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing && !_disposed)
        {
            _disposed = true;
            Drop();
        }
        base.Dispose(disposing);
    }

    /// <summary>Opens the connection at the position that has been read so far.</summary>
    /// <returns>The task; the body is there when it ends.</returns>
    /// <exception cref="Exception">The service's refusal, or a silence longer than the time limit.</exception>
    private async Task Open()
    {
        _watch = new TransferWatch(_timeout);
        (_body, long? length) = await _open(_position, _watch.Token).ConfigureAwait(false);
        _length ??= length;
        _watch.Allow(Timeout.InfiniteTimeSpan);
    }

    /// <summary>Gives the connection up. A body that is cut off in the middle may complain about that when it is closed; nobody needs to know.</summary>
    private void Drop()
    {
        try
        {
            _body?.Dispose();
        }
        catch (Exception e) when (e is IOException or InvalidOperationException)
        {
            // The connection is broken already; nothing is lost with it.
        }
        _watch?.Dispose();
        (_body, _watch) = (null, null);
    }

    /// <summary>Makes one attempt at a step. After a failure that may pass it closes the connection and pauses.</summary>
    /// <param name="step">The step.</param>
    /// <param name="stop">The reader's own token; a cancellation by it is not a failure of the server.</param>
    /// <returns><c>false</c> when the step has to be made again.</returns>
    private async Task<bool> Try(Func<Task> step, CancellationToken stop = default)
    {
        string reason;
        try
        {
            await step().ConfigureAwait(false);
            return true;
        }
        catch (Exception e)
        {
            bool silent = _watch?.FellSilent ?? false;
            Drop();
            OutageWatch.CurrentStop.ThrowIfCancellationRequested();
            if (stop.IsCancellationRequested || !silent && !(e is IOException || _mayPass(e)))
                throw;
            if (++_failures >= Attempts)
            {
                if (silent)
                    throw ArtifactTransfer.Silence(_what, _timeout, e);
                throw;
            }
            reason = silent ? "no answer for " + OutageWatch.Text(_timeout) : e.Message.TrimEnd('.');
        }
        using var cancelled = CancellationTokenSource.CreateLinkedTokenSource(stop, OutageWatch.CurrentStop);
        await Task.Delay(ArtifactTransfer.Again(_what, reason, _failures, Attempts), cancelled.Token).ConfigureAwait(false);
        return false;
    }
}
