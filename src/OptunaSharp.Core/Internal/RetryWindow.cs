using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Sockets;
using System.Threading;
using OptunaSharp.Storages;

namespace OptunaSharp.Internal;

/// <summary>
///     A monotonic budget around synchronous dispatch. Synchronous nested adapters on this
///     thread cannot restart the budget. Async work receives the remaining time explicitly.
///     Do not hold this scope across an await.
/// </summary>
internal readonly struct RetryWindow : IDisposable
{
    [ThreadStatic] private static long _until;
    [ThreadStatic] private static bool _opening;
    private readonly long _previous;
    private readonly bool _previousOpening;
    private readonly bool _active;

    /// <summary>Bounds nested retries without allocating a timer on the healthy path.</summary>
    /// <param name="limit">Total elapsed time allowed, including the first attempt.</param>
    /// <param name="opening">Whether this is the first contact with a server.</param>
    internal RetryWindow(TimeSpan limit, bool opening = false)
    {
        _previous = _until;
        _previousOpening = _opening;
        _active = true;
        if (opening)
        {
            _opening = true;
            limit = Min(limit, StorageOutage.StartupTolerance);
        }
        long now = Stopwatch.GetTimestamp();
        double ticks = limit.TotalSeconds * Stopwatch.Frequency;
        long deadline = ticks >= long.MaxValue - now ? long.MaxValue : now + (long)ticks;
        if (_until == 0 || deadline < _until)
            _until = deadline;
    }

    /// <summary>Whether the caller is polling initial contact.</summary>
    internal static bool Opening => _opening;

    /// <summary>Time available to synchronous code before another attempt becomes unsafe.</summary>
    internal static TimeSpan Remaining => _until == 0 || _until == long.MaxValue ? TimeSpan.MaxValue
        : Stopwatch.GetElapsedTime(Stopwatch.GetTimestamp(), _until) is { Ticks: > 0 } left ? left : TimeSpan.Zero;

    /// <summary>Chooses the shorter of two budgets.</summary>
    /// <param name="a">One limit.</param>
    /// <param name="b">Another limit.</param>
    /// <returns>The smaller duration.</returns>
    internal static TimeSpan Min(TimeSpan a, TimeSpan b) => a < b ? a : b;

    /// <summary>Restores the enclosing dispatch, including after an exception.</summary>
    public void Dispose()
    {
        if (_active)
        {
            _until = _previous;
            _opening = _previousOpening;
        }
    }

    /// <summary>Retries only an explicitly classified and replayable step, with bounded randomized waits.</summary>
    /// <typeparam name="T">The result type.</typeparam>
    /// <param name="step">One attempt, using fresh local resources.</param>
    /// <param name="transient">The operation-specific fault classifier.</param>
    /// <param name="limit">An optional shorter time limit.</param>
    /// <param name="attempts">Maximum number of attempts including the first.</param>
    /// <returns>The first successful result.</returns>
    internal static T Poll<T>(Func<T> step, Func<Exception, bool> transient, TimeSpan? limit = null, int attempts = 6)
    {
        using var window = new RetryWindow(limit ?? Min(StorageOutage.StartupTolerance, StorageOutage.DefaultTolerance));
        for (int i = 1; ; i++)
        {
            try { return step(); }
            catch (Exception e) when (i < attempts && e is not OperationCanceledException &&
                !OutageWatch.CurrentStop.IsCancellationRequested && Remaining > TimeSpan.Zero && transient(e))
            {
                var pause = TimeSpan.FromMilliseconds((0.8 + Random.Shared.NextDouble() * 0.4) * (40 << Math.Min(i - 1, 4)));
                if (Remaining <= pause || !OutageWatch.Sleep(pause) || Remaining <= TimeSpan.Zero)
                    throw;
            }
        }
    }

    /// <summary>Classifies transport failures without treating invalid input, cancellation or arbitrary I/O as outages.</summary>
    /// <param name="e">A failed request.</param>
    /// <returns>Whether the transport could recover on another attempt.</returns>
    internal static bool Transport(Exception e) => e switch
    {
        TimeoutException => true,
        SocketException socket => socket.SocketErrorCode is SocketError.TimedOut or SocketError.ConnectionRefused
            or SocketError.ConnectionReset or SocketError.ConnectionAborted or SocketError.NetworkDown
            or SocketError.NetworkUnreachable or SocketError.HostUnreachable or SocketError.TryAgain
            or SocketError.Interrupted or SocketError.WouldBlock or SocketError.NetworkReset,
        HttpRequestException { StatusCode: { } status } => RetryableStatus((int)status),
        HttpRequestException http => http.HttpRequestError is HttpRequestError.ConnectionError
            or HttpRequestError.ResponseEnded or HttpRequestError.NameResolutionError,
        IOException { InnerException: SocketException inner } => Transport(inner),
        _ => false
    };

    /// <summary>Recognizes temporary HTTP failures reported by the artifact services.</summary>
    /// <param name="status">HTTP response code.</param>
    /// <returns>Whether the operation may retry if its replay rules permit.</returns>
    internal static bool RetryableStatus(int status) => status is 408 or 429 or 500 or 502 or 503 or 504;

    /// <summary>Opens a file without repeating any read, producer callback, append or publication.</summary>
    /// <param name="path">Path of the file.</param>
    /// <param name="mode">Mode of the original open.</param>
    /// <param name="access">Requested access.</param>
    /// <param name="share">Original sharing semantics.</param>
    /// <param name="bufferSize">The caller's buffer size.</param>
    /// <returns>An open stream owned by the caller.</returns>
    internal static FileStream OpenFile(string path, FileMode mode, FileAccess access, FileShare share, int bufferSize = 4096)
    {
        // The uncontested path does not allocate a retry delegate.
        try { return new FileStream(path, mode, access, share, bufferSize); }
        catch (IOException error) when (FileBusy(error) && StorageOutage.DefaultTolerance > TimeSpan.Zero &&
            StorageOutage.StartupTolerance > TimeSpan.Zero && !OutageWatch.CurrentStop.IsCancellationRequested)
        {
            return Reopen(path, mode, access, share, bufferSize);
        }

        static FileStream Reopen(string file, FileMode m, FileAccess a, FileShare s, int size)
            => Poll(() => new FileStream(file, m, a, s, size), FileBusy);
    }

    /// <summary>Observes run cancellation during a lock backoff without releasing another owner's lock.</summary>
    /// <param name="delay">Current contention delay.</param>
    /// <param name="admission">Whether an admitted trial needs this lock to finish.</param>
    internal static void Pause(TimeSpan delay, bool admission = false)
    {
        var stop = admission ? OutageWatch.DispatchStop : OutageWatch.CurrentStop;
        if (!OutageWatch.Sleep(delay, stop))
            stop.ThrowIfCancellationRequested();
    }

    /// <summary>Restricts file retries to interruption, temporary resource pressure and sharing violations.</summary>
    /// <param name="error">The error of a file operation.</param>
    /// <returns>Whether a fresh attempt can be useful.</returns>
    internal static bool FileBusy(Exception error) => error is IOException io && (OperatingSystem.IsWindows()
        ? (io.HResult & 0xffff) is 32 or 33
        : io.HResult is 4 or 11 or 16 or 26 or 35 or 116 or unchecked((int)0x80070020));
}
