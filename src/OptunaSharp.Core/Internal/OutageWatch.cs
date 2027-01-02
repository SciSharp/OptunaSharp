using System;
using System.Data.Common;
using System.Diagnostics;
using System.Globalization;
using System.Threading;
using OptunaSharp.Logging;
using OptunaSharp.Storages;

namespace OptunaSharp.Internal;

/// <summary>What a failed storage operation means for the next step.</summary>
internal enum StorageFailure
{
    /// <summary>A mistake or a refusal that another attempt would meet again: it is thrown to the caller at once.</summary>
    Permanent,

    /// <summary>
    ///     Two workers got in each other's way (a deadlock, a serialization failure): the server answers, so the operation is
    ///     repeated after a short random pause, without a word in the log.
    /// </summary>
    Conflict,

    /// <summary>The server did not answer, or answers that it cannot serve writes now: wait for it.</summary>
    Outage,
}

/// <summary>
///     Looks after one storage's connection to its server: decides how long an operation that met an outage waits before it tries
///     again, says once in the log that the server is away, and once that it is back. Every server storage owns one and
///     shares it between its threads.
/// </summary>
/// <remarks>
///     <para>
///         The rules are the same for a database, Redis and gRPC, so they live here and not in three packages; what counts
///         as an outage is the storage's business (<see cref="StorageFailure" />), because only it knows its driver's errors.
///     </para>
///     <para>
///         An operation may be repeated only when doing it twice is the same as doing it once. Making sure of that is the
///         storage's part, too: when the answer to a write is lost, nobody knows whether the write happened.
///     </para>
/// </remarks>
internal sealed class OutageWatch
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages");

    // How long after a failure another one still belongs to the same run, once the waiting has been given up.
    private static readonly TimeSpan SameRun = TimeSpan.FromMinutes(1);

    // Set once per worker loop, not per trial: it flows into the storage calls below it, which take no token of their own.
    private static readonly AsyncLocal<(CancellationToken Wait, CancellationToken Dispatch)> _stop = new();

    // Set around one operation that a storage server carries out for a client which waits by itself.
    private static readonly AsyncLocal<CallerScope?> _caller = new();

    // Set while a storage is being opened over a backend that other storages may be using at the same time.
    private static readonly AsyncLocal<bool> _failAtOnce = new();

    private readonly string _server;
    private readonly TimeSpan? _tolerance;
    private readonly Func<Exception, string>? _reason;
    private readonly WaitClock _clock;
    private readonly object _gate = new();
    private long _awaySince; // Stopwatch ticks at which the present outage was first met; 0 while the server answers
    private long _suspectSince; // the same for a single failure that was handed to a caller and is not worth a line yet
    private long _gaveUpAt; // when an operation last failed since the waiting was given up; 0 while it was not
    private volatile bool _opening;
    private int _outages;

    /// <summary>Creates the watch of one storage.</summary>
    /// <param name="server">What the log calls the server, for example <c>PostgreSQL at db.example.com</c>; never with a password in it.</param>
    /// <param name="tolerance">The storage's own waiting time; <c>null</c> follows <see cref="StorageOutage.DefaultTolerance" />, also when that changes later.</param>
    /// <param name="reason">
    ///     How the log describes a failure, for a driver whose exceptions say it elsewhere than in the innermost message;
    ///     <c>null</c> for <see cref="Reason" />.
    /// </param>
    /// <param name="clock">The clock to wait by; <c>null</c> for the computer's.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="tolerance" /> is negative.</exception>
    public OutageWatch(string server, TimeSpan? tolerance, Func<Exception, string>? reason = null, WaitClock? clock = null)
    {
        if (tolerance is { } given)
            ArgumentOutOfRangeException.ThrowIfLessThan(given, TimeSpan.Zero, nameof(tolerance));
        _server = server;
        _tolerance = tolerance;
        _reason = reason;
        _clock = clock ?? WaitClock.Real;
    }

    /// <summary>What the log calls the server.</summary>
    public string Server => _server;

    /// <summary>
    ///     Indicates first contact. The storage supplies a bounded startup window. Without
    ///     that window this flag keeps the normal live outage policy disabled.
    /// </summary>
    public bool Opening
    {
        get => _opening;
        set => _opening = value;
    }

    /// <summary>How long an operation waits before it gives up; zero when waiting is switched off.</summary>
    public TimeSpan Tolerance => _tolerance ?? StorageOutage.DefaultTolerance;

    /// <summary>Optional provider-specific classifier for the independent heartbeat thread.</summary>
    internal Func<Exception, StorageFailure>? HeartbeatFailure { get; init; }

    /// <summary>
    ///     How many operations have met an outage so far, whether they waited or not. A storage that has to look after something once
    ///     the server is back compares it with the number it saw last.
    /// </summary>
    public int Outages => Volatile.Read(ref _outages);

    /// <summary>Whether the server was away when it was last asked, so that <see cref="Answered" /> has something to report.</summary>
    public bool IsAway => Volatile.Read(ref _awaySince) != 0;

    /// <summary>The run's cancellation token, for waits that also have a shorter protocol deadline.</summary>
    internal static CancellationToken CurrentStop => _stop.Value.Wait;

    /// <summary>
    ///     Cancellation for commands and lock admission. A cooperative Optimize cancellation stops
    ///     retries and future trials while letting an admitted objective store its final result.
    /// </summary>
    internal static CancellationToken DispatchStop => _stop.Value.Dispatch;

    /// <summary>
    ///     Makes the token of a run known to the storage calls made in it, so that a worker that is told to stop does not sit
    ///     out an outage first.
    /// </summary>
    /// <param name="stop">The run's token; a token that cannot be cancelled is as good as none.</param>
    /// <param name="cooperative">Whether in-flight trial work may finish before the worker stops.</param>
    /// <returns>A scope that restores both tokens when disposed.</returns>
    public static StopScope UseStopToken(CancellationToken stop, bool cooperative = false) => new(stop, cooperative);

    /// <summary>
    ///     Has the operations made in a scope fail at the first outage instead of waiting it out, because whoever has asked for
    ///     them waits by itself and wants to know: a worker behind a gRPC storage server. Otherwise the worker's log would show
    ///     nothing while the server waits, an ingress between them might lose patience, and both would wait one after the other.
    /// </summary>
    /// <returns>The scope, which says afterwards whether an operation met an outage. Conflicts are still repeated.</returns>
    public static CallerScope LeaveWaitingToCaller() => new();

    /// <summary>
    ///     Has every failure thrown at once in a scope, like <see cref="Opening" />, but only for the operations made in it: for
    ///     opening a storage whose backend, and so whose watch, other storages are already working with.
    /// </summary>
    /// <returns>The scope; it ends when it is disposed.</returns>
    public static OpeningScope FailAtOnce() => new(previous: _failAtOnce.Value);

    /// <summary>
    ///     Decides about a failed operation, and waits when it is worth trying again: <c>true</c> tells the caller to repeat the
    ///     operation, <c>false</c> to throw the failure.
    /// </summary>
    /// <param name="cause">What the operation failed with; the log shows its reason (<see cref="Reason" />).</param>
    /// <param name="kind">What the failure means.</param>
    /// <param name="attempts">
    ///     The operation's own count and clock; <c>default</c> before its first attempt. The time limit counts from the
    ///     operation's first failure, not from the start of the outage, so a trial that ends late in a long outage still gets its full time.
    /// </param>
    /// <returns>Whether to repeat the operation; the pause has been made by then.</returns>
    public bool Wait(Exception cause, StorageFailure kind, ref Attempts attempts)
    {
        if (kind == StorageFailure.Outage)
            Interlocked.Increment(ref _outages);
        if (kind == StorageFailure.Permanent || _failAtOnce.Value || (Opening && !RetryWindow.Opening)
            || CurrentStop.IsCancellationRequested || cause is OperationCanceledException)
            return false;
        attempts.Count++;

        if (RetryWindow.Opening)
        {
            // First contact is a separate, quiet budget. A bad address must not
            // trigger a full live-outage wait or mark an existing worker as down.
            if (_caller.Value is not null || Tolerance == TimeSpan.Zero || attempts.Count >= 8)
                return false;
            var delay = TimeSpan.FromMilliseconds((40 << Math.Min(3, attempts.Count - 1)) * (0.8 + 0.4 * _clock.Chance()));
            // Leave time for a final probe even when the next exponential pause would overshoot.
            TimeSpan remaining = RetryWindow.Remaining;
            if (remaining < TimeSpan.FromMilliseconds(10))
                return false;
            return _clock.Sleep(RetryWindow.Min(delay, remaining / 2)) && RetryWindow.Remaining > TimeSpan.Zero;
        }

        if (kind == StorageFailure.Conflict)
        {
            // Optuna's numbers for a deadlock while it creates a trial: five attempts in all, with a random pause of up to two
            // seconds between them. They stay valid when waiting for outages is switched off.
            var pause = TimeSpan.FromSeconds(_clock.Chance() * 2.0);
            return ++attempts.Conflicts < 5 && pause < RetryWindow.Remaining
                && _clock.Sleep(pause) && RetryWindow.Remaining > TimeSpan.Zero;
        }

        if (_caller.Value is { } caller)
        {
            caller.Away = _server;
            // As below, one failure alone is not worth a line in the log.
            if (Interlocked.CompareExchange(ref _suspectSince, _clock.Now, 0) is var since and not 0)
                Begin(cause, since, "The workers are told, keep their trials and wait.");
            return false;
        }

        TimeSpan tolerance = Tolerance;
        if (tolerance == TimeSpan.Zero || FailsLikeTheLastOne())
            return false;
        if (attempts.Outages++ == 0)
            (attempts.Started, attempts.First) = (_clock.Now, cause);
        // The second failure mostly says more than the first ("Connection refused" after "Broken pipe"), so it is the one for the log. But a
        // client library that has closed its connection after the first one knows nothing better than that it is closed.
        if (cause.GetBaseException() is ObjectDisposedException)
            cause = attempts.First!;
        TimeSpan left = RetryWindow.Min(tolerance - _clock.Since(attempts.Started), RetryWindow.Remaining);
        if (left <= TimeSpan.Zero)
        {
            GiveUp(cause, attempts.Started, tolerance);
            return false;
        }
        // The first failure stays out of the log. Most often it is one pooled connection that a server or a gateway closed while
        // nobody used it, and the next attempt, a moment later, gets a new one. An attempt that was stuck for a while is no such thing.
        bool stuck = attempts.Began != 0 && _clock.Since(attempts.Began) > TimeSpan.FromSeconds(2);
        if (attempts.Outages > 1 || stuck)
            Begin(cause, stuck ? attempts.Began : attempts.Started, Promise(tolerance));

        // Quick at first, because most restarts are short, then every three seconds or so. The random part keeps a fleet of
        // workers from knocking all at once the moment the server is back.
        double seconds = attempts.Outages switch { 1 => 0.1, 2 => 0.25, 3 => 0.5, 4 => 1, 5 => 2, _ => 3 };
        seconds *= 0.8 + 0.4 * _clock.Chance();
        if (!_clock.Sleep(TimeSpan.FromSeconds(Math.Min(seconds, left.TotalSeconds))))
            return false;
        if (RetryWindow.Remaining > TimeSpan.Zero)
            return true;
        GiveUp(cause, attempts.Started, tolerance);
        return false;
    }

    /// <summary>
    ///     Reports an outage that was met by an operation which does not wait here because it has a rhythm of its own, such as a
    ///     heartbeat: the log then says that the server is away although no trial needed it yet.
    /// </summary>
    /// <param name="cause">The operation's failure, which the caller goes on to throw.</param>
    public void Noticed(Exception cause)
    {
        TimeSpan tolerance = Tolerance;
        if (!Opening && tolerance > TimeSpan.Zero)
            Begin(cause, _clock.Now, Promise(tolerance));
    }

    /// <summary>
    ///     Reports that an operation succeeded. Costs two reads of a field while the server is well; after an outage the first
    ///     success logs that the server is back.
    /// </summary>
    public void Answered()
    {
        if (Volatile.Read(ref _suspectSince) != 0)
            Volatile.Write(ref _suspectSince, 0);
        if (!IsAway)
            return;
        TimeSpan away;
        lock (_gate)
        {
            if (_awaySince == 0)
                return;
            away = _clock.Since(_awaySince);
            Volatile.Write(ref _awaySince, 0);
            Volatile.Write(ref _gaveUpAt, 0);
        }
        _logger.Info(string.Create(CultureInfo.InvariantCulture, $"{_server} answers again after {Text(away)}."));
    }

    /// <summary>
    ///     Whether an operation fails at once because the waiting was given up a moment ago. The error path of a run asks the storage
    ///     again, several times, and must not wait another full time for each. An operation that comes after a pause belongs to
    ///     something else, such as the next run of a service that lives on. It gets its full time, or one dead connection would fail it
    ///     hours after the server has come back.
    /// </summary>
    /// <returns><c>true</c> when it fails like the one before it.</returns>
    private bool FailsLikeTheLastOne()
    {
        if (Volatile.Read(ref _gaveUpAt) == 0)
            return false;
        lock (_gate)
        {
            if (_gaveUpAt == 0) // the server has answered another thread meanwhile
                return false;
            bool same = _clock.Since(_gaveUpAt) < SameRun;
            Volatile.Write(ref _gaveUpAt, same ? _clock.Now : 0);
            // Nobody knows how long the server was away while nobody asked, so an outage that is met now is a new one, with a line of its own.
            if (!same)
                Volatile.Write(ref _awaySince, 0);
            return same;
        }
    }

    /// <summary>
    ///     Runs an operation and repeats it while the server is away; the loop for storages whose driver has none to plug
    ///     <see cref="Wait" /> into.
    /// </summary>
    /// <typeparam name="T">The operation's result.</typeparam>
    /// <param name="operation">The operation; gets the number of attempts before this one, so 0 the first time. It must be safe to repeat.</param>
    /// <param name="classify">What a failure of the operation means.</param>
    /// <returns>The first successful attempt's result.</returns>
    /// <exception cref="Exception">The last attempt's failure, unchanged, when it is permanent or the time is up.</exception>
    public T Run<T>(Func<int, T> operation, Func<Exception, StorageFailure> classify)
    {
        TimeSpan limit = Tolerance;
        using var budget = limit > TimeSpan.Zero && _clock == WaitClock.Real ? new RetryWindow(limit) : default;
        Attempts attempts = default;
        while (true)
        {
            try
            {
                attempts.Began = _clock.Now;
                T result = operation(attempts.Count);
                Answered();
                return result;
            }
            catch (Exception e)
            {
                // Not in an exception filter, which would be shorter: a filter runs before the operation has cleaned up after
                // itself, so its broken connection and its locks would be held through the whole wait.
                if (!Wait(e, classify(e), ref attempts))
                    throw;
            }
        }
    }

    /// <summary>What the log promises when the operation itself waits.</summary>
    /// <param name="tolerance">How long the operation will go on trying.</param>
    /// <returns>The sentence.</returns>
    private static string Promise(TimeSpan tolerance)
        => $"Running trials are kept, and their results are stored when it is back; giving up after {Text(tolerance)}.";

    /// <summary>Logs the beginning of an outage, once however many threads meet it.</summary>
    /// <param name="cause">The failure that made it an outage.</param>
    /// <param name="since">The <see cref="Stopwatch" /> time of the operation's first failure.</param>
    /// <param name="consequence">What happens now, as a sentence.</param>
    private void Begin(Exception cause, long since, string consequence)
    {
        lock (_gate)
        {
            if (_awaySince != 0)
                return;
            Volatile.Write(ref _awaySince, since);
        }
        _logger.Warning($"{_server} does not answer ({Why(cause)}). {consequence}");
    }

    /// <summary>The failure in the storage's own words, or in <see cref="Reason" />'s.</summary>
    /// <param name="cause">The failure.</param>
    /// <returns>One line without a final period.</returns>
    private string Why(Exception cause) => _reason is null ? Reason(cause) : _reason(cause);

    /// <summary>Logs that the waiting ends without success, once per outage.</summary>
    /// <param name="cause">The last failure.</param>
    /// <param name="since">The <see cref="Stopwatch" /> time of the operation's first failure.</param>
    /// <param name="tolerance">How long the operation waited.</param>
    private void GiveUp(Exception cause, long since, TimeSpan tolerance)
    {
        lock (_gate)
        {
            if (_gaveUpAt != 0)
                return;
            Volatile.Write(ref _gaveUpAt, _clock.Now);
            // One attempt can outlast the whole tolerance (a connection that times out after 15 s), so that the time is up
            // before the log had a reason to announce the outage. It counts as one all the same, or no answer would end it.
            if (_awaySince == 0)
                Volatile.Write(ref _awaySince, since);
        }
        _logger.Error(string.Create(CultureInfo.InvariantCulture, $"{_server} did not come back within {Text(tolerance)} ({Why(cause)})."));
    }

    /// <summary>
    ///     Makes a pause in a storage operation, before the next attempt or until other workers have done their part; ends it early when
    ///     the run is told to stop.
    /// </summary>
    /// <param name="length">The pause.</param>
    /// <returns><c>false</c> when the run was cancelled meanwhile, so that the caller throws instead of trying again.</returns>
    internal static bool Sleep(TimeSpan length) => Sleep(length, CurrentStop);

    /// <summary>Pauses without holding the Python interpreter lock.</summary>
    /// <param name="length">The delay.</param>
    /// <param name="stop">The token governing this wait.</param>
    /// <returns>Whether the delay elapsed.</returns>
    internal static bool Sleep(TimeSpan length, CancellationToken stop)
    {
        bool stopped = false;
        // Through the gate, because an objective in Python may call a storage with the GIL held: sleeping with it would stop
        // every other Python thread for the whole outage. The GIL is taken back with the caller's storage lock still held, so a
        // storage that holds a lock while it waits here must enter that lock through MonitorGate as well.
        MonitorGate.Wait(() =>
        {
            if (stop.CanBeCanceled)
                stopped = stop.WaitHandle.WaitOne(length);
            else
                Thread.Sleep(length);
        });
        return !stopped;
    }

    /// <summary>
    ///     Why an operation failed, in one line: the innermost message, after the database driver's own where that is a different
    ///     one. Both are needed to tell an exhausted connection pool from an address nobody answers at when each ends in the same
    ///     time limit. The general sentences that EF Core wraps around them are left out.
    /// </summary>
    /// <param name="cause">The failure.</param>
    /// <returns>For example <c>Failed to connect to 10.0.0.5:5432: Connection refused</c>.</returns>
    internal static string Reason(Exception cause)
    {
        string? driver = null;
        Exception inner = cause;
        for (Exception? e = cause; e is not null; e = e.InnerException)
        {
            if (driver is null && e is DbException)
                driver = FirstLine(e.Message);
            inner = e;
        }
        string why = FirstLine(inner.Message);
        return driver is null || driver == why ? why : driver + ": " + why;
    }

    /// <summary>The first line of a driver's message, which is the part that names the problem.</summary>
    /// <param name="message">The message.</param>
    /// <returns>Its first line without a final period, since the text goes into a sentence.</returns>
    private static string FirstLine(string message)
    {
        int end = message.AsSpan().IndexOfAny('\r', '\n');
        return (end < 0 ? message : message[..end]).TrimEnd(' ', '.');
    }

    /// <summary>A duration as a person reads it: <c>45 s</c>, <c>5 min</c>, <c>2 min 5 s</c>.</summary>
    /// <param name="time">The duration.</param>
    /// <returns>The text; below ten seconds with one decimal.</returns>
    internal static string Text(TimeSpan time)
    {
        if (time < TimeSpan.FromSeconds(10))
            return time.TotalSeconds.ToString("0.#", CultureInfo.InvariantCulture) + " s";
        long seconds = (long)Math.Round(time.TotalSeconds);
        if (seconds < 120)
            return seconds.ToString(CultureInfo.InvariantCulture) + " s";
        string text = (seconds / 60).ToString(CultureInfo.InvariantCulture) + " min";
        return seconds % 60 == 0 ? text : text + " " + (seconds % 60).ToString(CultureInfo.InvariantCulture) + " s";
    }

    /// <summary>One operation's attempts: how many failed, and since when.</summary>
    internal struct Attempts
    {
        /// <summary>Failed attempts so far, of either kind.</summary>
        public int Count;

        /// <summary>How many of them were conflicts with another worker; these are limited by number, not by time.</summary>
        public int Conflicts;

        /// <summary>How many of them met an outage; these are limited by time.</summary>
        public int Outages;

        /// <summary>The <see cref="Stopwatch" /> time of the first outage; meaningless while <see cref="Outages" /> is 0.</summary>
        public long Started;

        /// <summary>The first outage's failure, for a later one that does not say why; null while <see cref="Outages" /> is 0.</summary>
        public Exception? First;

        /// <summary>The <see cref="Stopwatch" /> time at which the present attempt began; 0 when the storage does not say.</summary>
        public long Began;
    }

    /// <summary>The scope of <see cref="LeaveWaitingToCaller" />.</summary>
    internal sealed class CallerScope : IDisposable
    {
        private readonly CallerScope? _previous = _caller.Value;

        /// <summary>Puts the scope in force.</summary>
        internal CallerScope() => _caller.Value = this;

        /// <summary>What the log calls the server that an operation in this scope found away; null when none did.</summary>
        public string? Away { get; internal set; }

        /// <summary>Lets operations wait again, or restores an outer scope.</summary>
        public void Dispose() => _caller.Value = _previous;
    }

    /// <summary>The scope of <see cref="FailAtOnce" />.</summary>
    internal readonly struct OpeningScope : IDisposable
    {
        private readonly bool _previous;

        /// <summary>Puts the scope in force.</summary>
        /// <param name="previous">What held before; restored at the end, for a storage that is opened while another one is being opened.</param>
        internal OpeningScope(bool previous)
        {
            _previous = previous;
            _failAtOnce.Value = true;
        }

        /// <summary>Lets operations wait again, or restores an outer scope.</summary>
        public void Dispose() => _failAtOnce.Value = _previous;
    }

    /// <summary>The scope of <see cref="UseStopToken" />.</summary>
    internal readonly struct StopScope : IDisposable
    {
        private readonly (CancellationToken Wait, CancellationToken Dispatch) _previous;
        private readonly bool _set;

        /// <summary>Puts the token in force; does nothing for one that cannot be cancelled, which spares runs without a token the bookkeeping.</summary>
        /// <param name="stop">The run's token.</param>
        /// <param name="cooperative">Whether cancellation governs only outage waits.</param>
        internal StopScope(CancellationToken stop, bool cooperative)
        {
            if (!stop.CanBeCanceled)
                return;
            _previous = _stop.Value;
            _set = true;
            _stop.Value = (stop, cooperative ? default : stop);
        }

        /// <summary>Restores the token that was in force before.</summary>
        public void Dispose()
        {
            if (_set)
                _stop.Value = _previous;
        }
    }
}
