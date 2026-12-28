using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Storages;

/// <summary>
///     Base interface for heartbeat. Port of <c>optuna/storages/_heartbeat.py: BaseHeartbeat</c>
///     (a mixin class in Python; an interface in C# so storage backends can combine it with
///     <see cref="BaseStorage" />).
///
///     The heartbeat mechanism periodically checks whether each trial process is alive during an
///     optimization loop.
/// </summary>
public interface IBaseHeartbeat
{
    /// <summary>Record the heartbeat of the trial.</summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <exception cref="System.Exception">The heartbeat storage provider fails.</exception>
    void RecordHeartbeat(int trialId);

    /// <summary>Get the stale trial ids of the study (Python: <c>_get_stale_trial_ids</c>).</summary>
    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <returns>Identifiers of running trials considered stale by the backend.</returns>
    List<int> GetStaleTrialIds(int studyId);

    /// <summary>Get the heartbeat interval if it is set, otherwise <c>null</c>.</summary>
    /// <returns>Heartbeat interval in seconds, or null when disabled.</returns>
    int? GetHeartbeatInterval();

    /// <summary>Get the heartbeat-stale trial callback function if it is set, otherwise <c>null</c>.</summary>
    /// <returns>Configured callback, or null if no stale-trial callback is registered.</returns>
    Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback();

    /// <summary>
    ///     Deprecated. Get the failed-trial callback function — returns the same value as
    ///     <see cref="GetHeartbeatStaleTrialCallback" />. Port of the concrete, deprecated
    ///     <c>BaseHeartbeat.get_failed_trial_callback</c> (deprecated in v4.9.0, removed in v6.0.0);
    ///     a default interface method so every heartbeat backend inherits it, exactly as the Python
    ///     base class does.
    /// </summary>
    /// <returns>The same callback returned by GetHeartbeatStaleTrialCallback.</returns>
    [Obsolete("Deprecated in v4.9.0. This feature will be removed in v6.0.0. " +
              "Use GetHeartbeatStaleTrialCallback instead.")]
    Action<Study, FrozenTrial>? GetFailedTrialCallback()
    {
        OptunaWarnings.Warn(
            "get_failed_trial_callback has been deprecated in v4.9.0. This feature will be removed in " +
            "v6.0.0. See https://github.com/optuna/optuna/releases/tag/v4.9.0. " +
            "Use `get_heartbeat_stale_trial_callback` instead.",
            WarningCategory.FutureWarning);
        return GetHeartbeatStaleTrialCallback();
    }
}

/// <summary>Python <c>BaseHeartbeatThread</c> (context manager → <see cref="IDisposable" />).</summary>
public abstract class BaseHeartbeatThread : IDisposable
{
    /// <summary>Starts the periodic heartbeat worker; the null implementation performs no work.</summary>
    public abstract void Start();

    /// <summary>Signals the worker to stop and waits for it; the null implementation performs no work.</summary>
    public abstract void Join();

    /// <summary>Python <c>__exit__</c>: join on scope exit.</summary>
    public void Dispose() => Join();
}

/// <summary>No-op heartbeat worker used when the storage has heartbeats disabled.</summary>
public sealed class NullHeartbeatThread : BaseHeartbeatThread
{
    /// <summary>Starts the periodic heartbeat worker; the null implementation performs no work.</summary>
    public override void Start()
    {
    }

    /// <summary>Signals the worker to stop and waits for it; the null implementation performs no work.</summary>
    public override void Join()
    {
    }
}

/// <summary>Background thread that records liveness until the owning optimization scope ends.</summary>
/// <remarks>
///     <para>
///         <b>A failed heartbeat write is repeated</b> every five seconds (or once per interval, if that is shorter) until it
///         succeeds, so that a trial shows itself as alive again as soon as its database is back. The first failure of a row is
///         logged, unless the storage has already said that its server is away.
///     </para>
///     <para>
///         [Misaligned] In Python the heartbeat thread ends at its first failed write: after one restart of the database, or one
///         busy moment of an SQLite file, the trial counts as dead although it runs on. Another worker then fails it and runs it
///         again, and its result is refused, perhaps hours later. While waiting for outages is switched off
///         (<see cref="StorageOutage.DefaultTolerance" />, or the storage's own setting, is zero) that is the behavior here,
///         too: the exception is reported in the layout of Python's <c>threading.excepthook</c>
///         (<c>Exception in thread &lt;name&gt;:</c>) on standard error, and the thread ends. It is never left unhandled,
///         because .NET would end the process.
///     </para>
/// </remarks>
public sealed class HeartbeatThread : BaseHeartbeatThread
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._heartbeat");

    private readonly int _trialId;
    private readonly IBaseHeartbeat _heartbeat;
    private readonly object _lifecycle = new();
    private Thread? _thread;
    private ManualResetEventSlim? _stopEvent;

    /// <summary>Binds a heartbeat worker to an existing trial; nothing runs until <see cref="Start" />.</summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="heartbeat">Shared heartbeat backend with a non-null interval; this worker does not own the backend.</param>
    public HeartbeatThread(int trialId, IBaseHeartbeat heartbeat)
    {
        _trialId = trialId;
        _heartbeat = heartbeat;
    }

    /// <summary>
    ///     Starts a background thread that beats immediately and then once per interval until
    ///     <see cref="Join" />. It is a background thread, so it never keeps the process alive on its own.
    /// </summary>
    /// <exception cref="System.OutOfMemoryException">There is not enough memory to start the thread.</exception>
    /// <exception cref="InvalidOperationException">A previous start has not been joined.</exception>
    public override void Start()
    {
        lock (_lifecycle)
        {
            if (_thread is not null)
                throw new InvalidOperationException("Join the active heartbeat before starting another one.");

            var stop = new ManualResetEventSlim(false);
            try
            {
                string name = string.Create(CultureInfo.InvariantCulture, $"OptunaSharp heartbeat (trial_id={_trialId})");
                var thread = new Thread(() => RecordHeartbeat(_trialId, _heartbeat, stop, name))
                {
                    IsBackground = true,
                    Name = name,
                };
                thread.Start();
                _stopEvent = stop;
                _thread = thread;
            }
            catch
            {
                stop.Dispose();
                throw;
            }
        }
    }

    /// <summary>
    ///     Stops the current heartbeat. External callers wait for its last write to finish.
    ///     A call by the heartbeat itself only requests the stop. Safe before Start and after Join.
    /// </summary>
    /// <exception cref="System.Threading.ThreadInterruptedException">The calling thread is interrupted while joining.</exception>
    public override void Join()
    {
        Thread thread;
        lock (_lifecycle)
        {
            if (_thread is null)
                return;
            thread = _thread;
            _stopEvent!.Set();
        }
        if (thread == Thread.CurrentThread)
            return;

        // Do not hold the lifecycle gate while the callback runs. An older joiner
        // must never dispose the signal belonging to a subsequent start.
        MonitorGate.Wait(thread.Join);
        lock (_lifecycle)
        {
            if (_thread == thread)
            {
                _stopEvent!.Dispose();
                _stopEvent = null;
                _thread = null;
            }
        }
    }

    /// <summary>
    ///     How long to wait before a failed heartbeat is written again: long enough not to press a database that is just coming
    ///     back, short enough that a live trial shows itself before another worker looks for it a second time.
    /// </summary>
    /// <param name="interval">The configured heartbeat interval.</param>
    /// <returns>Five seconds, or the interval if that is shorter.</returns>
    internal static TimeSpan RetryPause(TimeSpan interval)
        => interval < TimeSpan.FromSeconds(5) ? interval : TimeSpan.FromSeconds(5);

    /// <summary>
    ///     Records liveness repeatedly, using an interruptible wait so shutdown need not wait a full interval.
    ///     Never throws: this is the heartbeat thread's entry point, and an exception escaping it would
    ///     terminate the process.
    /// </summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="heartbeat">Backend used to persist each heartbeat.</param>
    /// <param name="stopEvent">Signal owned by this worker; setting it ends the recording loop.</param>
    /// <param name="threadName">The thread's name, quoted in the failure report.</param>
    private static void RecordHeartbeat(
        int trialId, IBaseHeartbeat heartbeat, ManualResetEventSlim stopEvent, string threadName)
    {
        try
        {
            int? heartbeatInterval = heartbeat.GetHeartbeatInterval();
            System.Diagnostics.Debug.Assert(heartbeatInterval is not null);
            TimeSpan interval = TimeSpan.FromSeconds(heartbeatInterval!.Value);
            OutageWatch? watch = (heartbeat as IOutageAware)?.Outages;
            bool failing = false;
            while (true)
            {
                try
                {
                    heartbeat.RecordHeartbeat(trialId);
                    failing = false;
                }
                catch (Exception e) when ((watch?.Tolerance ?? StorageOutage.DefaultTolerance) > TimeSpan.Zero &&
                    e is not OperationCanceledException && (watch?.HeartbeatFailure is { } classify
                        ? classify(e) != StorageFailure.Permanent
                        : RetryWindow.Transport(e) || RetryWindow.FileBusy(e)))
                {
                    // Once per row of failures, and not after the storage has said that its server is away.
                    if (!failing && watch is not { IsAway: true })
                        _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                            $"A heartbeat of the running trial with trial_id={trialId} could not be recorded ({e.Message}). The trial goes on, and the heartbeat is tried again."));
                    failing = true;
                }
                if (stopEvent.Wait(failing ? RetryPause(interval) : interval))
                    return;
            }
        }
        catch (Exception e)
        {
            // Waiting for outages is switched off, or the interval could not be read. As in Python the exception ends the
            // heartbeat thread, while the trial and the process go on; without this catch .NET would end the process.
            ReportUnhandledException(threadName, e);
        }
    }

    /// <summary>
    ///     Port of Python's default <c>threading.excepthook</c>: writes <c>Exception in thread &lt;name&gt;:</c>
    ///     and the exception (its type, message and stack trace) to the <i>current</i> standard error.
    /// </summary>
    /// <remarks>
    ///     The report is best-effort and never throws. Python's hook does nothing when <c>sys.stderr</c> is
    ///     <c>None</c>, and a failure inside the hook still ends only the thread. Here every failure of the
    ///     write (a disposed <see cref="Console.Error" />, or any exception a host's replacement writer throws)
    ///     is swallowed: this runs in the heartbeat thread's last catch block, where an escaping exception would
    ///     turn the lost heartbeat back into a process crash.
    /// </remarks>
    /// <param name="threadName">The name of the thread whose loop failed.</param>
    /// <param name="error">The exception that ended the loop.</param>
    private static void ReportUnhandledException(string threadName, Exception error)
    {
        try
        {
            Console.Error.Write($"Exception in thread {threadName}:\n{error}\n");
        }
        catch (Exception)
        {
            // Nothing else can be done for a report that has nowhere to go.
        }
    }
}

/// <summary>Module-level functions of <c>optuna/storages/_heartbeat.py</c>.</summary>
public static class HeartbeatHelpers
{
    /// <summary>The logger of Python's module, so its level and handlers cover these messages, too.</summary>
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._heartbeat");

    /// <summary>Python <c>get_heartbeat_thread(trial_id, storage)</c>.</summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="storage">Storage backend holding study and trial records.</param>
    /// <returns>An unstarted real or no-op worker; call Start before disposing the returned scope.</returns>
    public static BaseHeartbeatThread GetHeartbeatThread(int trialId, BaseStorage storage)
        => CreateActiveHeartbeatThread(trialId, storage) ?? new NullHeartbeatThread();

    // Optimize can skip the placeholder. Public callers always receive a worker.
    /// <summary>Creates a heartbeat worker only for storage that has heartbeat reporting enabled.</summary>
    /// <param name="trialId">Storage identifier of the trial whose heartbeat will be recorded.</param>
    /// <param name="storage">Backend to inspect for heartbeat support and a configured interval.</param>
    /// <returns>An unstarted worker, or null if heartbeat reporting is disabled.</returns>
    internal static BaseHeartbeatThread? CreateActiveHeartbeatThread(int trialId, BaseStorage storage)
        => IsHeartbeatEnabled(storage) ? new HeartbeatThread(trialId, (IBaseHeartbeat)storage) : null;

    /// <summary>
    ///     Fail stale trials and run their failure callbacks (Python <c>fail_stale_trials</c>,
    ///     experimental since 2.9.0).
    ///
    ///     The running trials whose heartbeat has not been updated for a long time will be
    ///     failed, that is, those states will be changed to <see cref="TrialState.Fail" />.
    /// </summary>
    /// <remarks>
    ///     [Misaligned] A trial is failed only when its heartbeat is still missing one beat later, so a call that finds stale
    ///     trials takes up to six seconds. After an outage every heartbeat is old: the first worker to notice that the database
    ///     is back would declare the live trials of all others dead before they had a chance to beat again, and so would a
    ///     worker that has just started and knows nothing of the outage. Python fails them at once, and so does this method
    ///     while waiting for outages is switched off (<see cref="StorageOutage" />).
    /// </remarks>
    /// <param name="study">Study whose history and storage are used by the operation.</param>
    /// <exception cref="System.Exception">The storage or stale-trial callback fails; already-finished races are ignored.</exception>
    public static void FailStaleTrials(Study study)
    {
        var storage = study.Storage;

        if (storage is not IBaseHeartbeat heartbeat)
            return;

        if (!IsHeartbeatEnabled(storage))
            return;

        List<int> staleTrialIds = heartbeat.GetStaleTrialIds(study.StudyId);
        if (staleTrialIds.Count > 0 && WaitsForOutages(storage))
        {
            // One second more than a live trial needs at most to repeat a heartbeat that failed.
            TimeSpan interval = TimeSpan.FromSeconds(heartbeat.GetHeartbeatInterval()!.Value);
            TimeSpan pause = HeartbeatThread.RetryPause(interval) + TimeSpan.FromSeconds(1);
            RetryWindow.Pause(pause);
            var stillStale = new HashSet<int>(heartbeat.GetStaleTrialIds(study.StudyId));
            staleTrialIds.RemoveAll(id => !stillStale.Contains(id));
        }

        var failedTrialIds = new List<int>();
        foreach (int trialId in staleTrialIds)
        {
            try
            {
                if (storage.SetTrialStateValues(trialId, state: TrialState.Fail))
                    failedTrialIds.Add(trialId);
            }
            catch (UpdateFinishedTrialError)
            {
                // If another process fails the trial, the storage raises UpdateFinishedTrialError.
            }
        }

        var heartbeatStaleTrialCallback = heartbeat.GetHeartbeatStaleTrialCallback();
        if (heartbeatStaleTrialCallback is not null)
        {
            foreach (int trialId in failedTrialIds)
            {
                var failedTrial = storage.GetTrial(trialId).DeepCopy();
                heartbeatStaleTrialCallback(study, failedTrial);
            }
        }
    }

    /// <summary>
    ///     Gives a trial that its own worker has broken off, because the run was told to stop, to the storage's callback for stale
    ///     trials, as if the worker had been killed. With <see cref="RetryHeartbeatStaleTrialCallback" /> the trial is queued
    ///     again, and another worker runs its parameters.
    /// </summary>
    /// <remarks>
    ///     [Misaligned] In Python Optuna the trial of a killed worker is run again, because its heartbeats stop, and the trial of a
    ///     worker that ends in an orderly way is not: <c>KeyboardInterrupt</c> stores it as failed, and a finished trial is never
    ///     stale. So a service that breaks its work off when it is updated or scaled down would lose exactly the trials that the
    ///     storage was asked to save. Without a callback nothing happens, and neither while waiting for outages is switched off
    ///     (<see cref="StorageOutage" />). A callback that fails is logged and not thrown, because the caller expects the run's
    ///     <see cref="OperationCanceledException" />.
    /// </remarks>
    /// <param name="study">The study of the trial.</param>
    /// <param name="trialId">Storage identifier of the trial. It has to be stored as failed already: the callback gets a copy.</param>
    internal static void HandBack(Study study, int trialId)
    {
        BaseStorage storage = study.Storage;
        if (!IsHeartbeatEnabled(storage) || !WaitsForOutages(storage)
            || ((IBaseHeartbeat)storage).GetHeartbeatStaleTrialCallback() is not { } callback)
            return;
        try
        {
            callback(study, storage.GetTrial(trialId).DeepCopy());
        }
        catch (Exception e)
        {
            _logger.Warning(string.Create(CultureInfo.InvariantCulture,
                $"The trial with trial_id={trialId} was broken off because the run was told to stop, and the storage's callback for stale trials failed, so nobody may run it again: {e.Message}"), e);
        }
    }

    /// <summary>
    ///     Whether a storage waits for its server to come back. The same setting decides whether failed heartbeats are repeated,
    ///     whether stale trials are looked at twice, whether a worker goes on after another one has given up its trial, and whether
    ///     a trial that is broken off is handed back: with waiting switched off, all of these are as in Python Optuna.
    /// </summary>
    /// <param name="storage">The storage; one without a setting of its own follows <see cref="StorageOutage.DefaultTolerance" />.</param>
    /// <returns><c>true</c> unless the waiting time is zero.</returns>
    internal static bool WaitsForOutages(BaseStorage storage)
        => ((storage as IOutageAware)?.Outages?.Tolerance ?? StorageOutage.DefaultTolerance) > TimeSpan.Zero;

    /// <summary>
    ///     Check whether the storage enables the heartbeat: the storage implements
    ///     <see cref="IBaseHeartbeat" /> and <see cref="IBaseHeartbeat.GetHeartbeatInterval" />
    ///     returns an integer.
    /// </summary>
    /// <param name="storage">Storage backend holding study and trial records.</param>
    /// <returns>True when storage implements the heartbeat protocol and has a non-null interval.</returns>
    public static bool IsHeartbeatEnabled(BaseStorage storage)
        => storage is IBaseHeartbeat heartbeat && heartbeat.GetHeartbeatInterval() is not null;
}
