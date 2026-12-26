using System;
using System.Threading;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     A stand-in for Python's GIL: one lock, and the hooks that <c>OptunaSharp.Interop.pythonnet</c> installs into Core. The real
///     ones are tested with a real Python in the interop suite; here the order of events has to be exact. Threads that do not hold
///     the lock notice nothing of it. Also compiled into the storage tests.
/// </summary>
internal sealed class StandInGil : IDisposable
{
    private static readonly TimeSpan _limit = TimeSpan.FromSeconds(20);

    private readonly object _gil = new();
    private readonly ManualResetEventSlim _givenUp = new(), _goOn = new();
    private readonly MonitorGate.EnterHook? _enter = MonitorGate.Hook;
    private readonly MonitorGate.BlockingWaitHook? _wait = MonitorGate.WaitHook;

    /// <summary>Installs the hooks.</summary>
    public StandInGil()
    {
        MonitorGate.Hook = Enter;
        MonitorGate.WaitHook = Wait;
    }

    /// <summary>
    ///     Has two objectives, each with the GIL in hand, make the same storage call at the worst moment: the second one gets the GIL
    ///     when the first gives it up to wait for the storage's server, and the first may ask for it again only once the second
    ///     holds it. A storage whose lock is waited for with the GIL in hand leaves both waiting for ever.
    /// </summary>
    /// <param name="storageCall">The call; its first attempt has to meet an outage.</param>
    public void TwoObjectivesInAnOutage(Action storageCall)
    {
        // Background threads: a lock-up must fail the test, not keep the test host alive.
        var one = new Thread(() => Objective(() => { }, storageCall)) { IsBackground = true };
        var two = new Thread(() => Objective(_goOn.Set, storageCall)) { IsBackground = true };
        one.Start();
        _givenUp.Wait(_limit).Should().BeTrue("the storage waits for its server, and gives the GIL up for that");
        two.Start();

        one.Join(_limit).Should().BeTrue("the first thread gets the GIL back");
        two.Join(_limit).Should().BeTrue("the second thread gets the storage's lock");
    }

    /// <summary>Puts the previous hooks back.</summary>
    public void Dispose()
    {
        MonitorGate.Hook = _enter;
        MonitorGate.WaitHook = _wait;
    }

    /// <summary>An objective in Python: <c>using (Py.GIL()) { … }</c>.</summary>
    /// <param name="first">What it does before the storage call.</param>
    /// <param name="storageCall">The storage call.</param>
    private void Objective(Action first, Action storageCall)
    {
        Monitor.Enter(_gil);
        try
        {
            first();
            storageCall();
        }
        finally
        {
            Monitor.Exit(_gil);
        }
    }

    /// <summary>The hook for monitors, as <c>GilAwareMonitor.Enter</c>.</summary>
    /// <param name="monitor">The monitor.</param>
    /// <param name="taken">Whether it is held now.</param>
    private void Enter(object monitor, ref bool taken)
    {
        Monitor.TryEnter(monitor, ref taken);
        if (taken)
            return;
        bool held = Monitor.IsEntered(_gil);
        if (held)
            Monitor.Exit(_gil);
        try
        {
            Monitor.Enter(monitor, ref taken);
        }
        finally
        {
            if (held)
                Monitor.Enter(_gil);
        }
    }

    /// <summary>The hook for other waits, as <c>GilAwareMonitor.Wait</c>, held up until the other thread has the GIL.</summary>
    /// <param name="wait">The wait.</param>
    private void Wait(Action wait)
    {
        if (!Monitor.IsEntered(_gil))
        {
            wait();
            return;
        }
        Monitor.Exit(_gil);
        try
        {
            _givenUp.Set();
            wait();
            _goOn.Wait(_limit);
        }
        finally
        {
            Monitor.Enter(_gil);
        }
    }
}
