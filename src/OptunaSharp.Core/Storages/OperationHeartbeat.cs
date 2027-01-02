using System;
using System.Threading;
using System.Threading.Tasks;

namespace OptunaSharp.Storages;

/// <summary>
///     Keeps a remote operation alive during a slow sampler. A missing reply stops renewal even
///     if the server still receives requests. The server can then release an isolated worker's lock.
/// </summary>
internal sealed class OperationHeartbeat : IDisposable
{
    /// <summary>Maximum interval between requests accepted by the lock server.</summary>
    internal const int IdleSeconds = 8;

    /// <summary>Maximum time for a round trip once the operation has been granted.</summary>
    internal const int ReplySeconds = 4;

    private readonly Func<CancellationToken, Task> _renew;
    private readonly SemaphoreSlim _access = new(1, 1);
    private readonly Timer _timer;
    private Exception? _failure;
    private bool _closed;

    /// <summary>Begins periodic renewal without reserving a worker for the duration of the callback.</summary>
    /// <param name="renew">A bounded request and response on the session that owns the lock.</param>
    internal OperationHeartbeat(Func<CancellationToken, Task> renew)
    {
        _renew = renew;
        var period = TimeSpan.FromSeconds(IdleSeconds / 4);
        _timer = new Timer(static value => _ = ((OperationHeartbeat)value!).Tick(), this, period, period);
    }

    /// <summary>Skips an overlapping tick. A foreground check also refreshes the server's idle timer.</summary>
    /// <returns>Completion of this heartbeat, including any lost reply.</returns>
    private async Task Tick()
    {
        if (!_access.Wait(0))
            return;
        try
        {
            if (_closed || _failure is not null)
                return;
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(ReplySeconds));
            await _renew(timeout.Token).ConfigureAwait(false);
        }
        catch (Exception error)
        {
            _failure = error;
        }
        finally { _access.Release(); }
    }

    /// <summary>Checks ownership on the same session, excluding concurrent heartbeat traffic.</summary>
    /// <param name="verify">The foreground ownership check.</param>
    /// <exception cref="InvalidOperationException">Renewal failed before this check.</exception>
    internal void Check(Action verify)
    {
        _access.Wait();
        try
        {
            if (_failure is not null)
                throw new InvalidOperationException("The worker lost contact with the study operation owner.", _failure);
            verify();
        }
        finally { _access.Release(); }
    }

    /// <summary>Drains any outstanding exchange before the session is closed or returned to a pool.</summary>
    public void Dispose()
    {
        _timer.Dispose();
        _access.Wait();
        _closed = true;
        _access.Release();
    }
}
