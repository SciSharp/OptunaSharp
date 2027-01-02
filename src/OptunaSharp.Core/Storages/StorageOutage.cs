using System;
using System.Threading;

namespace OptunaSharp.Storages;

/// <summary>
///     How long a worker waits for a storage that stopped answering: a database that restarts or fails over, a Redis server
///     under maintenance, a gRPC storage server that is being replaced. The running trial is kept meanwhile, and its result
///     is stored once the server is back.
/// </summary>
/// <remarks>
///     <para>
///         [Misaligned] Python Optuna has no such wait: the call that meets the outage raises, <c>study.optimize</c> ends, and
///         the result just computed is lost with it, whether that took a second or a day. Set
///         <see cref="DefaultTolerance" /> to <see cref="TimeSpan.Zero" /> for that behavior.
///     </para>
///     <para>
///         The wait changes no result: the same trials are suggested and stored, only later. It covers a server that is away,
///         not a mistake: a wrong password, a missing table or an invalid value fails at once. Initial contact
///         has a shorter budget controlled by <see cref="StartupTolerance" />. One warning is
///         logged when an outage begins and one line when it ends. A run whose cancellation token is cancelled stops waiting.
///     </para>
///     <para>
///         Storages take a tolerance of their own where they are configured; one that sets none uses this value. A storage on
///         local disk uses its own lock policy. Short retries for busy file opens also respect the process limits.
///     </para>
/// </remarks>
public static class StorageOutage
{
    private static long _startupTicks = TimeSpan.FromSeconds(1).Ticks;

    /// <summary>
    ///     Maximum elapsed time for retrying transient failures during initial contact.
    ///     Defaults to one second. Zero disables startup retries. An in-flight provider
    ///     call is also subject to its own connection timeout.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public static TimeSpan StartupTolerance
    {
        get => TimeSpan.FromTicks(Volatile.Read(ref _startupTicks));
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, TimeSpan.Zero);
            Volatile.Write(ref _startupTicks, value.Ticks);
        }
    }

    private static long _defaultTicks = TimeSpan.FromMinutes(5).Ticks;

    /// <summary>
    ///     The waiting time of every storage that sets none of its own: 5 minutes unless changed, which outlasts the failover of
    ///     a managed database (usually one to two minutes) and a rolling update. <see cref="TimeSpan.Zero" /> means no waiting,
    ///     like Python Optuna.
    /// </summary>
    /// <remarks>
    ///     Read each time an operation meets an outage, so a change also reaches storages that are open already. Safe to set
    ///     from any thread. A long value has a price: a server that never comes back is reported as an error only after that time,
    ///     although the warning appears at once. Zero also switches off what else keeps a worker going: heartbeats that are repeated,
    ///     broken-off trials that are queued again, and lost records of a Redis journal that are put back.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public static TimeSpan DefaultTolerance
    {
        get => TimeSpan.FromTicks(Volatile.Read(ref _defaultTicks));
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, TimeSpan.Zero);
            Volatile.Write(ref _defaultTicks, value.Ticks);
        }
    }
}
