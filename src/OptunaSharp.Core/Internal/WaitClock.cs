using System;
using System.Diagnostics;

namespace OptunaSharp.Internal;

/// <summary>
///     The time by which a storage waits for its server: what time it is, a pause, and the chance that keeps the workers of a fleet from
///     knocking all at once. Production has one clock, <see cref="Real" />. A test derives its own, in which minutes of outage pass in no time and
///     a run can be repeated exactly, so that code about rare moments can be tried in thousands of them.
/// </summary>
internal class WaitClock
{
    /// <summary>The computer's clock.</summary>
    public static readonly WaitClock Real = new();

    /// <summary>The time now in <see cref="Stopwatch" /> ticks, which never go back when somebody sets the computer's clock.</summary>
    public virtual long Now => Stopwatch.GetTimestamp();

    /// <summary>How much time has passed since a moment.</summary>
    /// <param name="moment">An earlier value of <see cref="Now" />.</param>
    /// <returns>The time.</returns>
    public TimeSpan Since(long moment) => Stopwatch.GetElapsedTime(moment, Now);

    /// <summary>Makes a pause that ends early when the run is told to stop.</summary>
    /// <param name="length">The pause.</param>
    /// <returns><c>false</c> when the run was cancelled meanwhile, so that the caller throws instead of going on.</returns>
    /// <seealso cref="OutageWatch.Sleep(TimeSpan)" />
    public virtual bool Sleep(TimeSpan length) => OutageWatch.Sleep(length);

    /// <summary>A random number for the length of a pause. It never decides anything about a study, whose seed must keep its meaning.</summary>
    /// <returns>A number of at least 0 and below 1.</returns>
    public virtual double Chance() => Random.Shared.NextDouble();
}
