using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
/// Orders local writers before they contend for the interprocess file lock. Only the head
/// polls the filesystem. A releasing writer cannot barge ahead of callers already waiting.
/// </summary>
internal static class JournalWriterQueue
{
    // An entry with no list means one caller trying the file lock and no waiters.
    // The entry never owns the file lock or depends on the writer calling Release.
    private static readonly Dictionary<string, LinkedList<TaskCompletionSource>?> _writers =
        new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

    /// <summary>Waits for the previous local writer without holding the registry lock during the wait.</summary>
    /// <param name="path">Absolute name of the shared lock file.</param>
    internal static void Enter(string path)
    {
        LinkedListNode<TaskCompletionSource> node;
        lock (_writers)
        {
            if (_writers.TryAdd(path, null))
                return;
            var queue = _writers[path] ??= new LinkedList<TaskCompletionSource>();
            node = queue.AddLast(new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
        }

        try
        {
            MonitorGate.Wait(() => node.Value.Task.WaitAsync(OutageWatch.DispatchStop).GetAwaiter().GetResult());
        }
        catch
        {
            lock (_writers)
            {
                // Interruption may race handoff. Once detached, we own the turn
                // and must pass it on even though we never reached the file lock.
                if (node.List is { } queue)
                    queue.Remove(node);
                else
                    Advance(path);
            }
            throw;
        }
    }

    /// <summary>Hands the turn directly to the oldest remaining waiter, if any.</summary>
    /// <param name="path">Absolute lock file name captured at acquisition.</param>
    internal static void Exit(string path)
    {
        lock (_writers)
            Advance(path);
    }

    /// <summary>Transfers ownership or removes the idle path while holding the registry lock.</summary>
    /// <param name="path">The entry owned by the departing writer.</param>
    private static void Advance(string path)
    {
        if (_writers[path] is { First: { } next } queue)
        {
            queue.RemoveFirst();
            next.Value.SetResult();
        }
        else
        {
            _writers.Remove(path);
        }
    }
}
