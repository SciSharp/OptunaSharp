using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages;

/// <summary>Reserves one byte range per operation in a persistent, empty sidecar beside a shared file.</summary>
/// <remarks>
///     The operating system releases ranges when a worker exits. Never unlink the sidecar while
///     workers might still have it open. A replacement file would have an independent lock set.
///     POSIX process locks are released when any descriptor for the file closes, so all active
///     operations within one process share one descriptor. The range gate also covers separate
///     RPC servers in this process, where the clients hold their own host-local mutexes.
/// </remarks>
internal sealed class FileStudyOperation : IStorageOperation
{
    private sealed class Range
    {
        /// <summary>Serializes local owners of this range, including independent RPC servers.</summary>
        internal readonly SemaphoreSlim Turn = new(1, 1);
        /// <summary>Number of holders and waiters, guarded by the file registry.</summary>
        internal int Users;
    }

    private sealed class SharedFile(string path)
    {
        /// <summary>Active byte offsets in this sidecar.</summary>
        internal readonly Dictionary<long, Range> Ranges = new();
        /// <summary>Shared descriptor, opened outside the registry lock.</summary>
        internal readonly Lazy<FileStream> Stream = new(() =>
            RetryWindow.OpenFile(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.ReadWrite));
    }

    private static readonly Dictionary<string, SharedFile> Files = new(
        OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

    private readonly string _path;
    private readonly SharedFile _file;
    private readonly long _position;
    private readonly Range _range;

    /// <summary>Attaches this operation to the shared file and reserves a reference before opening it.</summary>
    /// <param name="path">Absolute sidecar path or named SQLite memory database identity.</param>
    /// <param name="position">Byte range for this operation.</param>
    private FileStudyOperation(string path, long position)
    {
        _path = path;
        _position = position;
        lock (Files)
        {
            if (!Files.TryGetValue(path, out var file))
                Files.Add(path, file = new SharedFile(path));
            _file = file;
            if (!file.Ranges.TryGetValue(position, out var range))
                file.Ranges.Add(position, range = new Range());
            _range = range;
            range.Users++;
        }
    }

    /// <summary>Takes an exclusive range on platforms supporting shared file locks.</summary>
    /// <param name="path">The storage file path or named SQLite memory database identity.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">The study or trial identifier.</param>
    /// <param name="stop">Stops a waiting worker.</param>
    /// <param name="memory">For a named SQLite memory database, use only the process-local range gate.</param>
    /// <returns>The lock held until disposal.</returns>
    internal static IStorageOperation Acquire(string path, string operation, int id, CancellationToken stop, bool memory = false)
    {
        var lease = new FileStudyOperation(memory ? path : Path.GetFullPath(path) + ".optunasharp-locks",
            2L * (uint)id + (operation == "tell" ? 1 : 0));
        bool entered = false;
        try
        {
            lease._range.Turn.Wait(stop);
            entered = true;
            if (memory || OperatingSystem.IsMacOS())
                return lease;
            var stream = lease._file.Stream.Value;
            while (true)
            {
                stop.ThrowIfCancellationRequested();
                try
                {
                    stream.Lock(lease._position, 1);
                    return lease;
                }
                catch (IOException e) when (OperatingSystem.IsWindows()
                    ? (e.HResult & 0xffff) == 33 : e.HResult is 11 or 13)
                {
                    // Windows ERROR_LOCK_VIOLATION or POSIX EAGAIN/EACCES.
                    if (!stop.CanBeCanceled)
                        Thread.Sleep(15);
                    else
                        stop.WaitHandle.WaitOne(15);
                }
            }
        }
        catch
        {
            if (entered)
                lease._range.Turn.Release();
            lease.Detach();
            throw;
        }
    }

    /// <summary>Closes the handle only after the last holder and waiter have gone.</summary>
    private void Detach()
    {
        lock (Files)
        {
            if (--_range.Users != 0)
                return;
            _file.Ranges.Remove(_position);
            _range.Turn.Dispose();
            if (_file.Ranges.Count != 0)
                return;
            Files.Remove(_path);
            if (_file.Stream.IsValueCreated)
                _file.Stream.Value.Dispose();
        }
    }

    /// <summary>Releases only this range, keeping other trials protected.</summary>
    public void Dispose()
    {
        try
        {
            if (!OperatingSystem.IsMacOS() && _file.Stream.IsValueCreated)
                _file.Stream.Value.Unlock(_position, 1);
        }
        finally
        {
            _range.Turn.Release();
            Detach();
        }
    }
}
