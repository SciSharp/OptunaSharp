using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages;

/// <summary>Protects a compound study operation across the calls it makes to storage.</summary>
/// <remarks>
///     Workers on the same host can coordinate using the storage file or the server endpoint.
///     Use a separate mutex per operation and id. No database transaction or journal append
///     lock is held while a sampler runs. Other backends use their local monitors.
/// </remarks>
internal readonly ref struct StudyOperationScope
{
    private readonly MonitorGate.MonitorScope _local;
    private readonly Mutex? _mutex;

    /// <summary>Enters an in-process stripe, releasing the GIL if the monitor is busy.</summary>
    /// <param name="gate">The storage's operation monitor.</param>
    internal StudyOperationScope(object gate) => _local = MonitorGate.Scope(gate);

    /// <summary>Enters a reentrant, thread-owned mutex shared by workers using the same storage.</summary>
    /// <param name="key">Storage identity shared by local processes.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study id for enqueues or trial id for tells.</param>
    internal StudyOperationScope(string key, string operation, int id)
    {
        string name = string.Create(CultureInfo.InvariantCulture, $"OptunaSharp-{key}-{operation}-{id}");
#if NET10_0_OR_GREATER
        // On Unix a newer runtime can default to a per-user directory even for Global names.
        // Use the namespace .NET 8 workers use, independently of XDG_RUNTIME_DIR.
        var mutex = new Mutex(false, name,
            new NamedWaitHandleOptions { CurrentUserOnly = false, CurrentSessionOnly = false });
#else
        var mutex = new Mutex(false, "Global\\" + name);
#endif
        try
        {
            if (!Acquire(mutex, 0))
                Wait(mutex);
            _mutex = mutex;
        }
        catch
        {
            mutex.Dispose();
            throw;
        }
    }

    /// <summary>Derives a fixed-length mutex key without putting a user path into an OS object name.</summary>
    /// <param name="path">The storage file's name.</param>
    /// <returns>The same key for relative and absolute spellings of a path.</returns>
    internal static string FileKey(string path)
    {
        string full = Path.GetFullPath(path);
        if (OperatingSystem.IsWindows())
            full = full.ToUpperInvariant();
        return Key("file", full);
    }

    /// <summary>Builds a stable name for a storage resource without exposing a path or server name.</summary>
    /// <param name="kind">Storage family.</param>
    /// <param name="identity">Canonical path, gRPC server, or Redis server, database and prefix.</param>
    /// <returns>A bounded name for a kernel object.</returns>
    internal static string Key(string kind, string identity)
        => kind + "-" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(identity)));

    /// <summary>Tries to take the mutex, including when its previous owner died.</summary>
    /// <param name="mutex">The open mutex.</param>
    /// <param name="timeout">Zero for the initial attempt, infinite when waiting.</param>
    /// <returns>Whether this thread now holds the mutex.</returns>
    private static bool Acquire(Mutex mutex, int timeout)
    {
        try
        {
            return mutex.WaitOne(timeout);
        }
        catch (AbandonedMutexException)
        {
            // The OS transferred ownership. The caller re-reads storage under the mutex.
            return true;
        }
    }

    /// <summary>Gives up a hosted runtime's GIL while another worker owns the operation.</summary>
    /// <param name="mutex">The contended mutex.</param>
    private static void Wait(Mutex mutex)
    {
        bool acquired = false;
        try
        {
            MonitorGate.Wait(() => acquired = Acquire(mutex, Timeout.Infinite));
        }
        catch
        {
            if (acquired)
                mutex.ReleaseMutex();
            throw;
        }
    }

    /// <summary>Releases the operation on the same thread that entered it.</summary>
    public void Dispose()
    {
        if (_mutex is null)
            _local.Dispose();
        else
        {
            using (_mutex)
                _mutex.ReleaseMutex();
        }
    }
}
