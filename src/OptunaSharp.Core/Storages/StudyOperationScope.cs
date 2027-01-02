using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages;

/// <summary>Ownership of a single operation on the shared storage service or file.</summary>
internal interface IStorageOperation : IDisposable
{
    /// <summary>Fails before publication if ownership has been lost.</summary>
    void Verify() { }
}

/// <summary>Protects a compound study operation across the calls it makes to storage.</summary>
/// <remarks>
///     The host mutex coordinates with local workers, including older clients. A storage-specific
///     lock covers the same operation and id on other hosts. No data transaction or journal
///     append lock is held while a sampler runs. Private stores use local monitors.
/// </remarks>
internal readonly ref struct StudyOperationScope
{
    private readonly MonitorGate.MonitorScope _local;
    private readonly Mutex? _mutex;
    private readonly Held? _owned;

    // Sampler hooks can reenter storage on the same synchronous call stack.
    // A second server session must never wait on its own caller's lock.
    [ThreadStatic] private static Held? _current;

    private sealed record Held(string Name, BaseStorage Storage, IStorageOperation Operation, Held? Parent, bool Owns);

    /// <summary>The synchronous operation protecting the current storage call, if any.</summary>
    internal static IStorageOperation? Current => _current?.Operation;

    /// <summary>Checks the innermost operation before writing the result of user code.</summary>
    /// <param name="storage">The target of this write, which may be nested in a sampler callback.</param>
    internal static void VerifyOwnership(BaseStorage storage)
    {
        if (_current is { } held && ReferenceEquals(storage, held.Storage))
            held.Operation.Verify();
    }

    /// <summary>Verifies and applies a write under a lease held by a remote worker's coordination stream.</summary>
    /// <typeparam name="T">Return type of the storage write.</typeparam>
    /// <param name="storage">Store behind the proxy.</param>
    /// <param name="operation">Lease held by the stream, or null for a private backend.</param>
    /// <param name="write">The synchronous write, including the journal's atomic ownership check.</param>
    /// <returns>The storage result.</returns>
    internal static T Publish<T>(BaseStorage storage, IStorageOperation? operation, Func<T> write)
    {
        if (operation is null)
            return write();
        var parent = _current;
        _current = new Held("", storage, operation, parent, Owns: false);
        try
        {
            operation.Verify();
            return write();
        }
        finally { _current = parent; }
    }

    /// <summary>Enters an in-process stripe, releasing the GIL if the monitor is busy.</summary>
    /// <param name="gate">The storage's operation monitor.</param>
    internal StudyOperationScope(object gate) => _local = MonitorGate.Scope(gate);

    /// <summary>Enters a reentrant, thread-owned mutex shared by workers using the same storage.</summary>
    /// <param name="key">Storage identity shared by local processes.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study id for enqueues or trial id for tells.</param>
    /// <param name="storage">The shared storage to coordinate after taking the local lock.</param>
    internal StudyOperationScope(string key, string operation, int id, BaseStorage? storage = null)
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
            try
            {
                if (storage is not null)
                    _owned = EnterShared(storage, name, operation, id);
                _mutex = mutex;
            }
            catch
            {
                mutex.ReleaseMutex();
                throw;
            }
        }
        catch
        {
            mutex.Dispose();
            throw;
        }
    }

    /// <summary>Acquires shared ownership without holding a hosted Python interpreter while waiting.</summary>
    /// <param name="storage">The storage that owns the operation.</param>
    /// <param name="name">Local reentrancy key.</param>
    /// <param name="operation">Enqueue or tell.</param>
    /// <param name="id">Study or trial identifier.</param>
    /// <returns>The new ownership record, or null for a local operation.</returns>
    private static Held? EnterShared(BaseStorage storage, string name, string operation, int id)
    {
        for (var held = _current; held is not null; held = held.Parent)
            if (held.Name == name)
                return _current = new Held(name, storage, held.Operation, _current, Owns: false);

        IStorageOperation? lease = null;
        try
        {
            MonitorGate.Wait(() => lease = storage.AcquireOperation(operation, id, OutageWatch.DispatchStop));
            return lease is null ? null : _current = new Held(name, storage, lease, _current, Owns: true);
        }
        catch
        {
            lease?.Dispose();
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
            MonitorGate.Wait(() =>
            {
                var stop = OutageWatch.DispatchStop;
                while (!acquired)
                {
                    stop.ThrowIfCancellationRequested();
                    acquired = Acquire(mutex, stop.CanBeCanceled ? 50 : Timeout.Infinite);
                }
            });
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
            try
            {
                if (_owned is not null)
                {
                    _current = _owned.Parent;
                    if (_owned.Owns)
                        _owned.Operation.Dispose();
                }
            }
            finally
            {
                using (_mutex)
                    _mutex.ReleaseMutex();
            }
        }
    }
}
