using System;
using System.IO;
using System.Threading;
using Microsoft.Win32.SafeHandles;
using NumSharp;

namespace OptunaSharp.Storages.Journal;

/// <summary>
/// Keeps the Python-compatible lock name and protects it against stale-lock reclamation by other
/// OptunaSharp writers. The operating system releases the exclusive handle if the process exits.
/// </summary>
internal sealed class JournalWriterLease : IDisposable
{
    private readonly string _path;
    private readonly SafeFileHandle _handle;
    private readonly bool _created;

    /// <summary>Associates the reservation with the absolute path used for acquisition.</summary>
    /// <param name="path">The lock file or symlink.</param>
    /// <param name="handle">The exclusive ownership handle.</param>
    /// <param name="created">Whether this lease created the companion.</param>
    private JournalWriterLease(string path, SafeFileHandle handle, bool created)
    {
        _path = path;
        _handle = handle;
        _created = created;
    }

    /// <summary>Reserves the right to create, release or recover this lock.</summary>
    /// <param name="path">Lock path shared with Python writers.</param>
    /// <returns>An exclusive lease, or null when a live holder owns it.</returns>
    internal static JournalWriterLease? TryOpen(string path)
    {
        string absolute = Path.GetFullPath(path);
        try
        {
            string owner = absolute + ".owner";
            try
            {
                // Only request deletion of a file this acquisition actually created.
                var handle = OperatingSystem.IsWindows()
                    ? File.OpenHandle(owner, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Delete)
                    : File.OpenHandle(owner, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, FileOptions.DeleteOnClose);
                return new JournalWriterLease(absolute, handle, created: true);
            }
            catch (IOException e) when (JournalFileLockProtocol.IsAlreadyExists(e))
            {
                // A crashed Unix process may leave an empty companion behind. Reuse it
                // exclusively without deleting an existing path or following a symlink.
                if (new FileInfo(owner).LinkTarget is not null)
                    throw new IOException($"Unexpected symbolic link at journal reservation '{owner}'.");
                // On Windows allow a closing holder to finish deleting its name. Deny
                // other readers and writers. On Unix FileShare.None requests exclusive flock.
                var sharing = OperatingSystem.IsWindows() ? FileShare.Delete : FileShare.None;
                SafeFileHandle existing;
                try
                {
                    existing = File.OpenHandle(owner, FileMode.Open, FileAccess.ReadWrite, sharing);
                }
                catch (UnauthorizedAccessException) when (OperatingSystem.IsWindows()
                    && (Path.Exists(absolute) || !Path.Exists(owner)))
                {
                    // A closing holder may have its companion marked for deletion.
                    return null;
                }
                try
                {
                    if (RandomAccess.GetLength(existing) != 0)
                        throw new IOException($"Unexpected data in journal reservation '{owner}'.");
                    return new JournalWriterLease(absolute, existing, created: false);
                }
                catch
                {
                    existing.Dispose();
                    throw;
                }
            }
        }
        catch (FileNotFoundException)
        {
            // The prior holder closed between the exclusive create and open.
            return null;
        }
        catch (IOException e) when (e.HResult is unchecked((int)0x80070020) or 11 or 35)
        {
            // Windows sharing violation or EWOULDBLOCK on Linux and Darwin.
            return null;
        }
    }

    /// <summary>Reclaims only an unchanged stale lock with no live lease.</summary>
    /// <param name="path">Path of the stale lock.</param>
    /// <param name="observed">Timestamp used to establish the grace period.</param>
    /// <returns>True if this waiter removed the lock.</returns>
    internal static bool Reclaim(string path, DateTime observed)
    {
        using var lease = TryOpen(path);
        if (lease is null || File.GetLastWriteTimeUtc(lease._path) != observed)
            return false;
        try
        {
            JournalFileLockProtocol.Release(lease._path);
            return true;
        }
        catch (RuntimeError)
        {
            // Another protocol may already have removed the observed lock.
            return false;
        }
    }

    /// <summary>Releases only the reservation held by this lock object.</summary>
    /// <param name="owner">The acquisition to consume, including on a release failure.</param>
    /// <exception cref="RuntimeError">The caller holds no lock or the lock cannot be released.</exception>
    internal static void Release(ref JournalWriterLease? owner)
    {
        using var lease = Interlocked.Exchange(ref owner, null)
            ?? throw new RuntimeError("Error: did not possess lock");
        JournalFileLockProtocol.Release(lease._path);
    }

    /// <summary>Releases the operating system handle even when journal I/O failed.</summary>
    public void Dispose()
    {
        try
        {
            // Windows delete-on-close can deny access to the next waiter instead of
            // reporting ordinary sharing contention. Free the name before closing.
            if (OperatingSystem.IsWindows() && _created && !_handle.IsClosed)
                JournalFileLockProtocol.Release(_path + ".owner");
        }
        finally
        {
            _handle.Dispose();
        }
    }
}
