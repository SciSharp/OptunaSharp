using System;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace OptunaSharp.Internal;

/// <summary>Durable file synchronization and same-directory publication for persistent stores.</summary>
internal static class DurableFile
{
    private const int Interrupted = 4; // EINTR on Linux and Darwin

    /// <summary>Drains managed buffers and checks the disk flush on the same descriptor.</summary>
    /// <param name="file">The open writer.</param>
    /// <exception cref="IOException">The filesystem rejected the flush.</exception>
    internal static void Flush(FileStream file)
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS())
        {
            file.Flush(flushToDisk: true);
            return;
        }

        // Older Unix runtime wrappers can turn a failed flush into a positive
        // result that FileStream treats as success (dotnet/runtime#124725).
        file.Flush(flushToDisk: false);
        var handle = file.SafeFileHandle;
        if (OperatingSystem.IsMacOS())
        {
            const int fullSync = 51; // Darwin F_FULLFSYNC
            while (true)
            {
                if (Fcntl(handle, fullSync) >= 0)
                    return;
                int error = Marshal.GetLastPInvokeError();
                if (error == Interrupted)
                    continue;
                if (!CanFallBackToFsync(error))
                    throw Failure(file.Name, error);
                break;
            }
        }
        Sync(handle, file.Name);
    }

    /// <summary>Allows ordinary fsync only when Darwin does not support the full-flush request.</summary>
    /// <param name="error">Darwin errno from F_FULLFSYNC.</param>
    /// <returns>True for EINVAL, ENOTTY, ENOTSUP and EOPNOTSUPP.</returns>
    internal static bool CanFallBackToFsync(int error) => error is 22 or 25 or 45 or 102;

    /// <summary>Commits the directory entry after creating or renaming a file on Unix.</summary>
    /// <param name="path">An absolute file path in the directory to flush.</param>
    /// <exception cref="IOException">Opening or flushing the directory failed.</exception>
    internal static void SyncParent(string path)
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS())
            return;
        string directory = Path.GetDirectoryName(path)!;
        int flags = OperatingSystem.IsMacOS() ? 0x100000 | 0x1000000 : 0x10000 | 0x80000; // O_DIRECTORY | O_CLOEXEC
        int descriptor;
        while ((descriptor = Open(directory, flags)) < 0)
        {
            int error = Marshal.GetLastPInvokeError();
            if (error != Interrupted)
                throw Failure(directory, error);
        }
        using var handle = new SafeFileHandle((IntPtr)descriptor, ownsHandle: true);
        Sync(handle, directory);
    }

    /// <summary>Writes and syncs a private file, then publishes it at its final name.</summary>
    /// <param name="path">The final file name.</param>
    /// <param name="write">Writes the complete content without disposing the stream.</param>
    /// <param name="overwrite">Whether to replace an existing destination.</param>
    /// <exception cref="IOException">The content could not be saved or published.</exception>
    internal static void Publish(string path, Action<Stream> write, bool overwrite)
    {
        string target = Path.GetFullPath(path);
        string staging = Path.Combine(Path.GetDirectoryName(target)!, $".optuna-{Guid.NewGuid():N}.tmp");
        var stream = new FileStream(staging, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None);
        try
        {
            using (stream)
            {
                write(stream);
                Flush(stream);
            }
            File.Move(staging, target, overwrite);
        }
        catch
        {
            // Preserve the original write error if the filesystem also rejects cleanup.
            try { File.Delete(staging); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            throw;
        }
        SyncParent(target);
    }

    /// <summary>Retries interrupted syncs without repeating the write.</summary>
    /// <param name="handle">The file or directory being synced.</param>
    /// <param name="path">The path for diagnostics.</param>
    private static void Sync(SafeFileHandle handle, string path)
    {
        while (Fsync(handle) != 0)
        {
            int error = Marshal.GetLastPInvokeError();
            if (error != Interrupted)
                throw Failure(path, error);
        }
    }

    /// <summary>Preserves errno in the exception in the same way as FileStream.</summary>
    /// <param name="path">The affected file or directory.</param>
    /// <param name="error">Native error code.</param>
    /// <returns>An exception describing the failed sync.</returns>
    private static IOException Failure(string path, int error)
        => new($"Could not sync '{path}' to disk ({Marshal.GetPInvokeErrorMessage(error)}).", error);

    /// <summary>Synchronizes a Unix file descriptor.</summary>
    /// <param name="handle">The open file or directory.</param>
    /// <returns>Zero on success, or minus one with errno set on failure.</returns>
    [DllImport("libc", EntryPoint = "fsync", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static extern int Fsync(SafeFileHandle handle);

    /// <summary>Requests a full flush on Darwin.</summary>
    /// <param name="handle">The open file.</param>
    /// <param name="command">The argument-free operation.</param>
    /// <returns>Zero on success, or minus one on failure.</returns>
    [DllImport("libc", EntryPoint = "fcntl", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static extern int Fcntl(SafeFileHandle handle, int command);

    /// <summary>Opens a Unix directory for synchronization.</summary>
    /// <param name="path">Directory name.</param>
    /// <param name="flags">Platform directory and close-on-exec flags.</param>
    /// <returns>An owned descriptor or minus one on failure.</returns>
    [DllImport("libc", EntryPoint = "open", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static extern int Open([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int flags);
}
