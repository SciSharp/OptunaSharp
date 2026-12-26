using System;
using System.Threading.Tasks;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     A <see cref="JournalStorage" /> that closes its backend when it is disposed. A plain one leaves that to whoever has built the backend; for a container
///     that has built both, nobody else would do it.
/// </summary>
/// <param name="backend">The backend. Closing it twice must do no harm, because the container may hold it as well.</param>
internal sealed class OwningJournalStorage(BaseJournalBackend backend) : JournalStorage(backend), IDisposable, IAsyncDisposable
{
    /// <summary>Closes the backend's connection. The storage must not be used any more then.</summary>
    public void Dispose() => (backend as IDisposable)?.Dispose();

    /// <summary>Closes the backend's connection, without holding a thread meanwhile where the client can do that.</summary>
    /// <returns>A task that ends when it is closed.</returns>
    public async ValueTask DisposeAsync()
    {
        if (backend is IAsyncDisposable closing)
            await closing.DisposeAsync().ConfigureAwait(false);
        else
            Dispose();
    }
}
