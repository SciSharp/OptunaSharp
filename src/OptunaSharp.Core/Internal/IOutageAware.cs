namespace OptunaSharp.Internal;

/// <summary>
///     A storage that looks after its server's outages itself, so that Core can ask it how long it waits, and whether it has
///     already told the log that the server is away. Storages on the local disk do not implement it; a storage that wraps
///     another one passes the inner one's watch on.
/// </summary>
internal interface IOutageAware
{
    /// <summary>The watch the storage shares between its threads, or null when no server is behind it.</summary>
    OutageWatch? Outages { get; }
}
