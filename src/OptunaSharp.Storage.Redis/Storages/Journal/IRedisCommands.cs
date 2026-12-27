using System;
using System.Collections.Generic;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     The few things a Redis journal asks of a client library. Each client package implements them on its library, and
///     <see cref="JournalRedisBackend" /> does everything else, so that the three backends cannot drift apart.
/// </summary>
/// <remarks>
///     Values are bytes throughout: a record is recognized by its hash, which decoding to text and back could change. Every method makes one
///     attempt and lets the library's exception through; whether to try again is decided above, by what <see cref="Classify" /> says.
/// </remarks>
internal interface IRedisCommands
{
    /// <summary>The server as the log names it, for example <c>cache.example.com:6379</c>; empty when the library does not tell.</summary>
    string Address { get; }

    /// <summary>Logical database number, or null for commands with no known shared endpoint.</summary>
    long? Database => null;

    /// <summary>Whether this client supports study operation scripts even without a published endpoint.</summary>
    bool SupportsCoordination => false;

    /// <summary>
    ///     Whether the library repeats a command by itself after its answer was lost. The journal then looks for its own record at every append,
    ///     and not only after a failure that it has seen.
    /// </summary>
    bool RepeatsCommands { get; }

    /// <summary>
    ///     A number that grows whenever a connection to a server was lost, came back or was redirected, also while nobody used it. In a
    ///     cluster a node can be replaced while a worker is busy with its objective, and this is the only trace of it.
    /// </summary>
    int Disruptions { get; }

    /// <summary>Runs a script whose reply is a flat list of strings.</summary>
    /// <param name="script">The script's text; the library may send its hash instead.</param>
    /// <param name="route">The key whose node is to run it in a cluster; null on a single server.</param>
    /// <param name="args">The arguments.</param>
    /// <returns>The reply.</returns>
    byte[][] Evaluate(string script, string? route, params byte[][] args);

    /// <summary><c>GET</c>.</summary>
    /// <param name="key">The key.</param>
    /// <returns>The value, or null when there is none.</returns>
    byte[]? Get(string key);

    /// <summary>Many <c>GET</c>s in one round trip, also when the keys belong to different nodes.</summary>
    /// <param name="keys">The keys.</param>
    /// <returns>The values in the same order, null for a missing one.</returns>
    byte[]?[] GetMany(IReadOnlyList<string> keys);

    /// <summary><c>GETRANGE</c>.</summary>
    /// <param name="key">The key.</param>
    /// <param name="start">The first byte.</param>
    /// <param name="end">The last byte, included.</param>
    /// <returns>The bytes; fewer than asked for at the end of the value, none for a missing key.</returns>
    byte[] GetRange(string key, long start, long end);

    /// <summary><c>SET</c>.</summary>
    /// <param name="key">The key.</param>
    /// <param name="value">The value.</param>
    void Set(string key, byte[] value);

    /// <summary><c>SET … NX</c>.</summary>
    /// <param name="key">The key.</param>
    /// <param name="value">The value.</param>
    /// <returns><c>false</c> when the key existed and was left alone.</returns>
    bool SetIfAbsent(string key, byte[] value);

    /// <summary><c>APPEND</c>.</summary>
    /// <param name="key">The key. One that does not exist is made, without a lifetime.</param>
    /// <param name="value">What to add at the end.</param>
    /// <returns>How long the whole value is now.</returns>
    long Append(string key, byte[] value);

    /// <summary><c>INCR</c>.</summary>
    /// <param name="key">The key.</param>
    /// <returns>The new value.</returns>
    long Increment(string key);

    /// <summary>What a failure of one of these methods means for the next step.</summary>
    /// <param name="failure">The exception.</param>
    /// <returns><see cref="StorageFailure.Outage" /> when the server is away or cannot serve now, otherwise <see cref="StorageFailure.Permanent" />.</returns>
    StorageFailure Classify(Exception failure);

    /// <summary>
    ///     Gets rid of a connection that leads to the wrong server, one that a failover has made a replica, or to none, because its machine
    ///     died without a word. The next command then asks the name service again. Does nothing for a connection that belongs to the application.
    /// </summary>
    void Renew();

    /// <summary>
    ///     The exception for a journal that cannot be opened: of the library's own kind, so that a caller's <c>catch</c> still fits, with the
    ///     reason in front.
    /// </summary>
    /// <param name="server">The server as the message names it.</param>
    /// <param name="failure">What the first command failed with.</param>
    /// <returns>The exception to throw; <paramref name="failure" /> itself when it is not the library's.</returns>
    Exception CannotOpen(string server, Exception failure);
}
