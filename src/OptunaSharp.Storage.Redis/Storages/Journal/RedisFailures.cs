using System;
using System.Globalization;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages.Journal;

/// <summary>
///     Reads the meaning out of the texts in which Redis and its client libraries report a failure. Redis begins an error with a code word;
///     the libraries hand the text on as it is, or without the general <c>ERR</c>.
/// </summary>
internal static class RedisFailures
{
    // What a server says that is there but cannot serve now, and will again: it loads its data after a restart, has just become a replica, has
    // lost its master, waits for a cluster to agree, is full, cannot write to its disk, runs somebody's long script, misses its replicas, or has
    // forgotten the scripts it knew.
    private static readonly string[] _passing =
    {
        "LOADING", "READONLY", "MASTERDOWN", "CLUSTERDOWN", "TRYAGAIN", "OOM", "MISCONF", "BUSY", "NOREPLICAS", "NOSCRIPT",
    };

    /// <summary>The message for a journal that cannot be opened.</summary>
    /// <param name="server">The server as the log names it.</param>
    /// <param name="failure">The library's exception.</param>
    /// <returns>One sentence.</returns>
    public static string CannotOpen(string server, Exception failure) => $"{server} cannot be used: {Reason(failure)}.";

    /// <summary>Whether a server's error will pass.</summary>
    /// <param name="message">The error's text.</param>
    /// <returns><c>true</c> when it is worth waiting.</returns>
    public static bool IsPassing(string message)
    {
        foreach (string code in _passing)
            if (HasCode(message, code))
                return true;
        // Without a code of its own; the server closes the connection afterwards.
        return message.Contains("max number of clients reached", StringComparison.Ordinal);
    }

    /// <summary>Whether a failure says that the server has become a replica, which a connection that stays open does not get over.</summary>
    /// <param name="failure">The library's exception.</param>
    /// <returns><c>true</c> when it does.</returns>
    public static bool IsReadOnly(Exception failure) => HasCode(failure.Message, "READONLY");

    /// <summary>Whether the server refuses a command to this user, or does not know it, as managed services do with some.</summary>
    /// <param name="failure">The library's exception.</param>
    /// <returns><c>true</c> when the same can be tried with other commands.</returns>
    public static bool IsRefused(Exception failure)
        => HasCode(failure.Message, "NOPERM")
            || failure.Message.Contains("ACL failure", StringComparison.Ordinal) // the same inside a script, since Redis 7
            || failure.Message.Contains("unknown command", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    ///     Whether an error has a code. Servers before Redis 7 wrap the error of a command inside a script into a sentence of their own, where the
    ///     code stands behind a minus sign.
    /// </summary>
    /// <param name="message">The error's text.</param>
    /// <param name="code">The code in capitals.</param>
    /// <returns><c>true</c> when it has.</returns>
    public static bool HasCode(string message, string code)
        => message.StartsWith(code + " ", StringComparison.Ordinal) || message.Contains("-" + code + " ", StringComparison.Ordinal);

    /// <summary>
    ///     Why a command failed, in a few words: the innermost message, without the client's state that StackExchange.Redis appends to it.
    /// </summary>
    /// <param name="failure">The library's exception.</param>
    /// <returns>One line without a final period.</returns>
    public static string Reason(Exception failure)
    {
        string text = OutageWatch.Reason(failure);
        // What the library adds to the server's own words.
        foreach (string prefix in new[] { "SimpleError: ", "Error: " })
            if (text.StartsWith(prefix, StringComparison.Ordinal))
                text = text[prefix.Length..];
        // "Timeout performing EVAL (5000ms), next: ..., inst: 0, ..." and "Timeout awaiting response (outbound=...": what follows describes the client.
        if (text.StartsWith("Timeout performing", StringComparison.Ordinal) || text.StartsWith("Timeout awaiting", StringComparison.Ordinal))
        {
            int open = text.IndexOf('('), close = text.IndexOf("ms)", StringComparison.Ordinal);
            return open >= 0 && close > open && double.TryParse(
                    text.AsSpan(open + 1, close - open - 1), NumberStyles.AllowThousands, CultureInfo.InvariantCulture, out double ms)
                ? $"no answer within {OutageWatch.Text(TimeSpan.FromMilliseconds(ms))}"
                : "no answer in time";
        }
        if (text.Contains("ConnectTimeout", StringComparison.Ordinal) || text.StartsWith("The operation was canceled", StringComparison.Ordinal)
            || text == "Socket is not connected") // ServiceStack.Redis, after its time limit for connecting
            return "no answer to the attempt to connect";
        // "UnableToConnect on db.example.com:6379/Interactive, Initializing/NotStarted, last: NONE, ...", or "SocketClosed on ...", with byte counts.
        int on = text.IndexOf(" on ", StringComparison.Ordinal), line = text.IndexOf("/Interactive", StringComparison.Ordinal);
        if (on > 0 && line > on)
            return $"no connection to {text[(on + 4)..line]}";
        foreach (string noise in _noise)
        {
            int at = text.IndexOf(noise, StringComparison.Ordinal);
            if (at > 0)
                text = text[..at];
        }
        return text.TrimEnd(' ', '.');
    }

    // Where StackExchange.Redis leaves the reason and goes on with the state of the client.
    private static readonly string[] _noise =
    {
        " - Last Connection Exception", " Attempted command: ", ", command=", ", mc: ", "; IOCP", ", inst: ", " (Please take a look", ", last-read: ", ", origin: ",
    };
}
