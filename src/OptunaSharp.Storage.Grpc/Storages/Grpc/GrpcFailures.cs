using System;
using System.IO;
using System.Net.Http;
using System.Net.Sockets;
using Grpc.Core;
using OptunaSharp.Internal;             // OutageWatch, StorageFailure

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     What a failed call means to the client: an answer that it has to accept, or a server that is away and worth waiting for.
/// </summary>
internal static class GrpcFailures
{
    /// <summary>HTTP/2's error code for "you send too much of something", with which a server closes a connection that pings too often.</summary>
    private const long EnhanceYourCalm = 0xb;

    /// <summary>Tells an outage from an answer, for <see cref="OutageWatch" />.</summary>
    /// <param name="e">What the call failed with.</param>
    /// <returns><see cref="StorageFailure.Outage" /> when the server gave no answer, else <see cref="StorageFailure.Permanent" />.</returns>
    /// <remarks>
    ///     Conflicts between workers do not show here: the storage behind the server repeats those operations itself.
    /// </remarks>
    internal static StorageFailure Classify(Exception e)
        => e is RpcException rpc && !IsAnswer(rpc) ? StorageFailure.Outage : StorageFailure.Permanent;

    /// <summary>Recognizes an unacknowledged mutation for which a second dispatch may duplicate work.</summary>
    /// <param name="error">The original unary failure.</param>
    /// <returns>Whether the result must be looked up by the original call id.</returns>
    internal static bool Uncertain(RpcException error)
    {
        if (IsAnswer(error))
            return false;
        for (Exception? cause = error.Status.DebugException; cause is not null; cause = cause.InnerException)
            if (cause is SocketException { SocketErrorCode: SocketError.ConnectionRefused or SocketError.HostNotFound
                or SocketError.NetworkUnreachable or SocketError.HostUnreachable })
                return false;
        return true;
    }

    /// <summary>Whether the server, or the storage behind it, has answered the call, if only with a refusal.</summary>
    /// <param name="e">What the call failed with.</param>
    /// <returns><c>false</c> when the connection broke or never came about, or the server says that it cannot serve now.</returns>
    /// <remarks>
    ///     The status code alone does not tell. A connection that a server closes in the orderly way, as every server does when it
    ///     stops and as nginx does after a thousand requests, ends the call under way with <c>INTERNAL</c> ("HTTP/2 error code
    ///     'NO_ERROR'"), and a reset with <c>CANCELLED</c> or <c>RESOURCE_EXHAUSTED</c>. What they have in common is an exception of
    ///     the client's own HTTP stack behind the status.
    /// </remarks>
    internal static bool IsAnswer(RpcException e)
    {
        for (Exception? cause = e.Status.DebugException; cause is not null; cause = cause.InnerException)
        {
            if (cause is HttpRequestException or IOException or SocketException)
                return false;
        }
        // An ingress says UNAVAILABLE (HTTP 502, 503 and 504) when no server stands behind it, and so does an OptunaSharp server
        // that is stopping or whose database is away. DEADLINE_EXCEEDED appears only where the application sets deadlines.
        return e.StatusCode is not (StatusCode.Unavailable or StatusCode.DeadlineExceeded);
    }

    /// <summary>
    ///     Whether the server cut the call off because the client asked too often whether it is still there. grpc's own server, which
    ///     is Python Optuna's, allows one ping in five minutes while it sends nothing itself, and takes the fourth one too many as
    ///     abuse; a call of more than a minute or two, such as the first read of a very large study, then never ends.
    /// </summary>
    /// <param name="e">What the call failed with.</param>
    /// <returns><c>true</c> when the next attempt should ping less often.</returns>
    internal static bool ObjectsToPings(RpcException e)
    {
        for (Exception? cause = e.Status.DebugException; cause is not null; cause = cause.InnerException)
        {
            if (cause is HttpProtocolException { ErrorCode: EnhanceYourCalm })
                return true;
        }
        // The words of the status for the call that was cut off, and of the message with which the connection is closed.
        return e.Status.Detail.Contains("Too many pings", StringComparison.OrdinalIgnoreCase)
               || e.Status.Detail.Contains("too_many_pings", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Why a call failed, in a few words for the log.</summary>
    /// <param name="e">What the call failed with.</param>
    /// <returns>For example <c>Connection refused (storage:13000)</c>, or the words of the ingress or the server that answered.</returns>
    internal static string Reason(Exception e)
    {
        if (e is not RpcException rpc)
            return OutageWatch.Reason(e);
        for (Exception? cause = rpc.Status.DebugException; cause is not null; cause = cause.InnerException)
        {
            switch (cause)
            {
                // The HTTP stack's own message is a sentence about frames that explains nothing to the person who reads the log.
                case HttpProtocolException { ErrorCode: 0 }:
                    return "it closed the connection";
                case HttpProtocolException { ErrorCode: 1 }:
                    return "the connection broke, or a ping was not answered";
                // A machine that is gone. The innermost message says that an operation was canceled.
                case TimeoutException:
                    return "no answer to the attempt to connect";
            }
        }
        if (rpc.Status.DebugException is { } client)
            return OutageWatch.Reason(client);
        return rpc.Status.Detail.Length > 0 ? OutageWatch.Reason(new Exception(rpc.Status.Detail)) : rpc.StatusCode.ToString();
    }
}
