using System;
using Grpc.AspNetCore.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Server.Kestrel.Core;     // ListenOptions

namespace OptunaSharp.Storages.Grpc;

/// <summary>
///     How a storage server listens and works: the settings of <see cref="GrpcProxyServer" /> beyond Python's host, port and
///     thread pool. Every default gives what Python's server gives.
/// </summary>
/// <example>
///     A server that speaks only TLS, on the usual port:
///     <code>
///     GrpcProxyServer.RunGrpcProxyServer(storage, new GrpcProxyServerOptions
///     {
///         Host = "0.0.0.0",
///         ConfigureListener = listen => listen.UseHttps("server.pfx", password),
///     });
///     </code>
/// </example>
public sealed class GrpcProxyServerOptions
{
    private int _maxWorkers = DefaultMaxWorkers;

    /// <summary>Python's <c>ThreadPoolExecutor(max_workers=10)</c>.</summary>
    internal const int DefaultMaxWorkers = 10;

    /// <summary>
    ///     The name or address to listen on, <c>localhost</c> unless changed: a server for other machines needs <c>0.0.0.0</c> (or
    ///     one of the machine's addresses). What each kind of name binds is described at
    ///     <see cref="GrpcProxyServer.MakeServer(OptunaSharp.Storages.BaseStorage, string, int, Action{GrpcServiceOptions}?, Action{WebApplicationBuilder}?)" />.
    /// </summary>
    public string Host { get; set; } = "localhost";

    /// <summary>The port to listen on, 13000 unless changed; 0 lets the system choose a free one.</summary>
    public int Port { get; set; } = 13000;

    /// <summary>
    ///     How many storage operations the server runs at once, 10 unless changed, as in Python. Calls beyond that wait their
    ///     turn, in order. Raise it for many workers when the database is far away: with 50 ms for each operation ten threads
    ///     finish 200 operations per second, and a trial with two parameters makes ten to thirteen. Keep it below the size of the
    ///     database driver's connection pool (100 for Npgsql and MySqlConnector), or operations fail while they wait for a
    ///     connection.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is below 1.</exception>
    public int MaxWorkers
    {
        get => _maxWorkers;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            _maxWorkers = value;
        }
    }

    /// <summary>
    ///     Changes the listener itself, for TLS: <c>listen => listen.UseHttps("server.pfx", password)</c>. The port then speaks TLS
    ///     only. An endpoint that <see cref="ConfigureBuilder" /> adds comes on top of this listener and leaves it open without
    ///     encryption, also for clients that the other endpoint would refuse.
    /// </summary>
    /// <remarks>Clients connect with an <c>https://</c> address. Python Optuna's client cannot: it speaks cleartext only.</remarks>
    public Action<ListenOptions>? ConfigureListener { get; set; }

    /// <summary>
    ///     Changes the gRPC options after the defaults: interceptors (authentication, for example), compression, limits for the size
    ///     of messages, which are unlimited unless set here.
    /// </summary>
    public Action<GrpcServiceOptions>? ConfigureGrpc { get; set; }

    /// <summary>
    ///     Full access to the application before it is built: its services, logging, Kestrel. To put the storage into an application
    ///     that you host already, use <see cref="GrpcProxyServiceExtensions" /> instead.
    /// </summary>
    public Action<WebApplicationBuilder>? ConfigureBuilder { get; set; }
}
