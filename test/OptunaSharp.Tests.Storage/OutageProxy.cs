using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Storages.EFCore;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     A TCP relay in front of a real server, which a test can take away and bring back, and which can lose the answer to one
///     statement: the two things that a restart, a failover or a broken network do to a worker. The server itself keeps running, so
///     the other tests on it are not disturbed, and an outage begins and ends exactly when the test says so.
/// </summary>
/// <remarks>The statement is found in the bytes on the line, so the connection must not be encrypted.</remarks>
internal sealed class OutageProxy : IDisposable
{
    private string _host;
    private int _port;
    private readonly ConcurrentDictionary<Relay, byte> _relays = new();
    private TcpListener? _listener;
    private volatile Loss? _loss;
    private volatile Loss? _before;

    /// <summary>Advertise a virtual client id while keeping the real database session pinned.</summary>
    public RdbProvider? SessionProxy { get; set; }

    /// <summary>Pauses one statement after the client sent it but before it reaches the database.</summary>
    /// <param name="word">The statement to intercept.</param>
    /// <param name="action">Runs once on the relay thread before forwarding.</param>
    public void BeforeForward(string word, Action action)
        => _before = new Loss(Encoding.ASCII.GetBytes(word.ToLowerInvariant()), true, action);

    /// <summary>Simulates a one-way partition on existing connections and any reconnects.</summary>
    public volatile bool DropReplies;

    /// <summary>Starts to listen on a free local port.</summary>
    /// <param name="host">The server's host.</param>
    /// <param name="port">The server's port.</param>
    public OutageProxy(string host, int port)
    {
        _host = host;
        _port = port;
        Start();
    }

    /// <summary>The local port to connect to; it stays the same through every outage.</summary>
    public int Port { get; private set; }

    /// <summary>Takes the server away: open connections are cut off, and new ones are refused.</summary>
    public void Stop()
    {
        _listener?.Stop();
        _listener = null;
        foreach (Relay relay in _relays.Keys)
            relay.Cut();
    }

    /// <summary>Brings the server back. Does nothing when it is there.</summary>
    public void Start()
    {
        if (_listener is not null)
            return;
        var listener = new TcpListener(IPAddress.Loopback, Port);
        listener.Start();
        Port = ((IPEndPoint)listener.LocalEndpoint).Port;
        _listener = listener;
        _ = Task.Run(async () =>
        {
            try
            {
                while (true)
                    _ = new Relay(this, await listener.AcceptSocketAsync());
            }
            catch (Exception e) when (e is SocketException or ObjectDisposedException or InvalidOperationException)
            {
                // Stopped: the end of this listener's life.
            }
        });
    }

    /// <summary>Cuts every open connection; new ones go through at once, as after a restart that takes no time.</summary>
    public void Disconnect()
    {
        foreach (Relay relay in _relays.Keys)
            relay.Cut();
    }

    /// <summary>
    ///     New connections go to another server from now on, while the open ones stay with the old: what a managed service does after a
    ///     failover, when its name points to the new server.
    /// </summary>
    /// <param name="host">The new server's host.</param>
    /// <param name="port">The new server's port.</param>
    public void Redirect(string host, int port) => (_host, _port) = (host, port);

    /// <summary>
    ///     From now on nothing gets through on the open connections, and nobody is told: the server's machine has died, or a firewall
    ///     has forgotten the connection. New connections reach the server, as they reach the machine that takes over.
    /// </summary>
    public void Freeze()
    {
        foreach (Relay relay in _relays.Keys)
            relay.Freeze();
    }

    /// <summary>Takes the server away now and brings it back later, while the test goes on.</summary>
    /// <param name="length">How long the server is away.</param>
    public void StopFor(TimeSpan length)
    {
        Stop();
        _ = Task.Delay(length).ContinueWith(_ => Start(), TaskScheduler.Default);
    }

    /// <summary>
    ///     Cuts the connection at the next statement that contains a word. One connection is hit, once; everything after it goes
    ///     through again.
    /// </summary>
    /// <param name="word">
    ///     The word, for example <c>commit</c>; upper and lower case are the same, and a longer word that begins with it, as in
    ///     <c>READ COMMITTED</c>, does not count.
    /// </param>
    /// <param name="reached">
    ///     <c>true</c> when the server gets the statement and carries it out, and only its answer is lost; <c>false</c> when the
    ///     statement is lost before it reaches the server. The client cannot tell the two apart.
    /// </param>
    /// <param name="meanwhile">Runs after the server's side is closed and before the client notices anything.</param>
    /// <returns>A handle that says whether it has happened.</returns>
    public Loss Lose(string word, bool reached = true, Action? meanwhile = null)
        => _loss = new Loss(Encoding.ASCII.GetBytes(word.ToLowerInvariant()), reached, meanwhile);

    /// <summary>Stops for good and closes every connection.</summary>
    public void Dispose() => Stop();

    /// <summary>One loss that a test has ordered.</summary>
    /// <param name="word">The word in lower case.</param>
    /// <param name="reached">Whether the server gets the statement.</param>
    /// <param name="meanwhile">What happens before the client notices.</param>
    internal sealed class Loss(byte[] word, bool reached, Action? meanwhile)
    {
        private int _taken;
        private volatile bool _happened;

        /// <summary>Whether the server gets the statement.</summary>
        public bool Reached { get; } = reached;

        /// <summary>Whether a connection has been cut because of this order.</summary>
        public bool Happened => _happened;

        /// <summary>Whether some bytes on their way to the server contain the word; only the first who asks gets a yes.</summary>
        /// <param name="bytes">The bytes.</param>
        /// <returns><c>true</c> for the connection that is to be cut.</returns>
        public bool Takes(ReadOnlySpan<byte> bytes)
        {
            for (int i = 0; i + word.Length <= bytes.Length; i++)
            {
                // In particular, SET AUTOCOMMIT can precede the write and its actual COMMIT.
                if (i > 0 && char.IsAsciiLetter((char)bytes[i - 1]))
                    continue;
                int n = 0;
                while (n < word.Length && char.ToLowerInvariant((char)bytes[i + n]) == word[n])
                    n++;
                if (n == word.Length && (i + n == bytes.Length || !char.IsAsciiLetter((char)bytes[i + n])))
                    return Interlocked.Exchange(ref _taken, 1) == 0;
            }
            return false;
        }

        /// <summary>Runs the test's part and notes that the loss has happened.</summary>
        public void Carry()
        {
            meanwhile?.Invoke();
            _happened = true;
        }
    }

    /// <summary>One client's connection and its counterpart to the server.</summary>
    private sealed class Relay
    {
        private readonly OutageProxy _proxy;
        private readonly Socket _client;
        private readonly Socket _server = new(SocketType.Stream, ProtocolType.Tcp);
        private volatile Loss? _losing;
        private volatile bool _frozen;
        private volatile bool _interleaving;

        /// <summary>Connects to the server and begins to copy in both directions.</summary>
        /// <param name="proxy">The proxy.</param>
        /// <param name="client">The accepted connection.</param>
        public Relay(OutageProxy proxy, Socket client)
        {
            _proxy = proxy;
            _client = client;
            _client.NoDelay = _server.NoDelay = true;
            _proxy._relays[this] = 0;
            _ = Task.Run(async () =>
            {
                try
                {
                    await _server.ConnectAsync(_proxy._host, _proxy._port);
                    await Task.WhenAny(ToServer(), ToClient());
                }
                catch (Exception e) when (e is SocketException or ObjectDisposedException)
                {
                    // The server cannot be reached; the client is told so below.
                }
                finally
                {
                    // Lose closes the server before running the competing action. The reverse
                    // pump can finish first, but only Lose may notify the client in that case.
                    if (!_interleaving)
                        Cut();
                }
            });
        }

        /// <summary>Swallows everything from now on, in both directions, and leaves both sides open.</summary>
        public void Freeze() => _frozen = true;

        /// <summary>Closes both sides at once, with a reset, as a crash does. Safe to call again.</summary>
        public void Cut()
        {
            _proxy._relays.TryRemove(this, out _);
            _server.Close(0);
            _client.Close(0);
        }

        private async Task ToServer()
        {
            var buffer = new byte[65536];
            for (int n; (n = await _client.ReceiveAsync(buffer)) > 0;)
            {
                if (_frozen)
                    continue;
                if (_proxy._before is { } probe && probe.Takes(buffer.AsSpan(0, n)))
                    probe.Carry();
                if (_proxy._loss is { } loss && loss.Takes(buffer.AsSpan(0, n)))
                {
                    if (!loss.Reached)
                    {
                        Lose(loss);
                        return;
                    }
                    _losing = loss; // before the statement goes out, so that its answer cannot slip through
                }
                await SendAll(_server, buffer.AsMemory(0, n));
            }
        }

        // Read whole frames so a split TCP packet cannot leave half an id in the greeting.
        // Only the server-assigned session id changes. Subsequent SQL runs on the same socket.
        private async Task ForwardGreeting(RdbProvider provider, byte[] buffer)
        {
            using var stream = new NetworkStream(_server, ownsSocket: false);
            if (provider == RdbProvider.MySql)
            {
                await stream.ReadExactlyAsync(buffer.AsMemory(0, 4));
                int size = BinaryPrimitives.ReadInt32LittleEndian(buffer) & 0xffffff;
                await stream.ReadExactlyAsync(buffer.AsMemory(4, size));
                int id = Array.IndexOf(buffer, (byte)0, 5, size - 1) + 1; // after the version string
                buffer[id + 3] ^= 0x40;
                await SendAll(_client, buffer.AsMemory(0, size + 4));
                return;
            }

            do
            {
                await stream.ReadExactlyAsync(buffer.AsMemory(0, 5));
                int size = BinaryPrimitives.ReadInt32BigEndian(buffer.AsSpan(1)) + 1;
                await stream.ReadExactlyAsync(buffer.AsMemory(5, size - 5));
                if (buffer[0] == 'K') // BackendKeyData
                    buffer[5] ^= 0x40;
                await SendAll(_client, buffer.AsMemory(0, size));
            } while (buffer[0] != 'Z'); // ReadyForQuery
        }

        private async Task ToClient()
        {
            var buffer = new byte[65536];
            if (_proxy.SessionProxy is { } provider)
                await ForwardGreeting(provider, buffer);
            for (int n; (n = await _server.ReceiveAsync(buffer)) > 0;)
            {
                if (_frozen || _proxy.DropReplies)
                    continue;
                if (_losing is { } loss)
                {
                    Lose(loss); // the server has answered, so the statement is done
                    return;
                }
                await SendAll(_client, buffer.AsMemory(0, n));
            }
        }

        private static async Task SendAll(Socket to, ReadOnlyMemory<byte> bytes)
        {
            while (bytes.Length > 0)
                bytes = bytes[await to.SendAsync(bytes)..];
        }

        private void Lose(Loss loss)
        {
            _interleaving = true;
            _server.Close(0);
            try
            {
                loss.Carry();
            }
            finally
            {
                Cut();
            }
        }
    }
}

[TestClass]
public sealed class OutageProxyTests
{
    [TestMethod]
    public async Task DroppedRequest_NotifiesTheCallerOnlyAfterTheCompetingAction()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        using var proxy = new OutageProxy("127.0.0.1", ((IPEndPoint)listener.LocalEndpoint).Port);
        using var writer = new TcpClient();
        await writer.ConnectAsync(IPAddress.Loopback, proxy.Port);
        using var server = await listener.AcceptTcpClientAsync().WaitAsync(TimeSpan.FromSeconds(5));
        // Get both relay directions running before ordering the loss.
        await server.GetStream().WriteAsync(new byte[] { 1 });
        await writer.GetStream().ReadExactlyAsync(new byte[1]);
        using var entered = new ManualResetEventSlim();
        using var proceed = new ManualResetEventSlim();
        var lost = proxy.Lose("commit", reached: false, meanwhile: () =>
        {
            entered.Set();
            proceed.Wait(TimeSpan.FromSeconds(5));
        });
        try
        {
            await writer.GetStream().WriteAsync(Encoding.ASCII.GetBytes("commit"));
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(5)));
            Assert.IsFalse(writer.Client.Poll(400_000, SelectMode.SelectRead),
                "A retry can start before the competing writer runs.");
        }
        finally
        {
            proceed.Set();
            Assert.IsTrue(SpinWait.SpinUntil(() => lost.Happened, TimeSpan.FromSeconds(5)));
        }
    }
}
