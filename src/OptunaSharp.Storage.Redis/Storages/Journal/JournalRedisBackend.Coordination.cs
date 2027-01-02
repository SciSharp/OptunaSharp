using System;
using System.Globalization;
using System.Threading;

namespace OptunaSharp.Storages.Journal;

/// <summary>Coordinates compound study operations using expiring tokens on the journal server.</summary>
public abstract partial class JournalRedisBackend
{
    private const int LeaseMilliseconds = 6000;
    // A grant can satisfy the first read when the reader is already current. A changed
    // counter or mark takes the ordinary read / repair path after acquiring the token.
    private const string TakeAndCheck = """
        if redis.call('get', ARGV[4]) ~= ARGV[5] and
           not redis.call('set', ARGV[4], ARGV[5], 'NX', 'PX', ARGV[6]) then return {'wait'} end

        """ + RedisJournalProtocol.CheckHistory + "return {'ok', text(last), raised}";

    // The normal read-back still checks the actual stored bytes. Give up the turn in
    // that command only when the one record we just wrote is the one we read back.
    private const string ReadAndRelease = "local function read()\n" + RedisJournalProtocol.ReadLogsScript + """

        end
        local reply = read()
        if reply[1] == 'ok' and reply[4] == ARGV[9] and redis.call('get', ARGV[7]) == ARGV[8] then
          redis.call('set', ARGV[7], '', 'PX', 1)
          reply[1] = 'released'
        end
        return reply
        """;

    private const string RenewOperation = """
        if redis.call('get', ARGV[1]) ~= ARGV[2] then return {'lost'} end
        redis.call('set', ARGV[1], ARGV[2], 'PX', ARGV[3])
        return {'ok'}
        """;

    // The owner check and the append must run in a single command. Leave the
    // ordinary journal protocol, its argument numbering and stored bytes intact.
    private const string GuardedAppend = """
        if redis.call('get', ARGV[#ARGV - 1]) ~= ARGV[#ARGV] then return {'lost'} end
        table.remove(ARGV)
        table.remove(ARGV)

        """ + RedisJournalProtocol.AppendLogScript;

    /// <inheritdoc />
    internal override IStorageOperation AcquireOperation(string operation, int id, CancellationToken stop,
        (int Next, string Mark)? cursor)
    {
        string key = string.Create(CultureInfo.InvariantCulture, $"{_prefix}:optunasharp:{operation}:{id}");
        byte[] token = Bytes(Guid.NewGuid().ToString("N"));
        while (true)
        {
            stop.ThrowIfCancellationRequested();
            if (_scripted && cursor is { } position)
            {
                var reply = Run(_ => _redis.Evaluate(TakeAndCheck, _route, Bytes(_prefix), Bytes(position.Next),
                    Bytes(position.Mark), Bytes(key), token, Bytes(LeaseMilliseconds)));
                if (!Says(reply, "wait"))
                {
                    var lease = new Operation(this, key, token);
                    if (Says(reply, "ok") && Number(reply[1]) == position.Next - 1 && reply[2].Length == 0)
                        lease.Checked = position;
                    return lease;
                }
            }
            else if (Says(Run(_ => _redis.Evaluate(RedisJournalProtocol.TakeTurnScript, Route(key),
                Bytes(key), token, Bytes(LeaseMilliseconds))), "ok"))
                return new Operation(this, key, token);
            // No fall-through on contention. A dead worker's ownership expires on the server.
            int delay = Random.Shared.Next(15, 46);
            if (stop.CanBeCanceled)
                stop.WaitHandle.WaitOne(delay);
            else
                Sleep(TimeSpan.FromMilliseconds(delay));
        }
    }

    /// <summary>Renews one operation independently of a user sampler and never revives expired ownership.</summary>
    private sealed class Operation : IStorageOperation
    {
        /// <summary>The backend whose journal is protected.</summary>
        internal readonly JournalRedisBackend Owner;
        /// <summary>The operation key under the journal prefix.</summary>
        internal readonly byte[] Key;
        /// <summary>The value required for renewal, publication and release.</summary>
        internal readonly byte[] Token;
        private readonly string? _route;
        private readonly Turn _turn;
        private readonly Timer _timer;
        private int _renewing;
        private volatile bool _unconfirmed;

        /// <summary>The exact cursor verified on acquisition, consumed by the first replay.</summary>
        internal (int Next, string Mark)? Checked;
        /// <summary>Whether the sampler has returned and the final append is due.</summary>
        internal bool Publishing;
        /// <summary>Expected record for a combined read and release after the final append.</summary>
        internal byte[]? ReadBack;
        /// <summary>Whether the server already ended the turn during read-back.</summary>
        internal bool Released;

        /// <summary>Starts renewing the token acquired by this operation.</summary>
        /// <param name="owner">The journal sharing its command adapter.</param>
        /// <param name="key">Operation-specific key under the journal's prefix.</param>
        /// <param name="token">The unique token stored on the server.</param>
        internal Operation(JournalRedisBackend owner, string key, byte[] token)
        {
            Owner = owner;
            Key = Bytes(key);
            Token = token;
            _route = owner.Route(key);
            _turn = new Turn(owner, key, token);
            _timer = new Timer(static state => ((Operation)state!).Renew(), this,
                LeaseMilliseconds / 3, LeaseMilliseconds / 3);
        }

        /// <summary>Extends a live lease. A failed renewal never authorizes a write.</summary>
        private void Renew()
        {
            if (Interlocked.Exchange(ref _renewing, 1) != 0)
                return;
            try
            {
                // A one-way partition can deliver every renewal and lose every reply.
                // Never send the next one until the previous round trip succeeded.
                if (!_unconfirmed)
                    _unconfirmed = !Says(Owner._redis.Evaluate(RenewOperation, _route, Key, Token,
                        Bytes(LeaseMilliseconds)), "ok");
            }
            catch (Exception)
            {
                _unconfirmed = true;
            }
            finally { Volatile.Write(ref _renewing, 0); }
        }

        /// <inheritdoc />
        public void Verify()
        {
            if (_unconfirmed)
                throw Lost();
            if (Owner._scripted && StudyOperationScope.Current == this)
            {
                // GuardedAppend checks the token atomically with the write. Legacy RPC
                // streams and a journal spanning multiple slots need a separate check.
                Publishing = true;
                return;
            }
            if (!Says(Owner.Run(_ => Owner._redis.Evaluate(RenewOperation, _route, Key, Token,
                Bytes(LeaseMilliseconds))), "ok"))
                throw Lost();
        }

        /// <summary>Reports an expired or replaced operation to its original caller.</summary>
        /// <returns>An error before any stale journal entry is written.</returns>
        internal static InvalidOperationException Lost()
            => new("The worker lost ownership of its Redis study operation.");

        /// <inheritdoc />
        public void Dispose()
        {
            _timer.Dispose();
            if (!Released)
                _turn.Dispose();
        }
    }
}
