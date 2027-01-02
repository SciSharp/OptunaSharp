using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Storages;

/// <summary>
///     The backend contract <see cref="CachedStorage" /> wraps — the internal RDBStorage surface
///     it drives in Python (<c>_create_new_trial</c>, <c>_set_trial_param</c>,
///     <c>_get_best_trial_id</c>, <c>_get_trials</c>). The Tier X
///     <c>OptunaSharp.Storage.Sqlite</c>/<c>EFCore</c> RDB storages implement this
///     (PORTING_PLAN 4.1/4.2); the wrapper itself is Tier N because the read-through cache logic
///     is reused there unchanged.
/// </summary>
public interface ICachedStorageBackend : IBaseHeartbeat
{
    /// <summary>Python <c>RDBStorage._create_new_trial</c>: create and return the full frozen trial.</summary>
    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="templateTrial">Optional record to copy; null creates a new running trial with empty observations.</param>
    /// <returns>The created trial including assigned storage identifier and per-study number.</returns>
    /// <exception cref="NumSharp.KeyError">The study does not exist.</exception>
    FrozenTrial CreateNewTrialFull(int studyId, FrozenTrial? templateTrial = null);

    /// <summary>Python <c>RDBStorage._set_trial_param</c> with the cached distribution shortcut.</summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    /// <param name="cachedDistribution">Previously cached distribution, or null when the backend must load it.</param>
    /// <exception cref="NumSharp.KeyError">The trial does not exist.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The trial has finished.</exception>
    /// <exception cref="NumSharp.ValueError">The proposed and stored distributions are incompatible.</exception>
    void SetTrialParamWithCachedDistribution(
        int trialId,
        string paramName,
        double paramValueInternal,
        BaseDistribution distribution,
        BaseDistribution? cachedDistribution);

    /// <summary>Python <c>RDBStorage._get_best_trial_id</c>.</summary>
    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="direction">Direction used to order completed objective values.</param>
    /// <returns>Identifier of the best completed trial according to the supplied direction.</returns>
    /// <exception cref="NumSharp.ValueError">The study has no completed trials.</exception>
    int GetBestTrialId(int studyId, StudyDirection direction);

    /// <summary>
    ///     Python <c>RDBStorage._get_trials(study_id, states, included_trial_ids, trial_id_greater_than)</c>:
    ///     trials whose ID is in <paramref name="includedTrialIds" /> or greater than
    ///     <paramref name="trialIdGreaterThan" />.
    /// </summary>
    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="states">States to include; null includes every state.</param>
    /// <param name="includedTrialIds">Identifiers to fetch even when at or below the high-water mark.</param>
    /// <param name="trialIdGreaterThan">Exclusive identifier threshold for fetching trials created since the previous refresh.</param>
    /// <returns>Trials satisfying the state filter and either identifier selection condition.</returns>
    List<FrozenTrial> GetTrialsPartial(
        int studyId,
        IReadOnlyCollection<TrialState>? states,
        IReadOnlyCollection<int> includedTrialIds,
        int trialIdGreaterThan);
}

/// <summary>Guards cache shortcuts for backends that can recycle study and trial identifiers.</summary>
internal interface IVersionedCacheBackend
{
    /// <summary>Changes when another connection commits or this backend deletes a study.</summary>
    long CacheVersion { get; }

    /// <summary>Checks the cached distribution's version inside the write transaction.</summary>
    /// <param name="trialId">Trial to update.</param>
    /// <param name="paramName">Parameter to store.</param>
    /// <param name="value">Internal numeric representation.</param>
    /// <param name="distribution">Distribution of the new value.</param>
    /// <param name="cached">Previously validated distribution.</param>
    /// <param name="version">Version that supplied the cached distribution.</param>
    void SetTrialParamAtVersion(int trialId, string paramName, double value,
        BaseDistribution distribution, BaseDistribution cached, long version);
}

/// <summary>
///     A wrapper class of storage backends. Port of
///     <c>optuna/storages/_cached_storage.py: _CachedStorage</c> (public in C# so the satellite
///     RDB packages can compose with it).
///
///     <para><b>Data persistence</b> — this class does not guarantee that write operations are
///     logged into a persistent storage, even when write methods succeed. Thus, when process
///     failure occurs, some writes might be lost. As exceptions, when a persistent storage is
///     available, any writes on any attributes of Study and writes on state of Trial are
///     guaranteed to be persistent. Additionally, any preceding writes on any attributes of
///     Trial are guaranteed to be written into a persistent storage before writes on state of
///     Trial succeed. The same applies for param, user_attrs, system_attrs and
///     intermediate_values attributes.</para>
/// </summary>
public class CachedStorage : BaseStorage, IBaseHeartbeat, IOutageAware
{
    private sealed class StudyInfo
    {
        // Trial number to corresponding FrozenTrial.
        /// <summary>Cached trials keyed by their per-study number.</summary>
        internal readonly Dictionary<int, FrozenTrial> Trials = new();

        /// <summary>
        ///     The same cached records indexed by trial number (Rustuna plan 13, item S10), so reads walk them in number
        ///     order instead of sorting the dictionary on every call. A number not cached yet holds a null placeholder,
        ///     counted in <see cref="MissingNumbers" />: a local create can cache trial n + 1 before a sync brings in a
        ///     trial n another worker created.
        /// </summary>
        /// <remarks>
        ///     Elements are only ever replaced by whole records the backend returned, never changed in place, and
        ///     placeholders are only appended or filled, never written over a record. That is what lets
        ///     <see cref="GetTrialsPrefixView" /> wrap this list without the lock.
        /// </remarks>
        internal readonly List<FrozenTrial> ByNumber = new();

        /// <summary>How many null placeholders <see cref="ByNumber" /> holds; zero means it is the whole cache in order.</summary>
        internal int MissingNumbers;
        // Trials which require storage access to read latest attributes.
        /// <summary>Trial identifiers that must be refreshed because their state can still change.</summary>
        internal readonly HashSet<int> UnfinishedTrialIds = new();
        /// <summary>Highest finished identifier covered by a complete backend refresh.</summary>
        internal int LastFinishedTrialId = -1;
        // Cache distributions to avoid storage access on distribution consistency check.
        /// <summary>Previously recorded distributions used to validate parameters across trials.</summary>
        internal readonly Dictionary<string, BaseDistribution> ParamDistribution = new();
        /// <summary>Study directions in objective order.</summary>
        internal List<StudyDirection>? Directions;
        /// <summary>Registered study name.</summary>
        internal string? Name;
    }

    private readonly BaseStorage _backendStorage;
    private readonly ICachedStorageBackend _backend;
    private readonly Dictionary<int, StudyInfo> _studies = new();
    private readonly Dictionary<int, (int StudyId, int Number)> _trialIdToStudyIdAndNumber = new();
    private readonly Dictionary<(int StudyId, int Number), int> _studyIdAndNumberToTrialId = new();
    // Protects the index and published records only. Never wait for a study or its backend under this gate.
    // A per-study monitor serializes incremental reads and distribution checks that can wait for the server.
    private readonly object _lock = new();
    private long _deletions;
    private readonly IVersionedCacheBackend? _versioned;
    private long _cacheVersion;

    /// <summary>Discards indexes that may identify rows from a deleted study.</summary>
    private void CheckCacheVersion()
    {
        if (_versioned is null)
            return;
        // Read the backend outside the index lock. A delayed observation cannot roll
        // back an invalidation another reader has already published.
        long version = _versioned.CacheVersion;
        if (version <= Volatile.Read(ref _cacheVersion))
            return;
        using (MonitorGate.Scope(_lock))
        {
            if (version <= _cacheVersion)
                return;
            Interlocked.Increment(ref _deletions);
            _studies.Clear();
            _trialIdToStudyIdAndNumber.Clear();
            _studyIdAndNumberToTrialId.Clear();
            Volatile.Write(ref _cacheVersion, version);
        }
    }

    /// <summary>Returns the current cache entry with the index lock held.</summary>
    /// <param name="studyId">The backend's study id.</param>
    /// <returns>The existing entry or a new empty one.</returns>
    private StudyInfo StudyLocked(int studyId)
    {
        if (!_studies.TryGetValue(studyId, out var study))
            _studies.Add(studyId, study = new StudyInfo());
        return study;
    }

    /// <summary>Wraps an RDB-compatible backend with a synchronized cache.</summary>
    /// <param name="backend">Shared backend implementing ICachedStorageBackend; the wrapper does not own its lifetime.</param>
    /// <exception cref="System.ArgumentException">The backend does not implement ICachedStorageBackend.</exception>
    public CachedStorage(BaseStorage backend) : base(backend)
    {
        if (backend is not ICachedStorageBackend cachedBackend)
            throw new ArgumentException(
                "CachedStorage wraps RDB-style backends implementing ICachedStorageBackend.",
                nameof(backend));
        _backendStorage = backend;
        _backend = cachedBackend;
        _versioned = backend as IVersionedCacheBackend;
        _cacheVersion = _versioned?.CacheVersion ?? 0;
    }

    /// <summary>The wrapped backend.</summary>
    public BaseStorage Backend => _backendStorage;

    /// <inheritdoc />
    internal override string? CoordinationKey => _backendStorage.CoordinationKey;

    /// <inheritdoc />
    internal override IStorageOperation? AcquireOperation(string operation, int id, CancellationToken stop)
        => _backendStorage.AcquireOperation(operation, id, stop);

    /// <param name="directions">Objective directions in the same order as the objective values.</param>
    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
    {
        long version = Volatile.Read(ref _deletions);
        int studyId = _backendStorage.CreateNewStudy(directions, studyName);
        using (MonitorGate.Scope(_lock))
        {
            // The study may already have been loaded by name while the create reply was in flight.
            if (version == _deletions)
            {
                var study = StudyLocked(studyId);
                study.Name ??= studyName;
                study.Directions ??= directions.ToList();
            }
        }
        return studyId;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override void DeleteStudy(int studyId)
    {
        try
        {
            _backendStorage.DeleteStudy(studyId);
        }
        finally
        {
            // Evict after the call, including when its reply was lost. Replies already in flight
            // must not repopulate a deleted entry. Skipping an unrelated cache fill is harmless.
            using (MonitorGate.Scope(_lock))
            {
                Interlocked.Increment(ref _deletions);
                if (_studies.Remove(studyId, out var study))
                {
                    foreach (var trial in study.Trials.Values)
                    {
                        _trialIdToStudyIdAndNumber.Remove(trial.TrialId);
                        _studyIdAndNumberToTrialId.Remove((studyId, trial.Number));
                    }
                }
            }
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudyUserAttr(int studyId, string key, object? value)
        => _backendStorage.SetStudyUserAttr(studyId, key, value);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudySystemAttr(int studyId, string key, object? value)
        => _backendStorage.SetStudySystemAttr(studyId, key, value);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>Forwarded whole, so the backend writes the batch in one step (plan 13, item S8).</remarks>
    public override void SetStudyUserAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => _backendStorage.SetStudyUserAttrs(studyId, attrs);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>Forwarded whole, so the backend writes the batch in one step (plan 13, item S8).</remarks>
    public override void SetStudySystemAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
        => _backendStorage.SetStudySystemAttrs(studyId, attrs);

    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int GetStudyIdFromName(string studyName)
        => _backendStorage.GetStudyIdFromName(studyName);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override string GetStudyNameFromId(int studyId)
    {
        CheckCacheVersion();
        long version;
        using (MonitorGate.Scope(_lock))
        {
            if (_studies.TryGetValue(studyId, out var study) && study.Name is not null)
                return study.Name;
            version = _deletions;
        }

        string name = _backendStorage.GetStudyNameFromId(studyId);
        using (MonitorGate.Scope(_lock))
        {
            if (version == _deletions)
                StudyLocked(studyId).Name ??= name;
        }
        return name;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override List<StudyDirection> GetStudyDirections(int studyId)
    {
        CheckCacheVersion();
        long version;
        using (MonitorGate.Scope(_lock))
        {
            if (_studies.TryGetValue(studyId, out var study) && study.Directions is not null)
                return study.Directions;
            version = _deletions;
        }

        var directions = _backendStorage.GetStudyDirections(studyId);
        using (MonitorGate.Scope(_lock))
        {
            if (version == _deletions)
                StudyLocked(studyId).Directions ??= directions;
        }
        return directions;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId)
        => _backendStorage.GetStudyUserAttrs(studyId);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId)
        => _backendStorage.GetStudySystemAttrs(studyId);

    /// <inheritdoc />
    public override List<FrozenStudy> GetAllStudies() => _backendStorage.GetAllStudies();

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    /// <param name="templateTrial">Optional record to copy; null creates a new running trial with empty observations.</param>
    public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
    {
        long version = Volatile.Read(ref _deletions);
        var trial = _backend.CreateNewTrialFull(studyId, templateTrial);
        StudyInfo study;
        using (MonitorGate.Scope(_lock))
        {
            if (version != _deletions)
                return trial.TrialId;
            study = StudyLocked(studyId);
        }
        // The insert is committed. A refresh or distribution check may be waiting
        // for a remote reply. Let the next incremental refresh pick up this row in
        // that case, exactly as it would pick up a different worker's insert.
        if (!Monitor.TryEnter(study))
            return trial.TrialId;
        try
        {
            using (MonitorGate.Scope(_lock))
            {
                // A delayed create reply must never replace a fresher record.
                if (_studies.TryGetValue(studyId, out var current) && current == study && !study.Trials.ContainsKey(trial.Number))
                {
                    AddTrialToCache(studyId, study, trial);
                    if (!trial.State.IsFinished())
                        study.UnfinishedTrialIds.Add(trial.TrialId);
                }
            }
        }
        finally
        {
            Monitor.Exit(study);
        }
        return trial.TrialId;
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <inheritdoc />
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    /// <remarks>
    ///     [Misaligned] A trial this cache has never seen goes straight to the backend, which checks the distribution itself and
    ///     answers with <see cref="KeyError" /> when the trial does not exist. Python fails with <c>KeyError</c> on every such
    ///     trial. A gRPC storage server that hosts this cache knows only the trials it created itself since it started, so two
    ///     servers behind one address finished no trial at all, and replacing a server broke every trial that still had a
    ///     parameter to ask for.
    /// </remarks>
    public override void SetTrialParam(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution)
    {
        StudyInfo? study;
        long version;
        using (MonitorGate.Scope(_lock))
        {
            version = _cacheVersion;
            study = _trialIdToStudyIdAndNumber.TryGetValue(trialId, out var location) ? _studies[location.StudyId] : null;
        }

        // A busy cache is a miss. The backend performs the compatibility check
        // in its transaction and arbitrates simultaneous first writes.
        if (study is null || !Monitor.TryEnter(study))
        {
            _backend.SetTrialParamWithCachedDistribution(
                trialId, paramName, paramValueInternal, distribution, cachedDistribution: null);
            return;
        }

        try
        {
            var cachedDist = study.ParamDistribution.GetValueOrDefault(paramName);
            if (cachedDist is not null && _versioned is not null)
            {
                _versioned.SetTrialParamAtVersion(
                    trialId, paramName, paramValueInternal, distribution, cachedDist, version);
                return;
            }
            _backend.SetTrialParamWithCachedDistribution(
                trialId, paramName, paramValueInternal, distribution, cachedDist);
            if (cachedDist is null)
                study.ParamDistribution[paramName] = distribution;
        }
        finally
        {
            Monitor.Exit(study);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="trialNumber">Zero-based trial number within the study, not a storage identifier.</param>
    /// <inheritdoc />
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber)
    {
        CheckCacheVersion();
        var key = (studyId, trialNumber);
        using (MonitorGate.Scope(_lock))
        {
            if (_studyIdAndNumberToTrialId.TryGetValue(key, out int trialId))
                return trialId;
        }

        return _backendStorage.GetTrialIdFromStudyIdTrialNumber(studyId, trialNumber);
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override FrozenTrial GetBestTrial(int studyId)
    {
        // Direction, winning id and trial must all come from the same database snapshot.
        if (_versioned is not null)
            return _backendStorage.GetBestTrial(studyId);
        var directions = GetStudyDirections(studyId);
        if (directions.Count > 1)
            throw new RuntimeError("Best trial can be obtained only for single-objective optimization.");
        var direction = directions[0];
        int trialId = _backend.GetBestTrialId(studyId, direction);
        return GetTrial(trialId);
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="state">Trial state to record or inspect.</param>
    /// <param name="values">Objective values in study direction order, or null when no objective values are recorded.</param>
    /// <inheritdoc />
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
        => _backendStorage.SetTrialStateValues(trialId, state: state, values: values);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="step">Reporting step whose intermediate objective observation is stored.</param>
    /// <inheritdoc />
    /// <param name="intermediateValue">Intermediate objective observation to store at the reporting step.</param>
    public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue)
        => _backendStorage.SetTrialIntermediateValue(trialId, step, intermediateValue);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialUserAttr(int trialId, string key, object? value)
        => _backendStorage.SetTrialUserAttr(trialId, key: key, value: value);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialSystemAttr(int trialId, string key, object? value)
        => _backendStorage.SetTrialSystemAttr(trialId, key: key, value: value);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>
    ///     Forwarded whole, so the backend writes the batch in one step (plan 13, item S8); like the single-attribute
    ///     write, it leaves the cache alone (unfinished trials are re-read from the backend on the next sync).
    /// </remarks>
    public override void SetTrialUserAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => _backendStorage.SetTrialUserAttrs(trialId, attrs);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>Forwarded whole, as <see cref="SetTrialUserAttrs" />.</remarks>
    public override void SetTrialSystemAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
        => _backendStorage.SetTrialSystemAttrs(trialId, attrs);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Looks up a finished trial without consulting the backend.</summary>
    /// <returns>A cached finished trial, or null if the record is missing or unfinished.</returns>
    private FrozenTrial? GetCachedTrial(int trialId)
    {
        if (!_trialIdToStudyIdAndNumber.TryGetValue(trialId, out var location))
            return null;
        var (studyId, number) = location;
        var study = _studies[studyId];
        var trial = study.Trials[number];
        // Finished records are stable. Unfinished records must come from the backend because a
        // different worker can still report values, change attributes, or complete the trial.
        if (!trial.State.IsFinished())
            return null;
        return trial;
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <inheritdoc />
    public override FrozenTrial GetTrial(int trialId)
    {
        CheckCacheVersion();
        using (MonitorGate.Scope(_lock))
        {
            var trial = GetCachedTrial(trialId);
            if (trial is not null)
                return trial;
        }

        return _backendStorage.GetTrial(trialId);
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="deepcopy">Whether to copy trial records; treat records returned with false as read-only.</param>
    /// <param name="states">States to include; null includes every state.</param>
    /// <inheritdoc />
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
    {
        var study = ReadTrialsFromRemoteStorage(studyId);
        if (study is null)
            return _backendStorage.GetAllTrials(studyId, deepcopy, states);
        var trials = CopyInNumberOrder(study);
        // State filters can be supplied by the caller. Run them and deep copies outside
        // the index lock. The backend publishes new records instead of mutating these.
        if (states is not null)
            trials.RemoveAll(t => !states.Contains(t.State));
        if (deepcopy)
            for (int i = 0; i < trials.Count; i++)
                trials[i] = trials[i].DeepCopy();
        return trials;
    }

    /// <summary>Copies a consistent set of records, sorting only a cache that still has holes.</summary>
    /// <param name="study">The refreshed study.</param>
    /// <returns>A list owned by the caller in ascending trial number order.</returns>
    private List<FrozenTrial> CopyInNumberOrder(StudyInfo study)
    {
        List<FrozenTrial> trials;
        using (MonitorGate.Scope(_lock))
        {
            if (study.MissingNumbers == 0)
                return new List<FrozenTrial>(study.ByNumber);
            trials = new List<FrozenTrial>(study.Trials.Values);
        }
        trials.Sort(static (a, b) => a.Number.CompareTo(b.Number));
        return trials;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    /// <remarks>
    ///     <para>
    ///         Synchronizes with the backend exactly as <see cref="GetAllTrials" /> does, then wraps the number-ordered
    ///         cache in a <see cref="TrialsPrefixView" /> instead of sorting and copying it (Rustuna plan 13, item S10):
    ///         the genetic samplers take this view on every ask, which made each ask O(n log n) on a database storage.
    ///         The view holds the same records <c>GetAllTrials(deepcopy: false)</c> would return, in the same order;
    ///         a later synchronization can replace an unfinished trial's record with a fresher one, which a read of the
    ///         view then returns, as the view's contract says.
    ///     </para>
    ///     <para>
    ///         When a trial number is not cached yet (another worker's trial a sync has not brought in), the view could
    ///         not be indexed by number, so the copying read is used instead, as before.
    ///     </para>
    /// </remarks>
    public override IReadOnlyList<FrozenTrial> GetTrialsPrefixView(int studyId)
    {
        var study = ReadTrialsFromRemoteStorage(studyId);
        if (study is null)
            return _backendStorage.GetTrialsPrefixView(studyId);

        using (MonitorGate.Scope(_lock))
        {
            if (study.MissingNumbers == 0)
                return new TrialsPrefixView(study.ByNumber, study.ByNumber.Count);
        }
        return CopyInNumberOrder(study);
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Refreshes unfinished and newly created trials before advancing the completed-trial high-water mark.</summary>
    /// <returns>The refreshed entry, or null to read one uncached snapshot after a concurrent invalidation.</returns>
    private StudyInfo? ReadTrialsFromRemoteStorage(int studyId)
    {
        CheckCacheVersion();
        StudyInfo study;
        long version;
        using (MonitorGate.Scope(_lock))
        {
            study = StudyLocked(studyId);
            version = _cacheVersion;
        }

        using (MonitorGate.Scope(study))
        {
            var trials = _backend.GetTrialsPartial(
                studyId,
                states: null,
                includedTrialIds: study.UnfinishedTrialIds,
                trialIdGreaterThan: study.LastFinishedTrialId);
            // A worker can replace the study between the version check and the SELECT.
            // Never splice its new suffix onto the old prefix. Use a single full read
            // instead of retrying indefinitely while other processes keep writing.
            if (_versioned is not null && study.Trials.Count != 0 && version != _versioned.CacheVersion)
                return null;
            if (trials.Count == 0)
                return study;

            using (MonitorGate.Scope(_lock))
            {
                if (!_studies.TryGetValue(studyId, out var current) || current != study)
                {
                    if (_versioned is not null)
                        return null;
                    throw new KeyError("Record does not exist.");
                }
                int finished = study.LastFinishedTrialId;
                foreach (var trial in trials)
                {
                    AddTrialToCache(studyId, study, trial);
                    if (!trial.State.IsFinished())
                    {
                        study.UnfinishedTrialIds.Add(trial.TrialId);
                        continue;
                    }

                    finished = Math.Max(finished, trial.TrialId);
                    study.UnfinishedTrialIds.Remove(trial.TrialId);
                }
                // Do not move the incremental cursor past a trial still hidden from this read.
                if (study.MissingNumbers == 0)
                    study.LastFinishedTrialId = finished;
            }
            return study;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Updates the identifier indexes and the ordered cache while holding the index lock.</summary>
    /// <param name="study">The current entry of this study.</param>
    /// <param name="trial">A newly created or refreshed trial.</param>
    private void AddTrialToCache(int studyId, StudyInfo study, FrozenTrial trial)
    {
        _trialIdToStudyIdAndNumber[trial.TrialId] = (studyId, trial.Number);
        _studyIdAndNumberToTrialId[(studyId, trial.Number)] = trial.TrialId;
        study.Trials[trial.Number] = trial;

        // The number-ordered mirror (item S10): placeholders for numbers not cached yet, then this record.
        var byNumber = study.ByNumber;
        while (byNumber.Count < trial.Number)
        {
            byNumber.Add(null!);
            study.MissingNumbers++;
        }
        if (byNumber.Count == trial.Number)
        {
            byNumber.Add(trial);
        }
        else
        {
            if (byNumber[trial.Number] is null)
                study.MissingNumbers--;
            byNumber[trial.Number] = trial;
        }
    }

    // ------------------------------------------------------------------ heartbeat passthrough

    /// <summary>The wrapped storage's watch over its server, so that Core sees through this cache; null over a local file.</summary>
    OutageWatch? IOutageAware.Outages => (_backendStorage as IOutageAware)?.Outages;

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Persists the latest liveness timestamp for a running trial.</summary>
    /// <exception cref="System.Exception">The heartbeat storage provider fails.</exception>
    public void RecordHeartbeat(int trialId) => _backend.RecordHeartbeat(trialId);

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Finds running trials whose heartbeat exceeds the backend grace period.</summary>
    /// <returns>Identifiers of running trials considered stale by the backend.</returns>
    public List<int> GetStaleTrialIds(int studyId) => _backend.GetStaleTrialIds(studyId);

    /// <summary>Reads the configured heartbeat period.</summary>
    /// <returns>Heartbeat interval in seconds, or null when disabled.</returns>
    public int? GetHeartbeatInterval() => _backend.GetHeartbeatInterval();

    /// <summary>Reads the callback used after a stale trial is failed.</summary>
    /// <returns>Configured callback, or null if no stale-trial callback is registered.</returns>
    public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback()
        => _backend.GetHeartbeatStaleTrialCallback();
}
