using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Storages;

/// <summary>
///     Storage class that stores data in memory of the current process.
///     Port of <c>optuna/storages/_in_memory.py: InMemoryStorage</c>.
/// </summary>
/// <example>
///     <code>
///     var storage = new InMemoryStorage();
///     var study = Optuna.CreateStudy(storage: storage);
///     study.Optimize(trial => Math.Pow(trial.SuggestFloat("x", -100, 100), 2), nTrials: 10);
///     </code>
/// </example>
public class InMemoryStorage : BaseStorage
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.storages._in_memory");

    private readonly Dictionary<int, (int StudyId, int Number)> _trialIdToStudyIdAndNumber = new();

    // Sequential suggestions repeatedly address the newest trial. Cache its
    // location under the storage lock, never the replaceable trial record.
    private (int Id, StudyInfo? Study, int Number) _latestLocation;
    private readonly Dictionary<string, int> _studyNameToId = new();

    // Python's `self._studies: dict[int, _StudyInfo]` lists studies in creation order across deletions: a dict appends a
    // new key after the existing ones, while a Dictionary<int, ...> reuses a deleted study's freed slot and lists the next
    // study there, which reached get_all_studies and load_study's name list (QA-67). Every access holds _lock.
    private readonly OrderedDict<int, StudyInfo> _studies = new();

    private int _maxStudyId = -1;
    private int _maxTrialId = -1;

    private readonly object _lock = new();
    private readonly bool _compactFinishedTrials;

    /// <summary>Creates an empty storage that keeps every trial's dictionaries as Optuna's in-memory storage does.</summary>
    public InMemoryStorage()
        : this(compactFinishedTrials: false)
    {
    }

    /// <summary>
    ///     Creates an empty storage, optionally keeping finished trials in a compact form (Rustuna plan 13, item S12).
    /// </summary>
    /// <param name="compactFinishedTrials">
    ///     When true, each trial is compacted as it finishes: parameters become one internal value per name against a
    ///     parameter schema the study's trials share, distributions come from that schema, attributes become arrays
    ///     with long ASCII strings stored as bytes, and empty dictionaries take no memory. False (the default) keeps
    ///     Optuna's representation exactly.
    /// </param>
    /// <remarks>
    ///     <para>
    ///         What stays the same: every value any API returns, and so every sampler's results; a seeded study gives
    ///         the same trials either way. A finished 40-parameter random-search trial took 6.7 KB in memory and takes
    ///         0.7 KB compact; a CMA-ES trial 13.5 KB and 2.7 KB, its optimizer states stored as bytes (100,000 trials:
    ///         1,287 MB and 257 MB). Run times stay the same within noise.
    ///     </para>
    ///     <para>
    ///         What changes, which is why it is opt-in: a finished trial's <see cref="FrozenTrial.Params" />,
    ///         <see cref="FrozenTrial.Distributions" />, <see cref="FrozenTrial.UserAttrs" /> and
    ///         <see cref="FrozenTrial.SystemAttrs" /> become read-only views rather than <see cref="OrderedDict{TKey,TValue}" />
    ///         objects (a cast to <c>OrderedDict</c> fails, a write through <c>IDictionary</c> throws), and numeric values
    ///         and long strings are rebuilt on each read, so two reads are equal but not the same object. The mutable
    ///         accessors (<see cref="FrozenTrial.ParamsDict" /> and the other <c>…Dict</c> properties, and
    ///         <see cref="FrozenTrial.IntermediateValues" />) still return real dictionaries: the first such read gives
    ///         the trial back a dictionary of its own, which it keeps, so changes made through them stay, at the cost of
    ///         that trial's saving. A finished trial no longer shares its dictionaries with the running record it was
    ///         copied from. A read of a numeric parameter through the views allocates a box; TPE, which reads every
    ///         trial on every ask, copies the stored internal values instead.
    ///     </para>
    /// </remarks>
    public InMemoryStorage(bool compactFinishedTrials) => _compactFinishedTrials = compactFinishedTrials;

    /// <summary>Whether this storage keeps finished trials in the compact form (see the constructor).</summary>
    public bool CompactFinishedTrials => _compactFinishedTrials;

    /// <param name="directions">Objective directions in the same order as the objective values.</param>
    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
    {
        lock (_lock)
        {
            int studyId = _maxStudyId + 1;
            _maxStudyId += 1;

            if (studyName is not null)
            {
                // Python's bare `raise DuplicatedStudyError`: str(e) is empty, where .NET's parameterless constructor
                // supplies "Exception of type ... was thrown." (QA-66). create_study replaces it with its own message.
                if (_studyNameToId.ContainsKey(studyName))
                    throw new DuplicatedStudyError(string.Empty);
            }
            else
            {
                string studyUuid = Guid.NewGuid().ToString();
                studyName = DefaultStudyNamePrefix + studyUuid;
            }

            _studies[studyId] = new StudyInfo(studyName, directions.ToList());
            _studyNameToId[studyName] = studyId;

            _logger.Info($"A new study created in memory with name: {studyName}");

            return studyId;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override void DeleteStudy(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);

            if (ReferenceEquals(_latestLocation.Study, _studies[studyId]))
                _latestLocation = default;
            foreach (var trial in _studies[studyId].Trials)
                _trialIdToStudyIdAndNumber.Remove(trial.TrialId);
            string studyName = _studies[studyId].Name;
            _studyNameToId.Remove(studyName);
            _studies.Remove(studyId);
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudyUserAttr(int studyId, string key, object? value)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);

            // Replace the dictionary instead of mutating it so readers holding an older snapshot
            // do not observe a write performed after their read.
            var userAttrs = _studies[studyId].UserAttrs.ShallowClone();
            userAttrs[key] = value;
            _studies[studyId].UserAttrs = userAttrs;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetStudySystemAttr(int studyId, string key, object? value)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);

            var study = _studies[studyId];
            var systemAttrs = study.SystemAttrsShared ? study.SystemAttrs.ShallowClone() : study.SystemAttrs;
            systemAttrs[key] = value;
            study.SystemAttrs = systemAttrs;
            study.SystemAttrsShared = false;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>
    ///     One lock and one new dictionary for the whole batch (plan 13, item S8), published only after every entry is
    ///     in it, so a reader sees all of them or none, and a reader holding the previous dictionary sees no change.
    /// </remarks>
    public override void SetStudyUserAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        lock (_lock)
        {
            CheckStudyId(studyId);
            var userAttrs = _studies[studyId].UserAttrs.ShallowClone();
            foreach (var (key, value) in attrs)
                userAttrs[key] = value;
            _studies[studyId].UserAttrs = userAttrs;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>One lock and one new dictionary for the whole batch, as <see cref="SetStudyUserAttrs" />.</remarks>
    public override void SetStudySystemAttrs(int studyId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        lock (_lock)
        {
            CheckStudyId(studyId);
            var systemAttrs = _studies[studyId].SystemAttrs.ShallowClone();
            foreach (var (key, value) in attrs)
                systemAttrs[key] = value;
            _studies[studyId].SystemAttrs = systemAttrs;
        }
    }

    /// <param name="studyName">Name identifying the study in the selected storage.</param>
    /// <inheritdoc />
    public override int GetStudyIdFromName(string studyName)
    {
        lock (_lock)
        {
            if (!_studyNameToId.TryGetValue(studyName, out int studyId))
                throw new KeyError($"No such study {studyName}.");

            return studyId;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override string GetStudyNameFromId(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            return _studies[studyId].Name;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override List<StudyDirection> GetStudyDirections(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            return _studies[studyId].Directions;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudyUserAttrs(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            return _studies[studyId].UserAttrs;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override OrderedDict<string, object?> GetStudySystemAttrs(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            var study = _studies[studyId];
            study.SystemAttrsShared = true;
            return study.SystemAttrs;
        }
    }

    /// <summary>Read one attribute without handing out the dictionary that owns it.</summary>
    /// <param name="studyId">Identifier of the study that owns the attribute.</param>
    /// <param name="key">System attribute name to look up.</param>
    /// <returns>The stored value, or null when the key is absent.</returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal object? ReadStudySystemAttr(int studyId, string key)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            return _studies[studyId].SystemAttrs.GetValueOrDefault(key);
        }
    }

    /// <inheritdoc />
    public override List<FrozenStudy> GetAllStudies()
    {
        lock (_lock)
        {
            return _studies.Keys.Select(BuildFrozenStudy).ToList();
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Copies study metadata while the storage lock is held.</summary>
    /// <returns>A study record with copied attribute containers.</returns>
    private FrozenStudy BuildFrozenStudy(int studyId)
    {
        var study = _studies[studyId];
        // A nested value's deep copy can re-enter the storage while enumerating.
        study.SystemAttrsShared = true;
        return new FrozenStudy(
            studyName: study.Name,
            direction: null,
            directions: study.Directions,
            userAttrs: new OrderedDict<string, object?>(
                study.UserAttrs.Select(kv => new KeyValuePair<string, object?>(kv.Key, PyJson.DeepCopy(kv.Value)))),
            systemAttrs: new OrderedDict<string, object?>(
                study.SystemAttrs.Select(kv => new KeyValuePair<string, object?>(kv.Key, PyJson.DeepCopy(kv.Value)))),
            studyId: studyId);
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    /// <param name="templateTrial">Optional record to copy; null creates a new running trial with empty observations.</param>
    public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
    {
        lock (_lock)
        {
            var study = CheckStudyId(studyId);
            // A template's deep copy can run user code and re-enter storage.
            var trial = templateTrial?.DeepCopy();
            if (trial is not null)
                study = _studies[studyId];
            return AddTrialUnlocked(studyId, study, trial ?? NewRunningTrial(study, false)).TrialId;
        }
    }

    // In the usual empty-queue case Ask can create and detach the record in
    // one critical section. The caller starts sampler hooks after the lock
    // has been released. Queued records still follow the normal claim path.
    /// <summary>Creates a running trial and its private working copy under one lock when the queue is empty.</summary>
    /// <param name="studyId">Study receiving the trial.</param>
    /// <param name="random">Whether random sampling permits deferred dictionaries when compaction is disabled.</param>
    /// <returns>The stored record and working copy, or null if a queued trial must be claimed first.</returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal (FrozenTrial Stored, FrozenTrial Copy)? TryCreateForAsk(int studyId, bool random)
    {
        lock (_lock)
        {
            var study = CheckStudyId(studyId);
            if (FindWaitingTrial(study) < study.Trials.Count)
                return null;
            var trial = AddTrialUnlocked(studyId, study, NewRunningTrial(study, random && !_compactFinishedTrials));
            return (trial, trial.CopyEmptyForTrial() ?? Trial.DetachedCopy(trial));
        }
    }

    /// <summary>
    ///     Creates an unnumbered running trial using the latest record to estimate dictionary capacities.
    /// </summary>
    /// <param name="study">Study whose latest trial and parameter registry supply the layout.</param>
    /// <param name="deferFields">
    ///     Whether eligible small or predictable wide layouts may defer dictionary allocation.
    /// </param>
    /// <returns>A new running record with no stored parameters.</returns>
    private static FrozenTrial NewRunningTrial(StudyInfo study, bool deferFields)
    {
        var latest = study.Trials.Count > 0 ? study.Trials[^1] : null;
        // Small records allow bounded linear lookups. Large records can
        // predict a full layout, falling back to maps at the first mismatch.
        if (deferFields && latest is not null)
        {
            int count = latest.StoredParameterCount;
            if (count is > 0 and <= 12)
                return latest.CreateDeferredSuccessor(count);
            if (count >= FrozenTrial.WideLayoutThreshold && count == study.Parameters.Count
                && latest.CanDeferWideSuccessor(count))
                return latest.CreateDeferredSuccessor(count, study.Parameters);
        }
        return CreateRunningTrial(latest);
    }

    /// <summary>
    ///     Assigns both trial identifiers, appends the record and updates storage caches while the caller holds
    ///     the lock.
    /// </summary>
    /// <param name="studyId">Storage identifier of the owning study.</param>
    /// <param name="study">Study record associated with that identifier.</param>
    /// <param name="trial">Private trial record to number and store.</param>
    /// <returns>The inserted record with its storage identifier and study-local number assigned.</returns>
    private FrozenTrial AddTrialUnlocked(int studyId, StudyInfo study, FrozenTrial trial)
    {
        int trialId = ++_maxTrialId;
        trial.SetNumber(study.Trials.Count);
        trial.TrialId = trialId;
        // Nobody holds its dictionaries yet, so writes may go in place until a reader receives it.
        trial.StorageExclusive = true;
        if (_compactFinishedTrials && trial.State.IsFinished())
            trial.CompactFinished(SchemasOf(studyId));
        _trialIdToStudyIdAndNumber[trialId] = (studyId, trial.Number);
        study.Trials.Add(trial);
        _latestLocation = (trialId, study, trial.Number);
        UpdateCache(trial.Number, study, trial);
        return trial;
    }

    /// <summary>Creates an empty running record before storage assigns its identifiers.</summary>
    /// <param name="sizeLike">
    ///     The study's latest record, whose dictionary sizes the new record's are reserved for, or <see langword="null" />
    ///     for the study's first trial (empty dictionaries, as before).
    /// </param>
    /// <returns>A running trial with current start time and placeholder identifiers.</returns>
    /// <remarks>
    ///     Only capacity is reserved (2026-12-07 perf pass): the dictionaries start empty either way, so nothing a reader
    ///     can observe changes, but a 40-parameter trial no longer reallocates its parameter and distribution dictionaries
    ///     five times each while it is suggested (with <see cref="Trial" />'s private copy, which reserves the same room).
    ///     The sizes are read through the read-only accessors, so a compact finished record stays compact. The caller holds
    ///     the lock, so a running latest record is not being written while its counts are read.
    /// </remarks>
    private static FrozenTrial CreateRunningTrial(FrozenTrial? sizeLike) => new(
        trialId: -1,  // dummy value.
        number: -1,  // dummy value.
        state: TrialState.Running,
        @params: new OrderedDict<string, object?>(sizeLike?.Params.Count ?? 0),
        distributions: new OrderedDict<string, BaseDistribution>(sizeLike?.Distributions.Count ?? 0),
        userAttrs: new OrderedDict<string, object?>(sizeLike?.UserAttrs.Count ?? 0),
        systemAttrs: new OrderedDict<string, object?>(sizeLike?.SystemAttrs.Count ?? 0),
        value: null,
        intermediateValues: new OrderedDict<long, double>(sizeLike?.IntermediateValuesForRead.Count ?? 0),
        datetimeStart: DateTime.Now,
        datetimeComplete: null);

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <inheritdoc />
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    public override void SetTrialParam(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution)
        => SetTrialParamCore(trialId, paramName, paramValueInternal, distribution, boxedExternal: null);

    /// <summary>
    ///     <see cref="SetTrialParam(int, string, double, BaseDistribution)" /> for a float or integer parameter whose external
    ///     value the caller already holds boxed: <see cref="Trial" />'s suggestion path, which keeps that very box as the
    ///     trial's own value (2026-12-07 perf pass: the record stored a second box of the same number, one per suggestion).
    /// </summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    /// <param name="distribution">
    ///     A distribution of exactly the <see cref="FloatDistribution" /> or <see cref="IntDistribution" /> type, whose
    ///     <c>ToExternalRepr</c> boxes a double or a long.
    /// </param>
    /// <param name="boxedExternal">
    ///     A box holding exactly what <c>distribution.ToExternalRepr(paramValueInternal)</c> would box (the same type and
    ///     value), so the record holds an identical value; the caller checks this.
    /// </param>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The trial is already finished; nothing is written.</exception>
    /// <exception cref="NumSharp.KeyError">No trial with this identifier exists; nothing is written.</exception>
    /// <exception cref="NumSharp.ValueError">The distribution is incompatible with the study's earlier one for the name; nothing is written.</exception>
    internal void SetTrialParam(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution, object boxedExternal)
        => SetTrialParamCore(trialId, paramName, paramValueInternal, distribution, boxedExternal);

    /// <summary>The body of both <c>SetTrialParam</c> forms: the same checks, sharing and copy-on-write for each.</summary>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <param name="paramValueInternal">Parameter value in the distribution's internal numeric representation.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="boxedExternal">The caller's box of the external value, or null to box it here through the distribution.</param>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The trial is already finished; nothing is written.</exception>
    /// <exception cref="NumSharp.KeyError">No trial with this identifier exists; nothing is written.</exception>
    /// <exception cref="NumSharp.ValueError">The distribution is incompatible with the study's earlier one for the name; nothing is written.</exception>
    private void SetTrialParamCore(
        int trialId, string paramName, double paramValueInternal, BaseDistribution distribution, object? boxedExternal)
    {
        lock (_lock)
        {
            var (study, number) = GetTrialLocation(trialId);
            CheckTrialIsUpdatable(trialId, study.Trials[number].State);

            // One lookup for both the canonical name string and the latest distribution. Most
            // suggestions can reuse both without writing to the registry (plan 13, S7).
            string name = paramName;
            if (study.Parameters.TryGetValue(paramName, out var existing))
            {
                name = existing.Name;
                if (!ReferenceEquals(existing.Distribution, distribution) || distribution is CategoricalDistribution)
                {
                    Distribution.CheckDistributionCompatibility(existing.Distribution, distribution);
                    // Equal bounds can differ in the sign of zero, and Python-equal categorical
                    // choices can have different types. Only reuse an exact match.
                    if (Distribution.IsBitwiseIdentical(existing.Distribution, distribution))
                        distribution = existing.Distribution;
                    else
                        study.Parameters[name] = (name, distribution);
                }
            }
            else
            {
                study.Parameters.Add(name, (name, distribution));
            }

            // Re-read the slot after the virtual checks in case a hook replaced the record.
            var trial = WritableTrialUnlocked(trialId, TrialRecordGroups.Params, study.Trials[number]);
            // The caller's box when it has one: the same double ToExternalRepr would box (see the internal overload).
            if (trial.HasDeferredFields && boxedExternal is not null && trial.TryBufferParameter(name, boxedExternal, distribution))
                return;
            trial.ParamsDict[name] = boxedExternal ?? distribution.ToExternalRepr(paramValueInternal);
            trial.DistributionsDict[name] = distribution;
        }
    }

    /// <summary>
    ///     The record of <paramref name="trialId" /> in a form this write may change: the stored object itself while the
    ///     storage alone holds it, otherwise a copy that owns all of its dictionaries, stored in its place (Rustuna plan
    ///     13, item S4).
    /// </summary>
    /// <param name="trialId">The trial being written; the caller holds the lock and has checked it is updatable.</param>
    /// <param name="group">
    ///     The dictionary group the write changes, counted on the returned record (<see cref="FrozenTrial.WriteCounts" />)
    ///     so a <see cref="Trial" /> can tell which groups a version it finds in its cache still shares with it (QA-105).
    /// </param>
    /// <returns>A record the caller may change in place; it stays the stored record.</returns>
    /// <remarks>
    ///     <para>
    ///         Optuna copies the record and the dictionary it writes on every write, so a reader holding the old record
    ///         never sees a change. The copy here happens only when a reader may hold the record (any read clears
    ///         <see cref="FrozenTrial.StorageExclusive" />), and it clones all five dictionaries, because a later write
    ///         may touch any of them in place. A trial's suggestions, which nobody reads between, then cost one copy
    ///         instead of one per suggestion.
    ///     </para>
    ///     <para>
    ///         State changes (<see cref="SetTrialStateValues" />) keep copying: a finished record is read without the
    ///         lock through <see cref="GetTrialsPrefixView" />, so it must be published whole, never changed in place.
    ///     </para>
    /// </remarks>
    private FrozenTrial WritableTrialUnlocked(int trialId, TrialRecordGroups group)
    {
        var trial = GetTrialUnlocked(trialId);
        CheckTrialIsUpdatable(trialId, trial.State);
        // An override of the check can re-enter the storage and replace the trial.
        if (GetType() != typeof(InMemoryStorage))
            trial = GetTrialUnlocked(trialId);
        return WritableTrialUnlocked(trialId, group, trial);
    }

    /// <summary>Prepares a trial for a dictionary write while preserving versions already handed to readers.</summary>
    /// <param name="trialId">Storage identifier of the record being updated.</param>
    /// <param name="group">Field group whose write count must advance.</param>
    /// <param name="trial">Current record read under the storage lock.</param>
    /// <returns>
    ///     The exclusive record to mutate, either the original or a new version with detached dictionaries.
    /// </returns>
    private FrozenTrial WritableTrialUnlocked(int trialId, TrialRecordGroups group, FrozenTrial trial)
    {
        if (trial.StorageExclusive)
        {
            // Written in place: counted, so a trial that read this object before can tell it changed (StorageWriteVersion).
            trial.StorageWriteVersion++;
            // In Python's terms this write replaced the group's dictionary in a new record version, whether or not this
            // object is copied: a version read after it no longer shares the group with the trial (QA-105).
            trial.WriteCounts.Count(group);
            return trial;
        }

        var own = trial.ShallowCopy();
        // Each copy keeps the record's reserved room (CreateRunningTrial), so a trial copied after its first suggestion
        // still grows without reallocating.
        own.ParamsDict = trial.ParamsDict.ShallowClone(trial.ParamsDict.Capacity);
        own.DistributionsDict = trial.DistributionsDict.ShallowClone(trial.DistributionsDict.Capacity);
        own.UserAttrsDict = trial.UserAttrsDict.ShallowClone(trial.UserAttrsDict.Capacity);
        own.SystemAttrsDict = trial.SystemAttrsDict.ShallowClone(trial.SystemAttrsDict.Capacity);
        own.IntermediateValues = trial.IntermediateValues.ShallowClone(trial.IntermediateValues.Capacity);
        own.StorageExclusive = true;
        // The copy carries the lineage's counts (ShallowCopy); this write is the copy's own, the old version keeps its.
        own.WriteCounts.Count(group);
        SetTrial(trialId, own);
        WriteCopyCount++;
        return own;
    }

    /// <summary>The study's schema cache for compact finished trials, created on first use (plan 13, item S12).</summary>
    /// <param name="studyId">A study of this storage; the caller holds the lock.</param>
    /// <returns>The cache the study's compact trials share schemas through.</returns>
    private ParamSchemaCache SchemasOf(int studyId)
    {
        StudyInfo study = _studies[studyId];
        return study.Schemas ??= new ParamSchemaCache();
    }

    /// <summary>
    ///     The record of a trial whose <see cref="Trial" /> object is being created, with a private copy of it made by
    ///     <paramref name="copy" />, both under the lock and without handing the record out (2026-12-07 perf pass).
    /// </summary>
    /// <param name="trialId">The trial's storage identifier.</param>
    /// <param name="copy">Makes the trial's private copy; runs under the lock, so no write can change the record meanwhile.</param>
    /// <returns>The stored record itself, the private copy, and the record's <see cref="FrozenTrial.StorageWriteVersion" /> as read.</returns>
    /// <exception cref="NumSharp.KeyError">The identifier does not exist.</exception>
    /// <remarks>
    ///     <see cref="GetTrial" /> hands the record out, so the trial's first suggestion copied the whole record (the "one
    ///     copy per trial" of the S4 tests): a quarter of a random-sampled trial's allocation. The trial needs the record
    ///     only to copy it (done here, under the lock) and as an identity for its thread-cache mirror, which reads
    ///     <see cref="FrozenTrial.StorageWriteVersion" /> to see whether the object has been written in place since. So the
    ///     record stays exclusive, and writes nobody reads between keep going in place.
    /// </remarks>
    internal (FrozenTrial Stored, FrozenTrial Copy, int WriteVersion) ReadForNewTrialObject(
        int trialId, Func<FrozenTrial, FrozenTrial> copy)
    {
        lock (_lock)
        {
            FrozenTrial stored = GetTrialUnlocked(trialId);
            return (stored, stored.CopyEmptyForTrial() ?? copy(stored), stored.StorageWriteVersion);
        }
    }

    /// <summary>
    ///     How many writes had to copy a trial's record first because a reader may hold it (Rustuna plan 13, item S4):
    ///     a diagnostic the tests read to prove that suggestions nobody reads between are written in place.
    /// </summary>
    /// <remarks>Counted under the storage's lock; read it while no write is running, or the value is approximate.</remarks>
    internal int WriteCopyCount { get; private set; }

    /// <summary>
    ///     Marks a stored record as held by a reader, so the next write copies it first: every path that returns a
    ///     stored record (rather than a copy) goes through here.
    /// </summary>
    /// <param name="trial">A record of this storage, read under the lock.</param>
    /// <returns><paramref name="trial" />, for chaining at the return statement.</returns>
    private static FrozenTrial HandOut(FrozenTrial trial)
    {
        trial.StorageExclusive = false;
        return trial;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="trialNumber">Zero-based trial number within the study, not a storage identifier.</param>
    /// <inheritdoc />
    public override int GetTrialIdFromStudyIdTrialNumber(int studyId, int trialNumber)
    {
        lock (_lock)
        {
            if (!_studies.TryGetValue(studyId, out var study))
                throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                    $"No study with study_id {studyId} exists."));

            var trials = study.Trials;
            if (trials.Count <= trialNumber)
                throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                    $"No trial with trial number {trialNumber} exists " +
                    $"in study with study_id {studyId}."));

            var trial = trials[trialNumber];
            System.Diagnostics.Debug.Assert(trial.Number == trialNumber);

            return trial.TrialId;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <inheritdoc />
    public override int GetTrialNumberFromId(int trialId)
    {
        lock (_lock)
        {
            return GetTrialLocation(trialId).Number;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    public override FrozenTrial GetBestTrial(int studyId)
    {
        lock (_lock)
        {
            var study = CheckStudyId(studyId);
            if (study.BestTrialNumber is not int best)
                throw new ValueError("No trials are completed yet.");
            if (study.Directions.Count > 1)
                throw new RuntimeError("Best trial can be obtained only for single-objective optimization.");
            // A completed record is never written again, but handing it out keeps the rule uniform.
            return HandOut(study.Trials[best]);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="paramName">Parameter name used as the storage and distribution lookup key.</param>
    /// <inheritdoc />
    public override double GetTrialParam(int trialId, string paramName)
    {
        lock (_lock)
        {
            var trial = GetTrialUnlocked(trialId);

            // A compact finished trial (plan 13, item S12) stores exactly the internal value the conversion below would
            // rebuild through its own distribution, so it is returned as stored. A missing name falls through to the
            // dictionary path's KeyError.
            if (trial.Params is CompactParams compact && compact.TryGetInternal(paramName, out double stored))
                return stored;

            // Python's `trial.distributions[param_name]`: KeyError(param_name), not KeyNotFoundException (QA-66).
            if (!trial.Distributions.TryGetValue(paramName, out var distribution))
                throw new KeyError(paramName);
            return distribution.ToInternalRepr(trial.Params[paramName]);
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="state">Trial state to record or inspect.</param>
    /// <param name="values">Objective values in study direction order, or null when no objective values are recorded.</param>
    /// <inheritdoc />
    public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
    {
        lock (_lock)
        {
            var trial = GetTrialUnlocked(trialId).CopyForStateChange();
            CheckTrialIsUpdatable(trialId, trial.State);

            // The lock makes claiming WAITING work atomic: only one worker can transition a queued
            // trial to RUNNING, and losers can continue searching without evaluating it twice.
            if (state == TrialState.Running && trial.State != TrialState.Waiting)
                return false;

            trial.State = state;
            if (values is not null)
                trial.SetValues(values);

            if (state == TrialState.Running)
                trial.SetDatetimeStart(DateTime.Now);

            if (state.IsFinished())
            {
                trial.DatetimeComplete = DateTime.Now;
                // Compact the new record before it is published: no reader can see this object yet, and the
                // dictionaries it shares with the record it replaces are only read (FrozenTrial.CompactFinished).
                if (_compactFinishedTrials)
                    trial.CompactFinished(SchemasOf(_trialIdToStudyIdAndNumber[trialId].StudyId));
                var (study, number) = SetTrial(trialId, trial);
                UpdateCache(number, study, trial);
            }
            else
            {
                SetTrial(trialId, trial);
            }

            return true;
        }
    }

    /// <param name="number">Index of the trial in this study's append-only trial list.</param>
    /// <param name="study">Study owning the trial.</param>
    /// <param name="trial">The just-published record.</param>
    /// <summary>Updates the best-trial index after inserting or completing a trial; requires the storage lock.</summary>
    private static void UpdateCache(int number, StudyInfo study, FrozenTrial trial)
    {
        if (trial.State != TrialState.Complete)
            return;

        if (study.BestTrialNumber is not int best)
        {
            study.BestTrialNumber = number;
            return;
        }

        var directions = study.Directions;
        if (directions.Count > 1)
            return;
        var direction = directions[0];

        if (study.Trials[best].Value is not double bestValue)
        {
            study.BestTrialNumber = number;
            return;
        }
        // Complete trials do not have `null` values.
        System.Diagnostics.Debug.Assert(trial.Value is not null);
        double newValue = trial.Value!.Value;

        if (direction == StudyDirection.Maximize)
        {
            if (bestValue < newValue)
                study.BestTrialNumber = number;
        }
        else
        {
            if (bestValue > newValue)
                study.BestTrialNumber = number;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="step">Reporting step whose intermediate objective observation is stored.</param>
    /// <inheritdoc />
    /// <param name="intermediateValue">Intermediate objective observation to store at the reporting step.</param>
    public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue)
    {
        lock (_lock)
        {
            WritableTrialUnlocked(trialId, TrialRecordGroups.IntermediateValues).IntermediateValues[step] = intermediateValue;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialUserAttr(int trialId, string key, object? value)
    {
        lock (_lock)
        {
            WritableTrialUnlocked(trialId, TrialRecordGroups.UserAttrs).UserAttrsDict[key] = value;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="key">Attribute name; a later write replaces its stored value.</param>
    /// <param name="value">Attribute value; persistent backends require JSON-serializable data.</param>
    /// <inheritdoc />
    public override void SetTrialSystemAttr(int trialId, string key, object? value)
    {
        lock (_lock)
        {
            WritableTrialUnlocked(trialId, TrialRecordGroups.SystemAttrs).SystemAttrsDict[key] = value;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>
    ///     One lock, one updatable check and at most one copy of the record for the whole batch (plan 13, item S8): an
    ///     unknown or finished trial gets nothing written.
    /// </remarks>
    public override void SetTrialUserAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        lock (_lock)
        {
            // One writable record for every entry: in place unless a reader may hold it (WritableTrialUnlocked).
            var userAttrs = WritableTrialUnlocked(trialId, TrialRecordGroups.UserAttrs).UserAttrsDict;
            foreach (var (key, value) in attrs)
                userAttrs[key] = value;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="attrs">The attributes, written in enumeration order.</param>
    /// <inheritdoc />
    /// <remarks>One lock, one check and at most one copy, as <see cref="SetTrialUserAttrs" />.</remarks>
    public override void SetTrialSystemAttrs(int trialId, IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        lock (_lock)
        {
            var systemAttrs = WritableTrialUnlocked(trialId, TrialRecordGroups.SystemAttrs).SystemAttrsDict;
            foreach (var (key, value) in attrs)
                systemAttrs[key] = value;
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <inheritdoc />
    public override FrozenTrial GetTrial(int trialId)
    {
        lock (_lock)
        {
            // The caller receives the stored record itself, so later writes must copy it first.
            return HandOut(GetTrialUnlocked(trialId));
        }
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Loads the shared trial record while the caller holds the storage lock.</summary>
    /// <returns>The stored trial instance.</returns>
    /// <exception cref="NumSharp.KeyError">The identifier does not exist.</exception>
    private FrozenTrial GetTrialUnlocked(int trialId)
    {
        var (study, trialNumber) = GetTrialLocation(trialId);
        return study.Trials[trialNumber];
    }

    /// <summary>Read a single stamp without exposing the running record or its dictionary.</summary>
    /// <param name="trialId">Storage identifier of the trial.</param>
    /// <param name="key">System attribute name to find.</param>
    /// <param name="value">The stored value when present, otherwise null.</param>
    /// <returns>True when the key exists, including when its stored value is null.</returns>
    /// <exception cref="NumSharp.KeyError">The trial identifier is unknown.</exception>
    internal bool TryReadTrialSystemAttr(int trialId, string key, out object? value)
    {
        lock (_lock)
            return GetTrialUnlocked(trialId).SystemAttrs.TryGetValue(key, out value);
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <param name="trial">Trial record or active trial on which the operation acts.</param>
    /// <summary>Replaces a stored trial snapshot while the caller holds the storage lock.</summary>
    /// <returns>The owning study and the study-local position where the new version was installed.</returns>
    private (StudyInfo Study, int Number) SetTrial(int trialId, FrozenTrial trial)
    {
        if (trialId == _latestLocation.Id && _latestLocation.Study is { } latest)
        {
            latest.Trials[_latestLocation.Number] = trial;
            return (latest, _latestLocation.Number);
        }
        // Re-read after virtual checks and user-supplied values, which can
        // re-enter the storage and even delete the owning study.
        var (studyId, number) = _trialIdToStudyIdAndNumber[trialId];
        var study = _studies[studyId];
        study.Trials[number] = trial;
        return (study, number);
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <inheritdoc />
    /// <remarks>
    ///     O(1): wraps the live per-study list in a <see cref="TrialsPrefixView" /> (membership frozen at the
    ///     current count, reads see current copy-on-write instances) instead of copying it — the difference
    ///     between a linear and a quadratic optimization loop for GA samplers that read history every ask.
    /// </remarks>
    public override IReadOnlyList<FrozenTrial> GetTrialsPrefixView(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            StudyInfo study = _studies[studyId];
            List<FrozenTrial> trials = study.Trials;
            // One view per study and trial count, reused until a trial is added (2026-12-07 perf pass): samplers ask for
            // the view several times per trial, and each call built a view, a closure and a delegate. A view is immutable
            // and reads its list live, so a reused one reads exactly what a new one with the same count would.
            TrialsPrefixView? view = study.PrefixView;
            if (view is null || view.Count != trials.Count)
            {
                // An unfinished record may be written in place while the storage alone holds it (WritableTrialUnlocked),
                // so the view reads one under the lock and hands it out; finished records stay lock-free. The reader is
                // made once per study: the list it reads is the study's own, for the study's whole life.
                study.UnfinishedReader ??= UnfinishedReader(trials);
                view = new TrialsPrefixView(trials, trials.Count, study.UnfinishedReader);
                study.PrefixView = view;
            }
            return view;
        }
    }

    /// <summary>
    ///     The reader <see cref="GetTrialsPrefixView" />'s views use for unfinished trials: the record at a position, read
    ///     under the storage's lock and handed out (marked as held, so the next write copies it first).
    /// </summary>
    /// <param name="trials">The study's own trial list.</param>
    /// <returns>A delegate over that list; built in its own method, so the caller's scope captures nothing per call.</returns>
    private Func<int, FrozenTrial> UnfinishedReader(List<FrozenTrial> trials) => index =>
    {
        lock (_lock)
            return HandOut(trials[index]);
    };

    /// <inheritdoc />
    /// <remarks>
    ///     <see langword="true" />: <see cref="GetTrialsPrefixView" /> above wraps the live list without copying it, so
    ///     samplers that read the history on every ask can afford to read it through the view.
    /// </remarks>
    internal override bool HasZeroCopyTrialsView => true;

    /// <summary>
    ///     Fresh snapshot for population slot checks. The caller has already indexed
    ///     the finished prefix. Read the remaining complete and running records under
    ///     one lock so a concurrent tell cannot fall between two separate reads.
    /// </summary>
    /// <param name="studyId">Study whose trials are inspected.</param>
    /// <param name="start">First trial number after the already indexed prefix.</param>
    /// <param name="currentId">Storage identifier of the requesting trial to exclude.</param>
    /// <returns>Other complete and running trials at or after the offset, in trial-number order.</returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal IReadOnlyList<FrozenTrial> OtherCompleteOrRunningSince(int studyId, int start, int currentId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            var trials = _studies[studyId].Trials;
            List<FrozenTrial>? others = null;
            for (int i = start; i < trials.Count; i++)
            {
                var trial = trials[i];
                if (trial.State is not (TrialState.Running or TrialState.Complete))
                    continue;
                if (trial.State == TrialState.Running)
                    HandOut(trial);
                if (trial.TrialId != currentId)
                    (others ??= new List<FrozenTrial>()).Add(trial);
            }
            return others is null ? Array.Empty<FrozenTrial>() : others;
        }
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>
    ///     Captures a sampler view with a stable finished prefix and one trailing running trial when possible.
    /// </summary>
    /// <returns>
    ///     A fixed-length view for a single trailing runner, or a snapshot of the full history for any other
    ///     layout.
    /// </returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal IReadOnlyList<FrozenTrial> ReadSamplerHistory(int studyId)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            var study = _studies[studyId];
            var trials = study.Trials;
            int finished = AdvanceFinishedPrefix(study);
            // Only the last record can still change. Pin its identity under the
            // same lock that hands it out, so subsequent writes copy first.
            if (finished == trials.Count - 1 && trials[finished].State == TrialState.Running)
                return new SamplerHistory(trials, finished, study.FinishedStates, HandOut(trials[finished]));

            // Gaps, queued trials and overlapping asks need a complete snapshot.
            return GetAllTrials(studyId, deepcopy: false);
        }
    }

    // Constant-liar TPE takes a fresh snapshot on every suggestion. If the
    // current trial is the only unfinished one, the entire preceding prefix
    // is immutable and needs neither a scan nor a handout of the running trial.
    /// <summary>Attempts to expose the complete and pruned trials preceding a constant-liar TPE request.</summary>
    /// <param name="studyId">Study whose history is being sampled.</param>
    /// <param name="currentNumber">Study-local number of the trial excluded from the view.</param>
    /// <returns>
    ///     The finished prefix if the current trial is last and all earlier trials qualify, otherwise null.
    /// </returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal SamplerHistory? TryReadTpePrefix(int studyId, int currentNumber)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);
            var study = _studies[studyId];
            const int included = (1 << (int)TrialState.Complete) | (1 << (int)TrialState.Pruned);
            if (currentNumber != study.Trials.Count - 1 || currentNumber < 0
                || AdvanceFinishedPrefix(study) != currentNumber || (study.FinishedStates & ~included) != 0)
                return null;
            return new SamplerHistory(study.Trials, currentNumber, study.FinishedStates, null);
        }
    }

    /// <summary>
    ///     Extends the contiguous finished prefix and records the states encountered in the new portion.
    /// </summary>
    /// <param name="study">Study whose trial list and prefix metadata are protected by the storage lock.</param>
    /// <returns>The first unfinished position, or the trial count when the entire list is finished.</returns>
    private static int AdvanceFinishedPrefix(StudyInfo study)
    {
        int start = study.FinishedPrefixLength;
        while (start < study.Trials.Count && study.Trials[start].State.IsFinished())
        {
            study.FinishedStates |= 1 << (int)study.Trials[start].State;
            start++;
        }
        return study.FinishedPrefixLength = start;
    }

    // The study list only grows. Finished positions are never replaced.
    // Both views are contiguous, so a trial number is also its index.
    /// <summary>
    ///     Presents an immutable prefix of the growing trial list with an optional running record captured
    ///     separately.
    /// </summary>
    /// <param name="trials">Study trials in number order. Finished slots retain their identities.</param>
    /// <param name="finished">Number of finished entries exposed at the start of the list.</param>
    /// <param name="states">Bit mask of states observed within that prefix.</param>
    /// <param name="running">Optional snapshot at the position immediately following the prefix.</param>
    internal sealed class SamplerHistory(List<FrozenTrial> trials, int finished, int states, FrozenTrial? running)
        : IReadOnlyList<FrozenTrial>
    {
        /// <summary>Bit mask with one bit for each trial state represented in the finished prefix.</summary>
        internal int FinishedStates => states;
        /// <summary>Snapshot following the finished prefix, or null for a view of finished trials alone.</summary>
        internal FrozenTrial? Running { get; private set; } = running;
        /// <summary>Creates a view limited to the finished part of this history.</summary>
        /// <returns>A view sharing the same trial list and state mask without the running snapshot.</returns>
        internal SamplerHistory Finished() => new(trials, finished, states, null);
        /// <summary>Number of visible trials, including the optional trailing running record.</summary>
        public int Count { get; } = finished + (running is null ? 0 : 1);

        /// <summary>Replaces the running snapshot in this view with a working copy of the same trial number.</summary>
        /// <param name="copy">Working record to expose at the end of the view.</param>
        /// <exception cref="System.InvalidOperationException">
        ///     The view has no running entry or the copy has a different trial number.
        /// </exception>
        internal void MirrorRunning(FrozenTrial copy)
        {
            if (copy.Number != finished || Running is null)
                throw new InvalidOperationException("Only the running trial can be mirrored.");
            Running = copy;
        }

        /// <summary>Reads a visible record by its study-local trial number.</summary>
        /// <param name="index">Zero-based position in the captured history.</param>
        /// <returns>The finished record at that position or the trailing running snapshot.</returns>
        /// <exception cref="System.ArgumentOutOfRangeException">The position falls outside this view.</exception>
        public FrozenTrial this[int index]
        {
            get
            {
                if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
                return index == finished ? Running! : trials[index];
            }
        }

        /// <summary>Enumerates the captured prefix followed by the optional running snapshot.</summary>
        /// <returns>An enumerator over the visible records in trial-number order.</returns>
        public IEnumerator<FrozenTrial> GetEnumerator()
        {
            for (int i = 0; i < finished; i++) yield return trials[i];
            if (Running is not null) yield return Running;
        }

        /// <summary>Provides the same trial order through the nongeneric collection interface.</summary>
        /// <returns>An enumerator over the finished prefix and optional running record.</returns>
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <param name="deepcopy">Whether to copy trial records; treat records returned with false as read-only.</param>
    /// <param name="states">States to include; null includes every state.</param>
    /// <inheritdoc />
    public override List<FrozenTrial> GetAllTrials(
        int studyId, bool deepcopy = true, IReadOnlyCollection<TrialState>? states = null)
    {
        lock (_lock)
        {
            CheckStudyId(studyId);

            List<FrozenTrial> trials;

            // Optimized retrieval of trials in the WAITING state to improve performance
            // for the call, `GetAllTrials(states: new[] { TrialState.Waiting })`.
            if (states is { Count: 1 } && states.Contains(TrialState.Waiting))
            {
                trials = WaitingTrialsUnlocked(_studies[studyId]) ?? new List<FrozenTrial>();
            }
            else if (states is null)
            {
                trials = new List<FrozenTrial>(_studies[studyId].Trials);
            }
            else
            {
                var studyTrials = _studies[studyId].Trials;
                // Under the lock the list is stable for the same two passes as a study's
                // cached snapshot. The mask is valid for arrays. Other collections can
                // define their own membership semantics, so keep calling Contains on them.
                if (states is TrialState[])
                    trials = Study.FilterByState(studyTrials, states);
                else
                {
                    trials = new List<FrozenTrial>();
                    foreach (var t in studyTrials)
                        if (states.Contains(t.State))
                            trials.Add(t);
                }
            }

            if (deepcopy)
            {
                trials = trials.Select(t => t.DeepCopy()).ToList();
            }
            else
            {
                // Finished records are immutable. On full snapshots remember how
                // far we can skip, stopping at the first running or waiting trial.
                // Filtered lists have different offsets and start from zero.
                int start = 0;
                if (states is null)
                    start = AdvanceFinishedPrefix(_studies[studyId]);
                for (int i = start; i < trials.Count; i++)
                    if (!trials[i].State.IsFinished())
                        HandOut(trials[i]);
            }

            return trials;
        }
    }

    // Ask normally finds an empty queue. Avoid both the state filter and an
    // empty List allocation, retaining the same snapshot when work is queued.
    /// <summary>Collects queued records and marks them as shared before releasing the storage lock.</summary>
    /// <param name="studyId">Study whose queue is being read.</param>
    /// <returns>Waiting trials in number order, or null if the queue is empty.</returns>
    /// <exception cref="NumSharp.KeyError">The study identifier is unknown.</exception>
    internal List<FrozenTrial>? ReadWaitingTrials(int studyId)
    {
        lock (_lock)
        {
            var waiting = WaitingTrialsUnlocked(CheckStudyId(studyId));
            if (waiting is not null)
                foreach (var trial in waiting)
                    HandOut(trial);
            return waiting;
        }
    }

    /// <summary>Advances the cached queue position past records that are no longer waiting.</summary>
    /// <param name="study">Study whose queue the caller holds locked.</param>
    /// <returns>Index of the first waiting trial, or the trial count if none is waiting.</returns>
    private static int FindWaitingTrial(StudyInfo study)
    {
        var trials = study.Trials;
        int i = study.NextWaiting;
        while (i < trials.Count && trials[i].State != TrialState.Waiting)
            i++;
        return study.NextWaiting = i;
    }

    /// <summary>Collects the remaining waiting trials while the caller holds the storage lock.</summary>
    /// <param name="study">Study containing the queue to scan.</param>
    /// <returns>Waiting records in trial-number order, or null when there are none.</returns>
    private static List<FrozenTrial>? WaitingTrialsUnlocked(StudyInfo study)
    {
        var trials = study.Trials;
        int first = FindWaitingTrial(study);
        if (first == trials.Count)
            return null;
        var waiting = new List<FrozenTrial> { trials[first] };
        for (int i = first + 1; i < trials.Count; i++)
        {
            var trial = trials[i];
            if (trial.State == TrialState.Waiting)
                waiting.Add(trial);
        }
        return waiting;
    }

    /// <param name="studyId">Storage identifier of the study; distinct from its name.</param>
    /// <summary>Rejects identifiers that are absent from this storage instance.</summary>
    /// <returns>Study metadata associated with the supplied identifier.</returns>
    /// <exception cref="NumSharp.KeyError">The identifier does not exist.</exception>
    private StudyInfo CheckStudyId(int studyId)
    {
        if (!_studies.TryGetValue(studyId, out var study))
            throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                $"No study with study_id {studyId} exists."));
        return study;
    }

    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Rejects identifiers that are absent from this storage instance.</summary>
    /// <returns>The owning study and the trial's zero-based number within that study.</returns>
    /// <exception cref="NumSharp.KeyError">The identifier does not exist.</exception>
    private (StudyInfo Study, int Number) GetTrialLocation(int trialId)
    {
        if (trialId == _latestLocation.Id && _latestLocation.Study is { } study)
            return (study, _latestLocation.Number);
        if (!_trialIdToStudyIdAndNumber.TryGetValue(trialId, out var location))
            throw new KeyError(string.Create(CultureInfo.InvariantCulture,
                $"No trial with trial_id {trialId} exists."));
        return (_studies[location.StudyId], location.Number);
    }

    private sealed class StudyInfo
    {
        /// <param name="name">Study name registered in this storage instance.</param>
        /// <param name="directions">Objective directions in the same order as the objective values.</param>
        /// <summary>Initializes the in-memory metadata and empty trial history for a study.</summary>
        internal StudyInfo(string name, List<StudyDirection> directions)
        {
            Name = name;
            Directions = directions;
        }

        /// <summary>Cached trials keyed by their per-study number.</summary>
        internal List<FrozenTrial> Trials { get; } = new();
        /// <summary>First index that may still contain queued work, under the storage lock.</summary>
        internal int NextWaiting;
        /// <summary>Contiguous finished records seen by previous full snapshots, under the storage lock.</summary>
        internal int FinishedPrefixLength;
        /// <summary>Union of trial-state bits observed while advancing the contiguous finished prefix.</summary>
        internal int FinishedStates;
        /// <summary>Canonical name string and most recently recorded distribution per parameter (plan 13, S7).</summary>
        internal Dictionary<string, (string Name, BaseDistribution Distribution)> Parameters { get; } = new();
        /// <summary>Copy-on-write user attributes for the study.</summary>
        internal OrderedDict<string, object?> UserAttrs { get; set; } = new();
        /// <summary>Copy-on-write internal attributes for the study.</summary>
        internal OrderedDict<string, object?> SystemAttrs { get; set; } = new();
        /// <summary>
        ///     Whether a reader holds the current system attribute dictionary, requiring a copy before the next
        ///     write.
        /// </summary>
        internal bool SystemAttrsShared;
        /// <summary>Registered study name.</summary>
        internal string Name { get; }
        /// <summary>Study directions in objective order.</summary>
        internal List<StudyDirection> Directions { get; }
        /// <summary>Stable list index of the best completed trial, local to this study.</summary>
        internal int? BestTrialNumber { get; set; }

        /// <summary>
        ///     The study's parameter schemas for compact finished trials (plan 13, item S12); created by the first trial
        ///     that finishes in a storage built with <c>compactFinishedTrials: true</c>, so other storages never hold one.
        /// </summary>
        internal ParamSchemaCache? Schemas { get; set; }

        /// <summary>
        ///     The latest view <c>GetTrialsPrefixView</c> handed out, reused while the study holds as many trials as it
        ///     covers (2026-12-07 perf pass). Read and written under the storage's lock.
        /// </summary>
        internal TrialsPrefixView? PrefixView { get; set; }

        /// <summary>The study's reader of unfinished records for its views, made on the first view. Under the storage's lock.</summary>
        internal Func<int, FrozenTrial>? UnfinishedReader { get; set; }
    }
}
