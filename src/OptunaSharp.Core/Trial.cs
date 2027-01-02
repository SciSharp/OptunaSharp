using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Pruners;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp;

/// <summary>
///     A trial is a process of evaluating an objective function.
///     Port of <c>optuna/trial/_trial.py: Trial</c>.
///
///     This object is passed to an objective function and provides interfaces to get parameter
///     suggestion, manage the trial's state, and set/get user-defined attributes of the trial.
///
///     Note that the direct use of this constructor is not recommended. This object is
///     seamlessly instantiated and passed to the objective function behind the
///     <see cref="Study.Optimize(Func{Trial, double}, int?, double?, int, Type[], IEnumerable{Action{Study, FrozenTrial}}, bool, bool, TrialExecutorOptions, CancellationToken)" />
///     method; hence library users do not care about instantiation of this object.
/// </summary>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html">Official Optuna active-trial contract.</seealso>
public class Trial : BaseTrial
{
    /// <summary>The parent <see cref="Study" />.</summary>
    public Study Study { get; }

    /// <summary>
    ///     The cancellation token of the <c>Optimize</c> call running this trial (its <c>ct</c> argument), or
    ///     <see cref="CancellationToken.None" /> for a trial from <see cref="Study.Ask(OrderedDict{string, BaseDistribution})" />
    ///     or one built directly. OptunaSharp only: Python interrupts a running objective with <c>KeyboardInterrupt</c>
    ///     instead.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         An objective may poll it (<see cref="CancellationToken.ThrowIfCancellationRequested" />) or hand it to
    ///         cancellable work, so that a long evaluation stops when the caller cancels the run. An
    ///         <see cref="OperationCanceledException" /> that escapes the objective while the token is cancelled stores
    ///         this trial as FAIL, as Python stores the trial its <c>KeyboardInterrupt</c> lands in, skips the callbacks,
    ///         and ends the <c>Optimize</c> call whatever its <c>catch</c> argument holds.
    ///     </para>
    ///     <para>
    ///         An objective that ignores the token runs to its end and is stored as it returns; the run stops before the
    ///         next trial. Observing the token is the objective's choice, as in any cooperative .NET cancellation.
    ///     </para>
    /// </remarks>
    public CancellationToken CancellationToken { get; internal set; }

    /// <summary>Storage identifier for this trial, separate from its per-study number.</summary>
    internal readonly int TrialId;
    /// <summary>Storage backend shared with the parent study.</summary>
    internal readonly BaseStorage Storage;

    private readonly FrozenTrial _cachedFrozenTrial;
    private OrderedDict<string, BaseDistribution>? _relativeSearchSpace;
    private OrderedDict<string, object?>? _relativeParams;
    // The exact random sampler always produces two empty maps. Keep private
    // markers until a caller asks for a mutable map owned by this trial.
    private static readonly OrderedDict<string, BaseDistribution> EmptyRandomSpace = new();
    private static readonly OrderedDict<string, object?> EmptyRandomParams = new();
    private readonly OrderedDict<string, object?>? _fixedParams;

    // Serializes this trial's operations (suggest, report, prune check, attributes, constraint) when several
    // threads drive one Trial. Optuna's Trial is not thread-safe: its "already reported?" check and the write
    // after it are separate steps, so racing reporters stored the LAST value of a step instead of the first
    // (5-23% of contended steps here, 63% in Python 5.0), and the cache dictionaries were written concurrently.
    // Uncontended in the usual one-thread-per-trial use, so single-threaded behavior is unchanged.
    // Lock order: this monitor, then the pruner's or sampler's SyncRoot, then the storage's own lock.
    // Always entered through MonitorGate.Scope, never a plain lock: it comes before the Python GIL in that order, so a
    // thread holding the GIL must release it while it waits here, or a second thread driving this Trial could hold
    // this monitor while it waits for a sampler whose holder needs the GIL (P3-1).
    private readonly object _syncRoot = new();

    // The worker's own sampler instance when this trial was asked by a worker of an Optimize(nJobs) call with
    // SamplerConcurrency.PerWorker, bound here so a trial handed to another thread still samples with the instance that
    // ran its BeforeTrial; null otherwise, and then every call reads Study.Sampler afresh, as before.
    private readonly BaseSampler? _workerSampler;

    /// <summary>
    ///     The sampler for this trial's next call: its worker's instance (<see cref="SamplerConcurrency.PerWorker" />), or
    ///     <see cref="Study.Sampler" /> read now, so a sampler swapped on the study takes effect as it always has.
    /// </summary>
    private BaseSampler CurrentSampler => _workerSampler ?? Study.Sampler;

    // The storage's own record of this trial as of construction, for MirrorIntoThreadCache. Python's Trial mutates the
    // storage object it was created from; the port mutates a detached copy (see the constructor) and mirrors the
    // visibility instead. For a storage that hands out a record it never copies, a cache holding this very object is
    // mirrored into as before; the in-memory and journal storages are matched through write counts instead (QA-105).
    private FrozenTrial _cacheAlias;

    // This trial's private copy in the current thread's cache, once a write replaced a storage record there with it
    // (written only here and safe to mutate in place); null before. A cache refetched since holds a storage record again.
    private FrozenTrial? _mirrorCopy;

    // The dictionary groups _mirrorCopy shares with this trial, decided when it was placed: the trial's later writes to
    // these groups are applied to it, writes to the others are not (Python's cached record kept its own dictionaries).
    private TrialRecordGroups _mirrorShares;

    // The write counts of the storage's record as of construction, read under the storage's lock (QA-105). A record version
    // of this trial in the cache still shares a dictionary group with Python's Trial object exactly when the group's count
    // has not moved since.
    private readonly TrialRecordWriteCounts _creationWriteCounts;

    // True for the storages that hand out their own records and replace them copy-on-write per dictionary group, as
    // Optuna's in-memory and journal storages do: every version of this trial's record in the cache is then a version of
    // the object Python's Trial mutates. Exact types only, like the in-memory read below: a subclass may copy on read.
    private readonly bool _storageSharesRecords;

    // _cacheAlias's FrozenTrial.StorageWriteVersion when this trial read it (2026-12-07 perf pass). The in-memory storage
    // no longer hands the record out to this trial, so it may write that very object in place; an object whose count has
    // moved since is, in Python's copy-on-write terms, a newer record than the one this trial was created from, and a cache
    // that holds it must not be mirrored into (Python's cache could never hold this trial's object then).
    private int _cacheAliasWriteVersion;

    // GetLatestTrial's lazy system-attribute loader, created on first use and shared by every view of this trial.
    private Func<OrderedDict<string, object?>>? _systemAttrsLoader;

    /// <param name="study">Study whose history and storage are used by the operation.</param>
    /// <param name="trialId">Storage identifier of the trial; distinct from its per-study trial number.</param>
    /// <summary>Binds to an existing trial record and invokes the sampler's BeforeTrial hook.</summary>
    /// <exception cref="NumSharp.KeyError">The trial identifier does not exist in storage.</exception>
    /// <exception cref="System.Exception">The configured storage or sampler hook fails; its original exception propagates.</exception>
    /// <remarks>
    ///     The trial keeps a private copy of the stored record. Python's <c>Trial</c> keeps the storage's own
    ///     object and later mutates it, after the storage has already replaced it with a copy-on-write update.
    ///     Other threads may still hold that object from <c>GetAllTrials(deepcopy: false)</c>, so the mutation
    ///     was a data race on its dictionaries.
    /// </remarks>
    public Trial(Study study, int trialId)
        : this(study, trialId, null, null)
    {
    }

    /// <summary>
    ///     Initializes an active trial from a stored record and its private working copy, fetching both when
    ///     needed.
    /// </summary>
    /// <param name="study">Study supplying storage, sampling and pruning behavior.</param>
    /// <param name="trialId">Storage identifier of the running trial.</param>
    /// <param name="stored">
    ///     Optional record identity captured during creation under the in-memory storage lock.
    /// </param>
    /// <param name="copy">
    ///     Private working copy captured with the stored record, or null when both must be read.
    /// </param>
    /// <exception cref="NumSharp.KeyError">The requested trial cannot be found in storage.</exception>
    /// <exception cref="System.Exception">
    ///     Storage, study filtering and sampler initialization failures propagate.
    /// </exception>
    internal Trial(Study study, int trialId, FrozenTrial? stored, FrozenTrial? copy)
    {
        Study = study;
        TrialId = trialId;

        Storage = study.Storage;

        if (stored is not null)
        {
            // Fresh from TryCreateForAsk. The copy was taken at version zero
            // under the storage lock. The stored object is only an identity.
            _cachedFrozenTrial = copy!;
        }
        else if (Storage.GetType() == typeof(InMemoryStorage))
        {
            // Read and copied under the storage's lock, without handing the record out: the storage keeps writing it in
            // place, so this trial's first suggestion no longer copies the whole record (2026-12-07 perf pass). The write
            // count read with it lets MirrorIntoThreadCache tell this object from the same object written in place since.
            // Only the exact type: a subclass may override GetTrial.
            (stored, _cachedFrozenTrial, _cacheAliasWriteVersion) =
                ((InMemoryStorage)Storage).ReadForNewTrialObject(TrialId, DetachedCopy);
        }
        else
        {
            stored = Storage.GetTrial(TrialId);
            _cachedFrozenTrial = DetachedCopy(stored);
            _cacheAliasWriteVersion = stored.StorageWriteVersion;
        }
        _cacheAlias = stored;
        // The copy carries the record's write counts as read with it (under the in-memory storage's lock above).
        _creationWriteCounts = _cachedFrozenTrial.WriteCounts;
        _storageSharesRecords = Storage.GetType() == typeof(InMemoryStorage)
                                || Storage.GetType() == typeof(Storages.Journal.JournalStorage);
        _workerSampler = study.ThreadLocal.SamplerOverride;
        var filteredStudy = PrunerHelpers.FilterStudy(Study, _cachedFrozenTrial);

        // Sampler monitors are entered through the sampler's EnterMonitor, so a Python-bridged sampler can release the
        // GIL while it waits: an objective that holds Py.GIL() must never block on the monitor (P3-1).
        var sampler = CurrentSampler;
        // Exact RandomSampler inherits the empty hook. Keep the normal entry
        // when a runtime has installed a monitor hook, and for all subclasses.
        if (sampler.GetType() != typeof(RandomSampler) || MonitorGate.Hook is not null)
            sampler.Locked((sampler, filteredStudy, trial: _cachedFrozenTrial),
                static s => s.sampler.BeforeTrial(s.filteredStudy, s.trial));

        // NOTE(not522): Evaluate it lazily to get as latest search as possible.
        _relativeSearchSpace = null;
        _relativeParams = null;
        _fixedParams = _cachedFrozenTrial.HasDeferredFields ? null
            : _cachedFrozenTrial.SystemAttrsDict.GetValueOrDefault("fixed_params") as OrderedDict<string, object?>;
    }

    /// <summary>Gets the inferred relative search space, or null before lazy sampling begins.</summary>
    internal OrderedDict<string, BaseDistribution>? RelativeSearchSpace
    {
        get
        {
            var space = _relativeSearchSpace;
            if (!ReferenceEquals(space, EmptyRandomSpace))
                return space;
            using (MonitorGate.Scope(_syncRoot))
            {
                if (ReferenceEquals(_relativeSearchSpace, EmptyRandomSpace))
                    _relativeSearchSpace = new();
                return _relativeSearchSpace;
            }
        }
    }

    /// <summary>Gets and lazily computes the jointly sampled parameter values.</summary>
    /// <exception cref="System.Exception">The configured sampler fails while inferring or sampling its relative search space.</exception>
    internal OrderedDict<string, object?> RelativeParams
    {
        get
        {
            using (MonitorGate.Scope(_syncRoot))
            {
                var values = GetRelativeParamsUnderLock();
                if (ReferenceEquals(values, EmptyRandomParams))
                    _relativeParams = values = new();
                return values;
            }
        }
    }

    /// <summary>
    ///     Infers the relative search space and samples it once while the caller holds the trial monitor.
    /// </summary>
    /// <returns>
    ///     The cached relative parameters, or an empty map when the sampler has no relative suggestions.
    /// </returns>
    /// <exception cref="System.Exception">
    ///     Study filtering, search-space inference and relative sampling failures propagate.
    /// </exception>
    private OrderedDict<string, object?> GetRelativeParamsUnderLock()
    {
        if (_relativeParams is null)
        {
            var study = PrunerHelpers.FilterStudy(Study, _cachedFrozenTrial);
            // Inference and sampling form one sampler call, as in Python: a concurrent trial must not
            // change the sampler's state between the two.
            var sampler = CurrentSampler;
            // The exact random sampler has no relative state. Both markers
            // belong to this trial, whose monitor the caller already holds.
            if (sampler.GetType() == typeof(RandomSampler) && MonitorGate.Hook is null)
            {
                _relativeSearchSpace = EmptyRandomSpace;
                return _relativeParams = EmptyRandomParams;
            }
            using (MonitorGate.Scope(sampler.SyncRoot))
            {
                if (sampler.GetType() == typeof(RandomSampler))
                {
                    _relativeSearchSpace = EmptyRandomSpace;
                    _relativeParams = EmptyRandomParams;
                }
                else
                {
                    _relativeSearchSpace = sampler.InferRelativeSearchSpace(study, _cachedFrozenTrial);
                    _relativeParams = sampler.SampleRelative(study, _cachedFrozenTrial, _relativeSearchSpace);
                }
            }
        }
        return _relativeParams;
    }

    /// <summary>
    ///     A private copy of a stored trial record: the scalars are shared, the five dictionaries this trial
    ///     mutates (parameters, distributions, user and system attributes, intermediate values) are cloned.
    /// </summary>
    /// <param name="stored">The record returned by the storage, possibly the storage's live object.</param>
    /// <returns>A record whose dictionaries no other object references.</returns>
    /// <remarks>
    ///     Each copy reserves the stored dictionary's capacity, which the in-memory storage sizes like the study's latest
    ///     trial: the parameters this trial suggests then go in without reallocating (2026-12-07 perf pass). Capacity is
    ///     not observable; the entries and their order are the stored record's.
    /// </remarks>
    internal static FrozenTrial DetachedCopy(FrozenTrial stored)
        => DetachedCopy(stored, stored, TrialRecordGroups.All);

    /// <summary>Copies a stored record while detaching each mutable dictionary from its source.</summary>
    /// <param name="stored">Record supplying identity, scalar fields and any unshared dictionary groups.</param>
    /// <param name="current">Working trial supplying the groups that still share the stored version's lineage.</param>
    /// <param name="shares">Flags selecting which groups to copy from the working trial.</param>
    /// <returns>A trial with its own dictionaries and the original contained objects.</returns>
    private static FrozenTrial DetachedCopy(FrozenTrial stored, FrozenTrial current, TrialRecordGroups shares)
    {
        var copy = stored.ShallowCopy();
        var parameters = (shares & TrialRecordGroups.Params) != 0 ? current : stored;
        var user = (shares & TrialRecordGroups.UserAttrs) != 0 ? current : stored;
        var system = (shares & TrialRecordGroups.SystemAttrs) != 0 ? current : stored;
        var reports = (shares & TrialRecordGroups.IntermediateValues) != 0 ? current : stored;
        copy.ParamsDict = parameters.ParamsDict.ShallowClone(parameters.ParamsDict.Capacity);
        copy.DistributionsDict = parameters.DistributionsDict.ShallowClone(parameters.DistributionsDict.Capacity);
        copy.UserAttrsDict = user.UserAttrsDict.ShallowClone(user.UserAttrsDict.Capacity);
        copy.SystemAttrsDict = system.SystemAttrsDict.ShallowClone(system.SystemAttrsDict.Capacity);
        copy.IntermediateValues = reports.IntermediateValues.ShallowClone(reports.IntermediateValues.Capacity);
        return copy;
    }

    /// <summary>
    ///     Suggest a value for the floating point parameter.
    /// </summary>
    /// <param name="name">A parameter name.</param>
    /// <param name="low">
    ///     Lower endpoint of the range of suggested values. <c>low</c> is included in the range.
    ///     <c>low</c> must be less than or equal to <c>high</c>. If <c>log</c> is <c>true</c>,
    ///     <c>low</c> must be larger than 0.
    /// </param>
    /// <param name="high">
    ///     Upper endpoint of the range of suggested values. <c>high</c> is included in the range.
    /// </param>
    /// <param name="step">A step of discretization. Cannot be combined with <c>log</c>.</param>
    /// <param name="log">A flag to sample the value from the log domain or not.</param>
    /// <returns>A suggested float value.</returns>
    /// <exception cref="NumSharp.ValueError">The distribution is invalid, a required stored parameter is missing, or a repeated suggestion changes its distribution kind, logarithmic scale, or categorical choices.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    /// <exception cref="NumSharp.TypeError">The stored or sampled value cannot be converted to a float.</exception>
    public override double SuggestFloat(string name, double low, double high, double? step = null, bool log = false)
    {
        FloatDistribution distribution;
        if (step is null)
        {
            // Identical to the numerical sharing rule in InMemoryStorage. Preserve
            // signed zeros and NaN payloads, which ordinary double equality loses.
            var local = Study.ThreadLocal;
            var last = local.LastContinuous;
            if (last is null || last.Log != log || last.Step is not null
                || BitConverter.DoubleToInt64Bits(last.Low) != BitConverter.DoubleToInt64Bits(low)
                || BitConverter.DoubleToInt64Bits(last.High) != BitConverter.DoubleToInt64Bits(high))
                local.LastContinuous = last = new FloatDistribution(low, high, log: log);
            distribution = last;
        }
        else
        {
            distribution = new FloatDistribution(low, high, log: log, step: step);
        }
        var suggestedValue = Suggest(name, distribution, out var previous);
        if (previous is not null)
            CheckDistribution(name, distribution, previous);
        return PyFloat.TryConvert(suggestedValue, out double v)
            ? v
            : throw new TypeError("float-castable value is expected.");
    }

    /// <summary>
    ///     Suggest a value for the integer parameter. The value is sampled from the integers in
    ///     <c>[low, high]</c>.
    /// </summary>
    /// <param name="name">A parameter name.</param>
    /// <param name="low">Lower endpoint of the range of suggested values (included).</param>
    /// <param name="high">Upper endpoint of the range of suggested values (included).</param>
    /// <param name="step">Positive integer spacing; logarithmic sampling requires a step of one.</param>
    /// <param name="log">A flag to sample the value from the log domain or not.</param>
    /// <returns>The suggested or previously recorded integer value.</returns>
    /// <exception cref="NumSharp.ValueError">The distribution is invalid, a required stored parameter is missing, or a repeated suggestion changes its distribution kind, logarithmic scale, or categorical choices.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    /// <exception cref="System.FormatException">A stored or sampled string is not an integer.</exception>
    /// <exception cref="System.OverflowException">An integer conversion exceeds Int64.</exception>
    /// <exception cref="System.InvalidCastException">The value does not support integer conversion.</exception>
    public override long SuggestInt(string name, long low, long high, long step = 1, bool log = false)
    {
        IntDistribution distribution;
        if (step == 1)
        {
            var local = Study.ThreadLocal;
            var last = local.LastUnitStepInteger;
            if (last is null || last.Low != low || last.High != high || last.Log != log)
                local.LastUnitStepInteger = last = new IntDistribution(low, high, log: log);
            distribution = last;
        }
        else
        {
            distribution = new IntDistribution(low, high, log: log, step: step);
        }
        var suggested = Suggest(name, distribution, out var previous);
        long suggestedValue = suggested switch
        {
            long l => l,
            double d => (long)d,
            bool b => b ? 1L : 0L,
            _ => Convert.ToInt64(suggested, System.Globalization.CultureInfo.InvariantCulture),
        };
        if (previous is not null)
            CheckDistribution(name, distribution, previous);
        return suggestedValue;
    }

    /// <summary>
    ///     Suggest a value for the categorical parameter. The value is sampled from
    ///     <paramref name="choices" />.
    /// </summary>
    /// <param name="name">Parameter name; repeated suggestions refer to the same parameter.</param>
    /// <param name="choices">Nonempty sequence of categorical candidates; order is retained and determines stored indices.</param>
    /// <returns>The suggested or previously recorded categorical value.</returns>
    /// <exception cref="NumSharp.ValueError">The distribution is invalid, a required stored parameter is missing, or a repeated suggestion changes its distribution kind, logarithmic scale, or categorical choices.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    /// <exception cref="NumSharp.TypeError">A stored or sampled value is not a supported categorical scalar.</exception>
    /// <exception cref="System.ArgumentNullException">The choices sequence is null.</exception>
    public override CategoricalChoice SuggestCategorical(string name, IEnumerable<CategoricalChoice> choices)
    {
        // There is no need to call CheckDistribution because CategoricalDistribution does not
        // support dynamic value space.
        return CategoricalChoice.From(Suggest(name, new CategoricalDistribution(choices)));
    }

    /// <inheritdoc />
    /// <remarks>
    ///     Reuses <paramref name="distribution" /> as-is — no per-call rebuild, and because the same instance
    ///     reaches the study's parameter registry on every trial, the per-suggest compatibility check
    ///     short-circuits by reference. The instance is stored into the trial record; it must stay immutable.
    /// </remarks>
    public override CategoricalChoice SuggestCategorical(string name, CategoricalDistribution distribution)
    {
        if (distribution is null)
            throw new ArgumentNullException(nameof(distribution));
        return CategoricalChoice.From(Suggest(name, distribution));
    }

    /// <summary>
    ///     Report an objective function value for a given step.
    ///
    ///     The reported values are used by the pruners to determine whether this trial should be
    ///     pruned. If this method is called multiple times at the same <paramref name="step" />
    ///     in a trial, the reported value only the first time is stored and the reported values
    ///     from the second time are ignored.
    /// </summary>
    /// <param name="value">A value returned from the objective function.</param>
    /// <param name="step">
    ///     Step of the trial (e.g., Epoch of neural network training). Note that pruners assume
    ///     that <c>step</c> starts at zero. <c>step</c> must be a non-negative integer. It is 64-bit, as
    ///     Python's unbounded <c>int</c> is in journal, SQLite and in-memory storages; the PostgreSQL and
    ///     MySQL schemas keep Optuna's 32-bit column, which refuses a larger step.
    /// </param>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    /// <exception cref="System.NotImplementedException">Reporting intermediate values is unsupported for multi-objective studies.</exception>
    /// <exception cref="NumSharp.ValueError">The reporting step is negative.</exception>
    public override void Report(double value, long step)
    {
        if (Study.Directions.Count > 1)
            throw new NotImplementedException(
                "Trial.report is not supported for multi-objective optimization.");

        if (step < 0)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"`step={step}` must be non-negative."));

        // The check and the write form one step under this trial's monitor, so the first report of a step wins
        // even when several threads report it at once (Optuna documents first-wins but races here).
        using (MonitorGate.Scope(_syncRoot))
        {
            if (_cachedFrozenTrial.IntermediateValues.ContainsKey(step))
            {
                // Do nothing if already reported.
                OptunaWarnings.Warn(string.Create(CultureInfo.InvariantCulture,
                    $"The reported value is ignored because this `step={step}` is already reported."));
                return;
            }

            // Publish to storage before changing the cache so a rejected write cannot appear successful
            // to the objective or to a later pruning decision on this Trial instance.
            Storage.SetTrialIntermediateValue(TrialId, step, value);
            _cachedFrozenTrial.IntermediateValues[step] = value;
            MirrorIntoThreadCache(
                TrialRecordGroups.IntermediateValues, (step, value), static (t, s) => t.IntermediateValues[s.step] = s.value);
        }
    }

    /// <summary>
    ///     Suggest whether the trial should be pruned or not.
    ///
    ///     The suggestion is made by a pruning algorithm associated with the trial and is based
    ///     on previously reported values. The algorithm can be specified when constructing a
    ///     <see cref="Study" />.
    /// </summary>
    /// <returns>True if the configured pruner recommends stopping the trial.</returns>
    /// <exception cref="System.NotImplementedException">Pruning through Trial is unsupported for multi-objective studies.</exception>
    /// <exception cref="System.Exception">The configured pruner or storage provider fails.</exception>
    public override bool ShouldPrune()
    {
        if (Study.Directions.Count > 1)
            throw new NotImplementedException(
                "Trial.should_prune is not supported for multi-objective optimization.");

        // The latest-trial view shares this trial's dictionaries, so a concurrent Report on this trial waits until
        // the pruner is done reading them. The pruner's monitor keeps its own state whole across trials.
        using (MonitorGate.Scope(_syncRoot))
        {
            var trial = GetLatestTrialUnderLock();
            var pruner = Study.Pruner;
            return pruner.Locked((pruner, Study, trial), static s => s.pruner.Prune(s.Study, s.trial));
        }
    }

    /// <summary>
    ///     Set user attributes to the trial, accessible via <see cref="UserAttrs" />.
    /// </summary>
    /// <param name="key">A key string of the attribute.</param>
    /// <param name="value">A value of the attribute. The value should be JSON serializable.</param>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    public override void SetUserAttr(string key, object? value)
    {
        using (MonitorGate.Scope(_syncRoot))
        {
            Storage.SetTrialUserAttr(TrialId, key, value);
            _cachedFrozenTrial.UserAttrsDict[key] = value;
            MirrorIntoThreadCache(
                TrialRecordGroups.UserAttrs, (key, value), static (t, s) => t.UserAttrsDict[s.key] = s.value);
        }
    }

    /// <summary>
    ///     Set several user attributes to the trial at once (Rustuna's <c>set_user_attrs</c>; plan 13, item S8), with one
    ///     storage call: the stored and cached result is what <see cref="SetUserAttr(string, object?)" /> once per entry
    ///     leaves.
    /// </summary>
    /// <param name="attrs">The attributes, set in enumeration order. The values should be JSON serializable.</param>
    /// <exception cref="ArgumentNullException"><paramref name="attrs" /> is null.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished; nothing is set.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage; nothing is set.</exception>
    /// <exception cref="System.Exception">A configured storage fails; its exception propagates.</exception>
    /// <remarks>
    ///     The storage writes the batch in one step (<see cref="Storages.BaseStorage.SetTrialUserAttrs" />), and the trial's
    ///     own copy is updated only after the storage accepted it, so a refused batch leaves both unchanged. Under the
    ///     trial's monitor, like <see cref="SetUserAttr(string, object?)" />, so a concurrent read of this trial's
    ///     attributes sees the batch whole or not at all.
    /// </remarks>
    public override void SetUserAttrs(IReadOnlyDictionary<string, object?> attrs)
    {
        ArgumentNullException.ThrowIfNull(attrs);
        if (attrs.Count == 0)
            return;
        using (MonitorGate.Scope(_syncRoot))
        {
            Storage.SetTrialUserAttrs(TrialId, attrs);
            foreach (var (key, value) in attrs)
                _cachedFrozenTrial.UserAttrsDict[key] = value;
            MirrorIntoThreadCache(TrialRecordGroups.UserAttrs, attrs, static (t, a) =>
            {
                foreach (var (key, value) in a)
                    t.UserAttrsDict[key] = value;
            });
        }
    }

    // Trial.set_system_attr (deprecated 3.1.0) was removed in Optuna 5.0.0 (#6834). Optuna-internal
    // writers call Storage.SetTrialSystemAttr(TrialId, key, value) directly; users keep SetUserAttr.

    /// <summary>Python <c>Trial._suggest</c>.</summary>
    /// <param name="name">Parameter name; repeated suggestions refer to the same parameter.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <returns>The external parameter value; an out-of-range fixed numeric value may be returned with a warning.</returns>
    /// <exception cref="NumSharp.ValueError">A required parameter is absent, its representation is invalid, or distributions are incompatible.</exception>
    /// <exception cref="System.Exception">A sampler hook or storage operation fails; its original exception propagates.</exception>
    internal object? Suggest(string name, BaseDistribution distribution)
        => Suggest(name, distribution, out _);

    // Only a repeated suggestion can disagree with the distribution on record. Return the first
    // distribution from the lookup under the trial monitor so a numeric suggestion needn't enter
    // it again. The caller still emits any warning outside the monitor, after the int conversion.
    /// <summary>
    ///     Reuses an existing suggestion or resolves a new one in fixed, singleton, relative and independent
    ///     order.
    /// </summary>
    /// <param name="name">Parameter name used for the lookup and any storage write.</param>
    /// <param name="distribution">
    ///     Requested distribution, checked against any previously recorded distribution.
    /// </param>
    /// <param name="previous">The recorded distribution for a repeated suggestion, otherwise null.</param>
    /// <returns>The external parameter value, including fixed values accepted with a warning.</returns>
    /// <exception cref="NumSharp.ValueError">
    ///     The value cannot be represented or the distributions are incompatible.
    /// </exception>
    /// <exception cref="System.Exception">Storage, pruning and sampler failures propagate to the caller.</exception>
    private object? Suggest(string name, BaseDistribution distribution, out BaseDistribution? previous)
    {
        var storage = Storage;
        int trialId = TrialId;

        // One suggestion is one step: two threads suggesting the same name on this trial must not both sample it.
        using (MonitorGate.Scope(_syncRoot))
        {
            // Python builds `trial = self._get_latest_trial()` here, a shallow view of the cached trial. Only the sampler's
            // independent call and the pruner's study filter below can see that view; every other branch reads its
            // dictionaries, which are the cached trial's own (a shallow copy shares them), so those reads go to the cached
            // trial and the view is built only where it is passed on (2026-12-07 perf pass: one FrozenTrial per suggestion
            // was a quarter of a random-sampled study's allocation). Nothing else in between changes the cached trial.
            var cached = _cachedFrozenTrial;

            object? paramValue;
            bool deferred = cached.HasDeferredFields;
            if (deferred ? cached.HasBufferedParameter(name, out previous)
                         : cached.DistributionsDict.TryGetValue(name, out previous))
            {
                // No need to sample if already suggested.
                Distribution.CheckDistributionCompatibility(previous!, distribution);
                paramValue = cached.ParamsDict[name];
            }
            else
            {
                // This precedence preserves queued values and singleton distributions before invoking
                // stochastic samplers, so replay and degenerate ranges do not consume random draws.
                double validatedValue = 0.0;
                bool reuseValue = false;
                if (TryGetFixedParam(name, distribution, out var fixedValue))
                {
                    paramValue = fixedValue;
                }
                else if (distribution.Single())
                {
                    paramValue = Distribution.GetSingleValue(distribution);
                }
                else if (_relativeParams is not { Count: 0 }
                         && TryGetRelativeParam(name, distribution, out var relativeValue, out validatedValue))
                {
                    paramValue = relativeValue;
                    // Only repeat conversions that may run custom distribution or value code.
                    reuseValue = (paramValue is double && distribution.GetType() == typeof(FloatDistribution))
                        || (paramValue is long && distribution.GetType() == typeof(IntDistribution));
                }
                else
                {
                    var sampler = CurrentSampler;
                    if ((sampler.GetType() == typeof(RandomSampler) || sampler.GetType() == typeof(BruteForceSampler))
                        && !Study.Pruner.FiltersStudy)
                    {
                        // Random ignores the trial. Brute force reads only its number and
                        // parameters, which the shallow view would share with this record.
                        using (MonitorGate.Scope(sampler.SyncRoot))
                            paramValue = sampler.SampleIndependent(Study, cached, name, distribution);
                    }
                    else if (sampler.GetType() == typeof(GridSampler) && storage.GetType() == typeof(InMemoryStorage)
                        && !Study.Pruner.FiltersStudy)
                    {
                        // Grid needs only the current grid_id. Read it where the lazy
                        // view would, under the sampler monitor, without exposing the record.
                        using (MonitorGate.Scope(sampler.SyncRoot))
                        {
                            bool found = ((InMemoryStorage)storage).TryReadTrialSystemAttr(trialId, "grid_id", out var stamp);
                            paramValue = ((GridSampler)sampler).SampleGridValue(name, distribution, found, stamp);
                        }
                    }
                    else
                    {
                        var trial = GetLatestTrialUnderLock();
                        var study = PrunerHelpers.FilterStudy(Study, trial);
                        using (MonitorGate.Scope(sampler.SyncRoot))
                            paramValue = sampler.SampleIndependent(study, trial, name, distribution);
                    }
                }
                // `paramValue` is validated here (invalid value like NaN raises ValueError).
                double paramValueInInternalRepr = reuseValue ? validatedValue : distribution.ToInternalRepr(paramValue);
                if (storage.GetType() == typeof(InMemoryStorage)
                    && ((paramValue is double && distribution.GetType() == typeof(FloatDistribution))
                        || (paramValue is long l && distribution.GetType() == typeof(IntDistribution)
                            && (long)paramValueInInternalRepr == l)))
                {
                    // The storage would box the external value again, and this box already holds exactly it
                    // (2026-12-07 perf pass: one box per suggestion was a tenth of a random-sampled study's allocation),
                    // so the storage keeps this box, which the trial keeps too:
                    // - a boxed double under exactly FloatDistribution: its internal value is that double (PyFloat's
                    //   identity case) and the base ToExternalRepr, which the exact type does not override, boxes it back;
                    // - a boxed long under exactly IntDistribution whose internal double converts back to the same long:
                    //   IntDistribution.ToExternalRepr is that very conversion. A long the double cannot hold exactly
                    //   (beyond 2^53) converts to another value and takes the general path, as before.
                    // The exact storage type is required, since a subclass may override SetTrialParam and must see the
                    // call it overrides.
                    ((InMemoryStorage)storage).SetTrialParam(
                        trialId, name, paramValueInInternalRepr, distribution, paramValue);
                }
                else
                {
                    storage.SetTrialParam(trialId, name, paramValueInInternalRepr, distribution);
                }

                object? externalValue = paramValue is CategoricalChoice choice ? choice.Value : paramValue;
                if (!deferred || !cached.TryBufferParameter(name, externalValue, distribution))
                {
                    cached.DistributionsDict[name] = distribution;
                    cached.ParamsDict[name] = externalValue;
                }
                MirrorIntoThreadCache(TrialRecordGroups.Params, (name, distribution, externalValue), static (t, s) =>
                {
                    t.DistributionsDict[s.name] = s.distribution;
                    t.ParamsDict[s.name] = s.externalValue;
                });
            }
            return paramValue is CategoricalChoice c ? c.Value : paramValue;
        }
    }

    /// <summary>Python <c>Trial._is_fixed_param</c>.</summary>
    /// <param name="name">Parameter name; repeated suggestions refer to the same parameter.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="paramValue">The queued value, including a possible categorical null.</param>
    /// <returns>True when the queued fixed-parameter dictionary contains the name, including out-of-range values after warning.</returns>
    /// <exception cref="NumSharp.ValueError">The fixed value cannot be represented by the requested distribution.</exception>
    private bool TryGetFixedParam(string name, BaseDistribution distribution, out object? paramValue)
    {
        paramValue = null;
        if (_fixedParams is null || !_fixedParams.TryGetValue(name, out paramValue))
            return false;

        double paramValueInInternalRepr = distribution.ToInternalRepr(paramValue);

        bool contained = distribution.Contains(paramValueInInternalRepr);
        if (!contained)
        {
            OptunaWarnings.Warn(
                $"Fixed parameter {name} with value {PythonRepr.Str(paramValue)} is out of range " +
                $"for distribution {distribution}.");
        }
        return true;
    }

    /// <summary>Python <c>Trial._is_relative_param</c>.</summary>
    /// <param name="name">Parameter name; repeated suggestions refer to the same parameter.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="paramValue">The proposed value, used only if it is in range.</param>
    /// <param name="internalValue">The internal representation used for the range check.</param>
    /// <returns>True when relative sampling supplied an in-range value for this parameter.</returns>
    /// <exception cref="NumSharp.ValueError">The sampler supplied a name outside its relative search space, distributions disagree, or the value cannot be represented.</exception>
    /// <exception cref="System.Exception">Lazy relative sampling or its storage access fails.</exception>
    private bool TryGetRelativeParam(string name, BaseDistribution distribution, out object? paramValue, out double internalValue)
    {
        internalValue = 0.0;
        // Suggest already holds the trial monitor.
        if (!(_relativeParams ?? GetRelativeParamsUnderLock()).TryGetValue(name, out paramValue))
            return false;

        System.Diagnostics.Debug.Assert(_relativeSearchSpace is not null);

        if (!_relativeSearchSpace!.TryGetValue(name, out var relativeDistribution))
            throw new ValueError(
                $"The parameter {name} was sampled by `sample_relative` method " +
                "but it is not contained in the relative search space.");

        Distribution.CheckDistributionCompatibility(relativeDistribution, distribution);

        internalValue = distribution.ToInternalRepr(paramValue);
        return distribution.Contains(internalValue);
    }

    /// <summary>Python <c>Trial._check_distribution</c>.</summary>
    /// <param name="name">Parameter name; repeated suggestions refer to the same parameter.</param>
    /// <param name="distribution">Distribution defining the parameter representation and allowed values.</param>
    /// <param name="oldDistribution">The distribution recorded by the first suggestion.</param>
    private static void CheckDistribution(string name, BaseDistribution distribution, BaseDistribution oldDistribution)
    {
        if (!oldDistribution.Equals(distribution))
        {
            OptunaWarnings.Warn(
                $"Inconsistent parameter values for distribution with name \"{name}\"! " +
                "This might be a configuration mistake. " +
                "Optuna allows to call the same distribution with the same " +
                "name more than once in a trial. " +
                "When the parameter values are inconsistent optuna only " +
                "uses the values of the first call and ignores all following. " +
                $"Using these values: {PythonRepr.DictRepr(oldDistribution.AsDict())}",
                WarningCategory.RuntimeWarning);
        }
    }

    /// <summary>Python <c>Trial._get_latest_trial</c>.</summary>
    /// <returns>A shallow view of the local trial with system attributes loaded from storage on first access.</returns>
    /// <remarks>
    ///     The view shares this trial's dictionaries, as Python's <c>copy.copy</c> does. Read it while holding this
    ///     trial's monitor (every caller here does), or a concurrent report or suggestion may change it under you.
    /// </remarks>
    internal FrozenTrial GetLatestTrial()
    {
        using (MonitorGate.Scope(_syncRoot))
            return GetLatestTrialUnderLock();
    }

    /// <summary>Builds a view of the cached trial while the caller holds the trial monitor.</summary>
    /// <returns>A shallow copy with a lazy loader that fetches current system attributes from storage.</returns>
    private FrozenTrial GetLatestTrialUnderLock()
    {
        var latestTrial = _cachedFrozenTrial.ShallowCopy();
        // The loader reads storage afresh on every invocation, so all views can share one delegate.
        latestTrial.SetLazySystemAttrs(_systemAttrsLoader ??= LoadSystemAttrs);
        return latestTrial;
    }

    /// <summary>
    ///     The system attributes of this trial as the storage holds them now: the storage's own dictionary when it is an
    ///     <see cref="OrderedDict{TKey, TValue}" />, otherwise a copy in one; the lazy loader of <see cref="GetLatestTrial" />'s views.
    /// </summary>
    /// <returns>The trial's current system attributes.</returns>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    private OrderedDict<string, object?> LoadSystemAttrs()
        => Storage.GetTrialSystemAttrs(TrialId) is OrderedDict<string, object?> d
            ? d
            : new OrderedDict<string, object?>(Storage.GetTrialSystemAttrs(TrialId));

    /// <summary>Return parameters to be optimized.</summary>
    public override IReadOnlyDictionary<string, object?> Params
    {
        get
        {
            using (MonitorGate.Scope(_syncRoot))
                return FrozenTrial.DeepCopyAttrs(_cachedFrozenTrial.ParamsDict);
        }
    }

    /// <summary>Return distributions of parameters to be optimized.</summary>
    public override IReadOnlyDictionary<string, BaseDistribution> Distributions
    {
        get
        {
            using (MonitorGate.Scope(_syncRoot))
                return _cachedFrozenTrial.DistributionsDict.ShallowClone();
        }
    }

    /// <summary>Return user attributes.</summary>
    public override IReadOnlyDictionary<string, object?> UserAttrs
    {
        get
        {
            using (MonitorGate.Scope(_syncRoot))
                return FrozenTrial.DeepCopyAttrs(_cachedFrozenTrial.UserAttrsDict);
        }
    }

    // Trial.system_attrs (deprecated 3.1.0) was removed in Optuna 5.0.0 (#6834); FrozenTrial and
    // FixedTrial keep theirs. A live trial's system attributes are optuna-internal storage state:
    // read them with Storage.GetTrialSystemAttrs(TrialId), or through GetLatestTrial().

    /// <summary>Return start datetime.</summary>
    public override DateTime? DatetimeStart => _cachedFrozenTrial.DatetimeStart;

    /// <summary>Return trial's number which is consecutive and unique in a study.</summary>
    public override int Number => _cachedFrozenTrial.Number;

    /// <summary>Gets the mutable local trial cache used by the active trial facade.</summary>
    internal FrozenTrial CachedFrozenTrial => _cachedFrozenTrial;

    /// <summary>
    ///     Returns constraint values. The trial is considered feasible when all constraint values
    ///     are zero or less.
    /// </summary>
    public override OrderedDict<string, double> Constraints
    {
        get
        {
            var systemAttrs = Storage.GetTrialSystemAttrs(TrialId);
            return ConstrainedOptimization.GetConstraintsFromSystemAttrs(systemAttrs);
        }
    }

    /// <summary>
    ///     Set a constraint value for the trial. The trial is considered feasible when all
    ///     constraint values are zero or less.
    /// </summary>
    /// <param name="key">Constraint name; later writes of the same name are ignored with a warning.</param>
    /// <param name="value">Constraint value; zero or negative is feasible and NaN is forbidden.</param>
    /// <exception cref="NumSharp.ValueError">The constraint value is NaN.</exception>
    /// <exception cref="OptunaSharp.UpdateFinishedTrialError">The storage record is already finished.</exception>
    /// <exception cref="NumSharp.KeyError">The trial was removed from storage.</exception>
    /// <exception cref="System.Exception">A configured storage or sampler implementation fails; its exception propagates.</exception>
    public override void SetConstraint(string key, double value)
    {
        if (double.IsNaN(value))
            throw new ValueError($"Attempted to set a constraint for {PythonRepr.StringRepr(key)}, but NaN is not allowed.");

        string constraintKey = $"{ConstrainedOptimization.ConstraintsKey}:{key}";

        // First-set-wins, like Report: the existence check and the write must not interleave with another thread's.
        using (MonitorGate.Scope(_syncRoot))
        {
            var systemAttrs = Storage.GetTrialSystemAttrs(TrialId);
            if (systemAttrs.ContainsKey(constraintKey))
            {
                // Do nothing if already set.
                OptunaWarnings.Warn(
                    $"The constraint value is ignored because this constraint `key={PythonRepr.Repr(key)}` is already set.");
                return;
            }

            Storage.SetTrialSystemAttr(TrialId, constraintKey, value);
            _cachedFrozenTrial.SystemAttrsDict[constraintKey] = value;
            MirrorIntoThreadCache(
                TrialRecordGroups.SystemAttrs,
                (constraintKey, value),
                static (t, s) => t.SystemAttrsDict[s.constraintKey] = s.value);
        }
    }

    /// <summary>
    ///     Makes the current thread's study trial cache show this trial's latest write whenever Python's cache would,
    ///     because it holds the very object Python's <c>Trial</c> mutates. Called after every write that Python also
    ///     applies to <c>_cached_frozen_trial</c>: suggestions, reports, user attributes and constraints.
    /// </summary>
    /// <remarks>
    ///     <para>Python: <c>Study._thread_local.cached_all_trials</c> (reset by every <c>ask</c> and <c>tell</c>) holds
    ///     the storage's objects as of its fetch. <c>Trial</c> mutates the dictionaries of the object the storage held
    ///     when the trial was created, while the storage replaces the record copy-on-write. That copy is shallow: a
    ///     write gives a fresh dictionary only to the group it writes (<see cref="TrialRecordGroups" />), and every
    ///     other dictionary stays shared with the trial's object. So a cached version of the record shows the trial's
    ///     later writes to a group exactly when no write to that group came between the trial's creation and the
    ///     fetch. <c>QMCSampler.infer_relative_search_space</c> reads RUNNING trials' distributions from that cache:
    ///     in a batch of asks, trial 1's first suggestion sees trial 0's parameter and takes Sobol point 0 (QA-31),
    ///     even when every trial of the batch set a user attribute or reported a value first (QA-105).</para>
    ///     <para>Which groups a cached version shares is read from write counts. The in-memory and journal storages
    ///     count every write per group on the version it lands in, and this trial read the counts at creation
    ///     (<see cref="FrozenTrial.WriteCounts" />). The in-memory storage writes a record nobody holds in place
    ///     rather than copying it, so neither the object's identity nor its dictionaries' identities tell a
    ///     written group from an unwritten one; the counts do. Other storages keep the earlier rule: only the very
    ///     object read at creation, unwritten since, is mirrored into, and it shares every group. A storage that hands
    ///     out copies never matches.</para>
    ///     <para>Thread-safety: no storage record is ever mutated (that was the data race the detached
    ///     <c>_cachedFrozenTrial</c> fixed); a record handed out to a cache is never written again, so its counts are
    ///     stable. The cache list belongs to the calling thread alone (<c>GetAllTrials</c> returns a fresh list), so
    ///     the first write to a shared group puts a private copy in place of the storage record: the record's
    ///     dictionaries for the groups it does not share, this trial's for those it does. Later writes to the shared
    ///     groups mutate that copy, as Python mutates its shared dictionaries. Caches of other threads are not
    ///     touched: in Python their view depends on fetch timing, which no test can pin. Only the slot of this
    ///     trial's number is examined, since <c>GetAllTrials</c> lists trials in number order.</para>
    ///     <para>The state-passing form (2026-12-07 perf pass): every suggestion used to allocate a closure and a delegate
    ///     here even though the cache almost never holds this trial; static lambdas over a value tuple allocate
    ///     nothing.</para>
    /// </remarks>
    /// <typeparam name="TState">The write's arguments, usually a value tuple, so the call sites pass static lambdas.</typeparam>
    /// <param name="group">The dictionary group the write changed; it is mirrored only where the cached record shares it.</param>
    /// <param name="state">The write's arguments, handed to <paramref name="apply" />.</param>
    /// <param name="apply">The write just applied to <see cref="_cachedFrozenTrial" />, re-applied to the private copy.</param>
    private void MirrorIntoThreadCache<TState>(TrialRecordGroups group, TState state, Action<FrozenTrial, TState> apply)
    {
        var cache = Study.ThreadLocal.CachedAllTrials;
        int number = _cachedFrozenTrial.Number;
        if (cache is null || number < 0 || number >= cache.Count)
            return;
        FrozenTrial cached = cache[number];

        // This trial's own copy, placed by an earlier write in this cache's lifetime: it takes the writes to the groups it
        // shares and keeps its own dictionaries for the rest.
        if (ReferenceEquals(cached, _mirrorCopy))
        {
            if ((_mirrorShares & group) != 0)
                apply(cached, state);
            return;
        }

        TrialRecordGroups shares;
        if (_storageSharesRecords && cached.TrialId == TrialId)
        {
            // A version of this trial's record (the creation-time object or a later copy): it shares each group nobody
            // has written since this trial read the counts. A version taken after a user attribute or a report still
            // shares the parameters, which is what QMC's RUNNING union reads (QA-105).
            shares = cached.WriteCounts.SharedWith(_creationWriteCounts);
        }
        else if (ReferenceEquals(cached, _cacheAlias) && cached.StorageWriteVersion == _cacheAliasWriteVersion)
        {
            // Any other storage that handed out the object this trial was created from, unwritten since: Python's Trial
            // mutates that object itself, so every group is shared (the rule before QA-105, unchanged for them).
            shares = TrialRecordGroups.All;
        }
        else
        {
            return;
        }

        if ((shares & group) == 0)
            return;

        // Clone each group once from its final source. Shared groups already
        // carry this write and every earlier one in the trial's private record.
        FrozenTrial copy = DetachedCopy(cached, _cachedFrozenTrial, shares);
        if (cache is InMemoryStorage.SamplerHistory snapshot)
            snapshot.MirrorRunning(copy);
        else
            ((List<FrozenTrial>)cache)[number] = copy;
        _mirrorCopy = copy;
        _mirrorShares = shares;
    }
}
