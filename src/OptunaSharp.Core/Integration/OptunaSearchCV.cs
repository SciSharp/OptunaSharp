using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Terminator;

namespace OptunaSharp.Integration;

/// <summary>
///     Hyperparameter search with cross-validation. A .NET port of
///     <c>optuna_integration.sklearn.OptunaSearchCV</c> — the Optuna-driven, scikit-learn-<c>GridSearchCV</c>-style
///     meta-estimator, here driven over the <see cref="ICrossValidationEstimator" /> seam.
///
///     <para>
///     Each trial samples one value per entry of <see cref="ParamDistributions" /> from the study's
///     sampler, cross-validates the estimator configured with those values, records the per-fold / mean /
///     std scores as trial user attributes, reports the cross-validation scores for the terminator, and
///     <b>maximizes</b> the mean validation score — matching the Python <c>_Objective</c>. Following the
///     scikit-learn convention, the direction of optimization is always <c>maximize</c>; for a minimization
///     problem, negate your metric.
///     </para>
///
///     <para>
///     The genuinely portable essence — the Optuna search, the attribute bookkeeping, the terminator
///     reporting, and the refit-timing surface — is reproduced faithfully and is Optuna-behavior-exact.
///     How byte-exact the <b>end-to-end</b> result is against Python then depends on the estimator seam:
///     with the <b>native scikit-learn backend</b> (<c>OptunaSharp.Integration.Sklearn.SklearnEstimator</c>
///     — a byte-exact port of <c>RandomForestRegressor</c> + <c>KFold</c> + <c>cross_validate</c> + the
///     <c>r2</c> scorer) the whole search matches <c>optuna_integration.OptunaSearchCV</c> byte-for-byte;
///     with the <b>ML.NET backend</b> (<c>OptunaSharp.Integration.MLNetEstimator</c>) it is an adapter
///     (validated by usage, not bit-parity, since ML.NET is not scikit-learn). Concerns that are
///     scikit-learn-estimator specifics live on the estimator seam: the fold strategy (<c>cv</c> — KFold vs.
///     StratifiedKFold) and the per-fold error policy (<c>error_score</c>) are configured there. The
///     <c>partial_fit</c>-based pruning path (<c>enable_pruning</c> / <c>max_iter</c>) and <c>subsample</c>
///     from the Python class are <b>not</b> ported in this first cut; prune an iterative estimator with
///     <see cref="PruningCallback" /> inside its own training loop instead.
///     </para>
///
///     <para>
///     Prediction is done through the refit estimator: after <see cref="Fit" /> with <c>refit = true</c>,
///     downcast <see cref="Estimator" /> to the concrete backend
///     (<c>OptunaSharp.Integration.Sklearn.SklearnEstimator</c> or
///     <c>OptunaSharp.Integration.MLNetEstimator</c>) and call its <c>Predict</c> / <c>Transform</c> /
///     <c>Score</c>.
///     </para>
/// </summary>
/// <seealso href="https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.OptunaSearchCV.html" />
public class OptunaSearchCV
{
    private static readonly Logger Log = OptunaLogging.GetLogger("optuna_integration.sklearn");

    // The latest failure of a fold, for the error of a search in which nothing worked; trials may run on several threads.
    private volatile Exception? _lastFoldError;

    private readonly ICrossValidationEstimator _estimator;
    private readonly IReadOnlyDictionary<string, BaseDistribution> _paramDistributions;
    private readonly int? _nTrials;
    private readonly double? _timeout;
    private readonly int _nJobs;
    private readonly int? _randomState;
    private readonly bool _refit;
    private readonly bool _returnTrainScore;
    private readonly Study? _study;
    private readonly int _verbose;
    private readonly IEnumerable<Action<Study, FrozenTrial>>? _callbacks;
    private readonly Type[]? _catch;

    private bool _isFitted;

    /// <param name="estimator">
    ///     The estimator + cross-validation + scorer bundle to search over (e.g.
    ///     <c>OptunaSharp.Integration.Sklearn.SklearnEstimator</c> for byte-exact parity, or
    ///     <c>OptunaSharp.Integration.MLNetEstimator</c> for the ML.NET adapter).
    /// </param>
    /// <param name="paramDistributions">
    ///     Optuna parameter name → <see cref="BaseDistribution" /> to sample that parameter from.
    /// </param>
    /// <param name="nTrials">
    ///     Number of trials. If <c>null</c>, there is no limitation on the number of trials (bounded then
    ///     only by <paramref name="timeout" />). Defaults to <c>10</c>.
    /// </param>
    /// <param name="timeout">
    ///     Time limit in seconds for the search. If <c>null</c>, the search runs without a time limit.
    /// </param>
    /// <param name="nJobs">
    ///     Number of parallel jobs. <c>null</c> and <c>0</c> mean <c>1</c> (optuna-integration's
    ///     <c>n_jobs if n_jobs else 1</c>: 0 is falsy); <c>-1</c> means the CPU count.
    /// </param>
    /// <param name="randomState">
    ///     Seed for the pseudo-random number generator used to derive the default sampler's seed. If
    ///     <c>null</c>, an unseeded generator is used.
    /// </param>
    /// <param name="refit">
    ///     If <c>true</c>, refit the estimator with the best found hyperparameters (making prediction
    ///     available through <see cref="Estimator" />) and set <see cref="RefitTimeSeconds" />.
    /// </param>
    /// <param name="returnTrainScore">If <c>true</c>, training scores are also computed and stored.</param>
    /// <param name="study">
    ///     The study for the optimization task. If <c>null</c>, a new <c>maximize</c> study with a
    ///     <see cref="TPESampler" /> is created. If provided, its direction must be <c>maximize</c>.
    /// </param>
    /// <param name="verbose">Verbosity level. Reserved (accepted for API recognizability).</param>
    /// <param name="callbacks">
    ///     Callbacks invoked at the end of each trial, receiving the <see cref="Study" /> and the resulting
    ///     <see cref="FrozenTrial" />.
    /// </param>
    /// <param name="catch">
    ///     Exception types for which the study keeps running when a trial raises them. Default (empty) means
    ///     the study stops for any exception except <see cref="TrialPruned" />.
    /// </param>
    /// <summary>Configures a cross-validation hyperparameter search over the supplied estimator and parameter distributions.</summary>
    /// <exception cref="System.ArgumentNullException">The estimator or parameter-distribution mapping is null.</exception>
    public OptunaSearchCV(
        ICrossValidationEstimator estimator,
        IReadOnlyDictionary<string, BaseDistribution> paramDistributions,
        int? nTrials = 10,
        double? timeout = null,
        int? nJobs = null,
        int? randomState = null,
        bool refit = true,
        bool returnTrainScore = false,
        Study? study = null,
        int verbose = 0,
        IEnumerable<Action<Study, FrozenTrial>>? callbacks = null,
        Type[]? @catch = null)
    {
        _estimator = estimator ?? throw new ArgumentNullException(nameof(estimator));
        _paramDistributions = paramDistributions ?? throw new ArgumentNullException(nameof(paramDistributions));
        _nTrials = nTrials;
        _timeout = timeout;
        // optuna-integration stores `n_jobs if n_jobs else 1`, so 0 (falsy) runs sequentially like None; mapping only
        // null let 0 reach Study.Optimize, which refuses it ("max_workers must be greater than 0", QA-81).
        _nJobs = nJobs is null or 0 ? 1 : nJobs.Value;
        _randomState = randomState;
        _refit = refit;
        _returnTrainScore = returnTrainScore;
        _study = study;
        _verbose = verbose;
        _callbacks = callbacks;
        _catch = @catch;
    }

    /// <summary>The parameter-name → distribution map searched over.</summary>
    public IReadOnlyDictionary<string, BaseDistribution> ParamDistributions => _paramDistributions;

    /// <summary>The estimator being searched. After a refit, downcast to the concrete backend to predict.</summary>
    public ICrossValidationEstimator Estimator => _estimator;

    /// <summary>The actual study driving the search. Available after <see cref="Fit" />.</summary>
    public Study Study { get; private set; } = null!;

    /// <summary>Number of cross-validation splits. Available after <see cref="Fit" />.</summary>
    public int NSplits { get; private set; }

    /// <summary>Time for refitting the best estimator, in seconds. Set only when <c>refit = true</c>.</summary>
    public double RefitTimeSeconds { get; private set; }

    /// <summary>Parameters of the best trial in the study.</summary>
    public IReadOnlyDictionary<string, object?> BestParams
    {
        get { CheckIsFitted(); return Study.BestParams; }
    }

    /// <summary>Mean cross-validated score of the best estimator (scikit-learn's <c>best_score_</c>).</summary>
    public double BestScore
    {
        get { CheckIsFitted(); return Study.BestValue; }
    }

    /// <summary>Best trial in the study.</summary>
    public FrozenTrial BestTrial
    {
        get { CheckIsFitted(); return Study.BestTrial; }
    }

    /// <summary>Trial number corresponding to the best parameter setting (scikit-learn's <c>best_index_</c>).</summary>
    public int BestIndex => BestTrial.Number;

    /// <summary>All trials in the study.</summary>
    public IReadOnlyList<FrozenTrial> Trials
    {
        get { CheckIsFitted(); return Study.Trials; }
    }

    /// <summary>The actual number of trials run.</summary>
    public int NTrials => Trials.Count;

    /// <summary>User attributes of the study.</summary>
    public IReadOnlyDictionary<string, object?> UserAttrs
    {
        get { CheckIsFitted(); return Study.UserAttrs; }
    }

    /// <summary>
    ///     A dictionary mapping a metric name to the list of its cross-validation results across all trials
    ///     (scikit-learn's <c>cv_results_</c>). The keys are taken from the first trial's user attributes.
    /// </summary>
    public IReadOnlyDictionary<string, IReadOnlyList<object?>> CvResults
    {
        get
        {
            var perTrial = Trials.Select(t => t.UserAttrs).ToList();
            var result = new OrderedDict<string, IReadOnlyList<object?>>();
            if (perTrial.Count == 0)
                return result;

            foreach (var key in perTrial[0].Keys)
            {
                var column = new List<object?>(perTrial.Count);
                foreach (var attrs in perTrial)
                    column.Add(attrs.TryGetValue(key, out var v) ? v : null);
                result[key] = column;
            }

            return result;
        }
    }

    /// <summary>
    ///     Run fit with all sets of parameters: create (or use) the study, optimize the objective, and
    ///     optionally refit the best estimator.
    /// </summary>
    /// <returns>This instance.</returns>
    /// <remarks>Estimator fitting, scoring, callbacks, and the optional final refit can propagate their own exceptions. Numeric error-score handling applies to cross-validation failures and does not suppress a final-refit failure.</remarks>
    public OptunaSearchCV Fit()
    {
        CheckParams();

        // check_random_state(random_state).randint(0, np.iinfo("int32").max) — derive the sampler seed.
        var randomState = new LazyRandomState(_randomState);

        NSplits = _estimator.GetNumSplits();

        if (_study is null)
        {
            int seed = (int)randomState.Rng.randint(0, 2147483647);
            var sampler = new TPESampler(seed: seed);
            Study = Optuna.CreateStudy(direction: StudyDirection.Maximize, sampler: sampler);
        }
        else
        {
            Study = _study;
        }

        Study.Optimize(
            Objective,
            nTrials: _nTrials,
            timeout: _timeout,
            nJobs: _nJobs,
            @catch: _catch,
            callbacks: _callbacks);

        // _check_is_fitted checks study_/n_splits_ (always) and best_estimator_/refit_time_ (when refit).
        _isFitted = true;

        if (_refit)
            Refit();

        return this;
    }

    // Port of _Objective.__call__ (the non-pruning path). Returns the mean test score to maximize.
    /// <summary>Returns the mean validation score of the sampled parameter configuration.</summary>
    /// <param name="trial">The running search trial that receives sampled estimator parameters and cross-validation statistics.</param>
    /// <returns>The mean validation score of the sampled parameter configuration.</returns>
    private double Objective(Trial trial)
    {
        var parameters = new Dictionary<string, object?>();
        foreach (var (name, distribution) in _paramDistributions)
            parameters[name] = trial.Suggest(name, distribution);

        var folds = _estimator.CrossValidate(parameters, _returnTrainScore);
        TellAboutFailures(trial, folds);

        int n = folds.Count;
        var testScore = new double[n];
        var fitTime = new double[n];
        var scoreTime = new double[n];
        double[]? trainScore = _returnTrainScore ? new double[n] : null;

        for (int i = 0; i < n; i++)
        {
            testScore[i] = folds[i].TestScore;
            fitTime[i] = folds[i].FitTimeSeconds;
            scoreTime[i] = folds[i].ScoreTimeSeconds;
            if (trainScore is not null)
                trainScore[i] = folds[i].TrainScore ?? double.NaN;
        }

        StoreScores(trial, testScore, fitTime, scoreTime, trainScore);

        try
        {
            TerminatorFunctions.ReportCrossValidationScores(trial, testScore);
        }
        catch (ValueError e)
        {
            OptunaWarnings.Warn(
                $"Failed to report cross validation scores for TerminatorCallback, with error: {e.Message}");
        }

        return NanMean(testScore);
    }

    /// <summary>
    ///     Logs which folds of a trial could not be fitted or scored, and why, as scikit-learn does with its
    ///     <c>FitFailedWarning</c>. Without it a mistake in the pipeline shows up as "The value nan is not acceptable" alone.
    /// </summary>
    /// <param name="trial">The trial.</param>
    /// <param name="folds">The backend's results.</param>
    private void TellAboutFailures(Trial trial, IReadOnlyList<CrossValidationFoldResult> folds)
    {
        var failed = folds.Where(fold => fold.Error is not null).ToList();
        if (failed.Count == 0)
            return;

        _lastFoldError = failed[0].Error;
        // Most often every fold fails for one reason, so each reason is written once, with the number of folds.
        string reasons = string.Join("; ", failed
            .GroupBy(fold => $"{fold.Error!.GetType().Name}: {fold.Error.Message}")
            .Select(g => string.Create(CultureInfo.InvariantCulture, $"{g.Count()} x {g.Key}")));
        Log.Warning(string.Create(CultureInfo.InvariantCulture,
            $"Trial {trial.Number}: {failed.Count} of {folds.Count} folds failed and count as {PythonRepr.Str(failed[0].TestScore)}. {reasons}"),
            _lastFoldError);
    }

    // Port of _Objective._store_scores. Attribute order follows scikit-learn's cross_validate result dict
    // (fit_time, score_time, test_score[, train_score]) so cv_results_ column order is recognizable.
    /// <summary>Persists per-fold scores, timings, and their aggregate statistics as trial user attributes.</summary>
    /// <param name="trial">The trial whose recorded state and values are used.</param>
    /// <param name="testScore">The validation score returned by each cross-validation fold.</param>
    /// <param name="fitTime">The elapsed fit time in seconds for each fold.</param>
    /// <param name="scoreTime">The elapsed scoring time in seconds for each fold.</param>
    /// <param name="trainScore">The optional training score for each fold.</param>
    private void StoreScores(
        Trial trial, double[] testScore, double[] fitTime, double[] scoreTime, double[]? trainScore)
    {
        trial.SetUserAttr("mean_fit_time", NanMean(fitTime));
        trial.SetUserAttr("std_fit_time", NanStd(fitTime));

        trial.SetUserAttr("mean_score_time", NanMean(scoreTime));
        trial.SetUserAttr("std_score_time", NanStd(scoreTime));

        for (int i = 0; i < testScore.Length; i++)
            trial.SetUserAttr(string.Create(CultureInfo.InvariantCulture, $"split{i}_test_score"), testScore[i]);
        trial.SetUserAttr("mean_test_score", NanMean(testScore));
        trial.SetUserAttr("std_test_score", NanStd(testScore));

        if (trainScore is not null)
        {
            for (int i = 0; i < trainScore.Length; i++)
                trial.SetUserAttr(string.Create(CultureInfo.InvariantCulture, $"split{i}_train_score"), trainScore[i]);
            trial.SetUserAttr("mean_train_score", NanMean(trainScore));
            trial.SetUserAttr("std_train_score", NanStd(trainScore));
        }
    }

    /// <summary>Fits the estimator on all training data with the search's best parameters and records elapsed refit time.</summary>
    /// <exception cref="NumSharp.ValueError">
    ///     No trial completed. When folds failed, the message and the inner exception say why the last one did.
    /// </exception>
    private void Refit()
    {
        var stopwatch = Stopwatch.StartNew();
        IReadOnlyDictionary<string, object?> best;
        try
        {
            best = Study.BestParams;
        }
        catch (ValueError e) when (_lastFoldError is { } reason)
        {
            // "No trials are completed yet." alone sends the user to the search space, and the mistake is in the pipeline.
            throw new ValueError($"{e.Message} The last fold that failed: {reason.GetType().Name}: {reason.Message}", reason);
        }
        _estimator.Refit(best);
        RefitTimeSeconds = stopwatch.Elapsed.TotalSeconds;
    }

    // Port of _check_params (the parts that survive the adapter): only the study-direction guard remains.
    /// <summary>Validates the estimator, search-space distributions, and supported cross-validation search options.</summary>
    /// <exception cref="NumSharp.ValueError">The supplied study does not maximize its objective.</exception>
    private void CheckParams()
    {
        if (_study is not null && _study.Direction != StudyDirection.Maximize)
            throw new ValueError("direction of study must be 'maximize'.");
    }

    /// <summary>Rejects access to fitted-search properties before a study has been created by Fit.</summary>
    /// <exception cref="System.InvalidOperationException">Fit has not initialized the fitted study.</exception>
    private void CheckIsFitted()
    {
        if (!_isFitted)
            throw new InvalidOperationException(
                "This OptunaSearchCV instance is not fitted yet. Call Fit before using this estimator.");
    }

    // np.nanmean with numpy's default ddof=0 semantics; NaN entries are ignored, all-NaN -> NaN.
    /// <summary>Returns the arithmetic mean of non-NaN scores, or NaN when none remain.</summary>
    /// <param name="values">The ordered values to aggregate or format.</param>
    /// <returns>The arithmetic mean of non-NaN scores, or NaN when none remain.</returns>
    private static double NanMean(double[] values)
    {
        double sum = 0.0;
        int count = 0;
        foreach (var v in values)
            if (!double.IsNaN(v))
            {
                sum += v;
                count++;
            }

        return count == 0 ? double.NaN : sum / count;
    }

    // np.nanstd (population std, ddof=0), NaN-ignoring.
    /// <summary>Returns the population standard deviation of non-NaN scores, or NaN when none remain.</summary>
    /// <param name="values">The ordered values to aggregate or format.</param>
    /// <returns>The population standard deviation of non-NaN scores, or NaN when none remain.</returns>
    private static double NanStd(double[] values)
    {
        double mean = NanMean(values);
        if (double.IsNaN(mean))
            return double.NaN;

        double sumSquares = 0.0;
        int count = 0;
        foreach (var v in values)
            if (!double.IsNaN(v))
            {
                double delta = v - mean;
                sumSquares += delta * delta;
                count++;
            }

        return count == 0 ? double.NaN : Math.Sqrt(sumSquares / count);
    }
}
