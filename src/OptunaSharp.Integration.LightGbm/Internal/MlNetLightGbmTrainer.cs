using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.LightGbm;
using NumSharp;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Integration.LightGbm;

/// <summary>
///     The default <see cref="ILightGbmTrainer" /> — the <b>adapter</b> half of the LightGBM Tuner. It
///     maps the tuner's native-LightGBM parameter dict onto ML.NET's LightGBM trainer options, trains a
///     <b>regression</b>, <b>binary-classification</b>, <b>multiclass-classification</b>, or <b>ranking</b>
///     booster (chosen from the LightGBM <c>objective</c> parameter), and evaluates the requested metric on
///     the validation set(s). This is the only non-faithful part of the port: ML.NET's LightGBM is not
///     Python's, so there is no bit-parity here (Phase 6 is an adapter phase — the stepwise <i>search</i> is
///     the faithful part). The <c>ndcg</c>/<c>map</c> ranking metrics and the multiclass log-loss are
///     computed here (ML.NET's evaluators do not expose exactly the <c>{metric}@k</c> keys the tuner reads),
///     so their values are standard textbook definitions rather than LightGBM's byte-for-byte.
///
///     <para>Parameters: every option that ML.NET offers is applied, under any of LightGBM's names for it, and an option
///     that is not given has <b>LightGBM's</b> default, not ML.NET's own (which differ: a learning rate of 0.2 instead of
///     0.1, for example). A parameter that ML.NET has no option for, such as <c>monotone_constraints</c>, has no effect; it
///     is named in a warning, once per trainer, because the tuner would otherwise return it among the best parameters as if
///     it had been used.</para>
///
///     <para>Determinism: the LightGBM <c>seed</c> parameter seeds LightGBM and ML.NET's choice of the rows that make the
///     bins, and the trainer runs single-threaded (unless overridden), so the same data and parameters give the same model.
///     Without a <c>seed</c> that holds too, as it does in LightGBM, whose default seeds are constants.</para>
///
///     <para>Also implements <see cref="ILightGbmBoosterStore" /> — the persistence behind the tuner's
///     <c>model_dir</c> feature: it saves each booster with <c>MLContext.Model.Save</c> and a small JSON
///     sidecar (the validation scores + boosting rounds), and reloads it for a resumed / distributed
///     <c>GetBestBooster</c>.</para>
///
///     <para><b>Degenerate-stump handling:</b> ML.NET's tree-parameter builder throws on <i>single-leaf</i>
///     trees, which LightGBM legitimately produces when a boosting round finds no useful split (strong
///     <c>lambda_l1</c>/<c>lambda_l2</c>, low signal, or a large <c>min_child_samples</c> — the tuner
///     sweeps all of these). Such a stump is a valid constant predictor, so this trainer catches that crash
///     and scores the fit as a constant predictor (see <c>TryFit</c>), keeping the tuner running exactly as
///     it would with real LightGBM; the resulting <see cref="Booster.Model" /> is <c>null</c> for that
///     trial. This is most common for ranking on small data.</para>
/// </summary>
public sealed class MlNetLightGbmTrainer : ILightGbmTrainer, ILightGbmBoosterStore
{
    private const string LabelCol = "Label";
    private const string FeatureCol = "Features";
    private const string GroupCol = "GroupId";

    // On-disk layout for `model_dir` persistence (Python pickles one `{n}.pkl`; the ML.NET model is a zip
    // and the scores/rounds ride alongside in a JSON sidecar — a documented format divergence).
    private const string ModelExt = ".model.zip";
    private const string MetaExt = ".meta.json";
    private const string CvMetaExt = ".cv.json";

    // The logger of optuna-integration's tuner, so that one level setting covers the search and the training behind it.
    private static readonly Logger Log = OptunaLogging.GetLogger("optuna_integration.lightgbm");

    // The seed when none is given. Native LightGBM then uses constant seeds, so a fit repeats itself; ML.NET would draw one at
    // random for every fit. LightGBM's own constants cannot be passed through ML.NET, which always sets `seed`, so the value
    // itself is arbitrary: what counts is that it is always the same.
    private const int DefaultSeed = 0;

    // ML.NET says in its log how many rounds an early-stopped fit keeps, and nowhere else.
    private static readonly Regex KeptRounds =
        new(@"Met early stopping, best iteration: (\d+)", RegexOptions.CultureInvariant);

    // What this trainer has already warned about. A tuner fits some 70 models with the same parameters, and one line says it.
    private readonly ConcurrentDictionary<string, bool> _told = new();

    /// <summary>The four task types the default backend maps LightGBM <c>objective</c> values onto.</summary>
    private enum LgbmTask
    {
        /// <summary>Fits a continuous response using the regression trainer.</summary>
        Regression,
        /// <summary>Fits a two-class target using the binary classifier.</summary>
        Binary,
        /// <summary>Fits a keyed multiclass target using the multiclass classifier.</summary>
        Multiclass,
        /// <summary>Fits query-group relevance using the ranking trainer.</summary>
        Ranking,
    }

    private readonly struct FitResult
    {
        /// <summary>Retains a fitted transformer together with the task and multiclass label count needed for scoring.</summary>
        /// <param name="model">The fitted model object, or null when no representable model is retained.</param>
        /// <param name="task">The resolved regression, classification, or ranking trainer family.</param>
        /// <param name="numClass">The multiclass label count, inferred from labels and bounded below by the configured count.</param>
        /// <param name="rounds">The boosting rounds in the model: fewer than requested when early stopping ended the fit.</param>
        public FitResult(ITransformer? model, LgbmTask task, int numClass, int rounds)
        {
            Model = model;
            Task = task;
            NumClass = numClass;
            Rounds = rounds;
        }

        /// <summary>The trained model, or <c>null</c> for a degenerate stump ML.NET could not represent.</summary>
        public ITransformer? Model { get; }
        /// <summary>The resolved ML.NET task family used to fit and score this model.</summary>
        public LgbmTask Task { get; }
        /// <summary>The number of classes represented by a multiclass model.</summary>
        public int NumClass { get; }   // multiclass only
        /// <summary>The boosting rounds in the model: the requested number unless early stopping kept fewer.</summary>
        public int Rounds { get; }
    }

    /// <inheritdoc />
    /// <remarks>
    ///     With <c>early_stopping_round</c>, the fit stops once the metric has not improved on the <b>last</b> validation set
    ///     for that many rounds, the set and the metric that the tuner optimizes, and the model keeps the rounds up to the best
    ///     one. A fit that reaches its last round before that keeps all its rounds, where LightGBM goes back to the best one:
    ///     ML.NET offers no way to do that.
    /// </remarks>
    public Booster Train(TrainRequest request)
    {
        var @params = ReadParams(request.Params, request.TrainSet, out int numBoostRound, request.NumBoostRound,
            canStopEarly: request.ValidSets.Count > 0);
        var fit = FitModel(@params, request.TrainSet, numBoostRound,
            stopOn: @params.ContainsKey("early_stopping_round") ? request.ValidSets[^1] : null);

        var bestScore = new Dictionary<string, IReadOnlyDictionary<string, double>>();
        for (int i = 0; i < request.ValidSets.Count; i++)
        {
            string name = i < request.ValidNames.Count
                ? request.ValidNames[i]
                : string.Create(CultureInfo.InvariantCulture, $"valid_{i}");
            bestScore[name] = EvaluateMetrics(fit, request.ValidSets[i], @params);
        }

        return new Booster(bestScore, fit.Rounds, fit.Model);
    }

    /// <inheritdoc />
    /// <remarks>
    ///     <c>early_stopping_round</c> has no effect here, and a warning says so: LightGBM stops all folds together by their
    ///     mean score, and ML.NET trains each fold on its own.
    /// </remarks>
    public CvResult Cv(CvRequest request)
    {
        var @params = ReadParams(request.Params, request.TrainSet, out int numBoostRound, request.NumBoostRound,
            canStopEarly: false);
        var foldSets = BuildFolds(request.TrainSet, @params, request.NFold, request.Shuffle, request.Seed);

        // Accumulate each metric across folds, then average (the analog of `cv_results["{m}-mean"]`).
        var perMetricSums = new Dictionary<string, double>();
        var foldModels = new List<object?>();

        foreach (var (foldTrain, foldVal) in foldSets)
        {
            var fit = FitModel(@params, foldTrain, numBoostRound);

            var metrics = EvaluateMetrics(fit, foldVal, @params);
            foreach (var (metric, value) in metrics)
                perMetricSums[metric] = perMetricSums.GetValueOrDefault(metric) + value;

            if (request.ReturnCvBooster)
                foldModels.Add(fit.Model);
        }

        int nFold = foldSets.Count;
        var results = new Dictionary<string, IReadOnlyList<double>>();
        foreach (var (metric, sum) in perMetricSums)
            results[$"{metric}-mean"] = new List<double> { nFold > 0 ? sum / nFold : 0.0 };

        var cvBooster = request.ReturnCvBooster ? new CvBooster(foldModels, numBoostRound) : null;
        return new CvResult(results, cvBooster);
    }

    // ---- Reading the parameters ----

    /// <summary>
    ///     Reads a request's parameters under LightGBM's main names and tells the user, once per trainer, about everything in
    ///     the request that will have no effect or another one than in LightGBM. A tuner that dropped a parameter in silence
    ///     would still return it among the best ones, and the user would believe that it had been tested.
    /// </summary>
    /// <param name="given">The request's parameters, under any of LightGBM's names.</param>
    /// <param name="trainSet">The training data, whose labels and weights are looked at.</param>
    /// <param name="numBoostRound">Receives the number of rounds: <c>num_iterations</c> when given, else <paramref name="requested" />.</param>
    /// <param name="requested">The request's own number of rounds.</param>
    /// <param name="canStopEarly">
    ///     Whether the call has a validation set to stop on. The result holds an <c>early_stopping_round</c> only when the fit
    ///     can really use it.
    /// </param>
    /// <returns>The parameters under their main names, without those that have no effect.</returns>
    /// <exception cref="System.FormatException">A numeric or Boolean parameter holds text that is neither.</exception>
    private Dictionary<string, object?> ReadParams(
        IReadOnlyDictionary<string, object?> given, Dataset trainSet, out int numBoostRound, int requested, bool canStopEarly)
    {
        var @params = LightGbmParameterNames.Resolve(given, out var unread);
        foreach (string name in unread)
            TellOnce(name, $"The LightGBM parameter `{name}` has no effect: it is misspelled, or ML.NET's LightGBM has no such "
                + $"option. {nameof(MlNetLightGbmTrainer)} leaves it out; an {nameof(ILightGbmTrainer)} of your own can use it.");

        var task = ResolveTask(@params, trainSet, out _);
        TellAboutObjective(@params, task);
        if (trainSet.Weight is not null)
            TellOnce("weight", $"The data set's weights have no effect: {nameof(MlNetLightGbmTrainer)} trains and scores every "
                + "row alike.");
        if (task == LgbmTask.Binary)
            TellAboutOneClass(trainSet);
        // LightGBM has the option for one-vs-all as well, ML.NET for two classes only.
        if (task == LgbmTask.Multiclass && @params.ContainsKey("scale_pos_weight") && IsOneVersusAll(@params))
            TellOnce("scale_pos_weight", "`scale_pos_weight` has no effect with a multiclass objective: ML.NET's LightGBM offers "
                + "it for binary classification only.");

        ReadBoosting(@params, tell: true);

        // LightGBM's train() lets the parameter win over the argument, and says so in these words.
        numBoostRound = requested;
        if (TryInt(@params, "num_iterations", out int iterations))
        {
            numBoostRound = iterations;
            TellOnce("num_iterations", "Found `num_iterations` or one of its aliases in params. Will use it instead of argument");
        }

        if (TryInt(@params, "early_stopping_round", out int patience) && patience > 0)
        {
            string? reason = !canStopEarly ? "cross-validation trains each fold on its own, and a fit without a validation set has nothing to watch"
                : ReadBoosting(@params, tell: false) == "dart" ? "it is not available in dart mode"
                : StoppingMetric(@params, task) is null ? $"ML.NET's LightGBM cannot watch the metric `{MetricName(@params, task)}`"
                : null;
            if (reason is not null)
            {
                TellOnce("early_stopping_round", $"`early_stopping_round` has no effect: {reason}.");
                @params.Remove("early_stopping_round");
            }
        }
        else
        {
            @params.Remove("early_stopping_round");
        }
        return @params;
    }

    /// <summary>Logs a warning the first time that this trainer has something to say about a subject.</summary>
    /// <param name="subject">What the warning is about, usually a parameter's name; later calls with the same one stay silent.</param>
    /// <param name="message">The warning.</param>
    private void TellOnce(string subject, string message)
    {
        if (_told.TryAdd(subject, true))
            Log.Warning(message);
    }

    /// <summary>Says so when the objective that is trained is not quite the one that was asked for.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <param name="task">The task the objective was mapped to.</param>
    private void TellAboutObjective(IReadOnlyDictionary<string, object?> @params, LgbmTask task)
    {
        object? objective = @params.GetValueOrDefault("objective");
        if (objective is not null and not string)
        {
            TellOnce("objective", "A custom objective function has no effect: ML.NET's LightGBM trains L2 regression instead. "
                + $"An {nameof(ILightGbmTrainer)} of your own can call it.");
            return;
        }

        string name = (objective as string ?? "").ToLowerInvariant();
        if (task == LgbmTask.Regression && name is not ("" or "regression" or "regression_l2" or "l2" or "mean_squared_error"
                or "mse" or "l2_root" or "root_mean_squared_error" or "rmse"))
            TellOnce("objective", $"The objective `{name}` is trained as L2 regression: ML.NET's LightGBM offers no other "
                + "objective for a continuous target.");
        else if (task == LgbmTask.Ranking && name != "lambdarank")
            TellOnce("objective", $"The objective `{name}` is trained as `lambdarank`: ML.NET's LightGBM offers no other "
                + "objective for ranking.");
    }

    /// <summary>
    ///     Says so when a binary data set holds one class only, as LightGBM does ("Contains only one class"). Such a fit always
    ///     predicts that class, and the validation error is a perfect 0, which looks like a success.
    /// </summary>
    /// <param name="trainSet">The training data; LightGBM's rule is that a label above 0 is the positive class.</param>
    private void TellAboutOneClass(Dataset trainSet)
    {
        double[] labels = trainSet.GetLabelOrZeros();
        int positive = labels.Count(IsPositive);
        if (labels.Length == 0 || (positive != 0 && positive != labels.Length))
            return;
        TellOnce("label", $"The training labels contain only one class: a label above 0 is the positive class, any other the "
            + $"negative one, and here all of them are {(positive == 0 ? "negative" : "positive")}. The model can only repeat it.");
    }

    /// <summary>Which class a binary label means. LightGBM's rule, so that 0/1 and -1/+1 are the same data set.</summary>
    /// <param name="label">The label as given.</param>
    /// <returns>Whether the row belongs to the positive class.</returns>
    private static bool IsPositive(double label) => label > 0.0;

    /// <summary>Reads which boosting LightGBM is to run, as far as ML.NET offers it.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <param name="tell">Whether to log what cannot be had; the callers after <see cref="ReadParams" /> only want the answer.</param>
    /// <returns><c>gbdt</c>, <c>dart</c> or <c>goss</c>.</returns>
    private string ReadBoosting(IReadOnlyDictionary<string, object?> @params, bool tell)
    {
        string boosting = Boosting(@params, out string? unavailable);
        if (tell && unavailable is not null)
            TellOnce("boosting", $"{unavailable} is not available through ML.NET's LightGBM: `{boosting}` is used instead.");
        return boosting;
    }

    /// <summary>Maps <c>boosting</c> and <c>data_sample_strategy</c> onto ML.NET's three boosters.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <param name="unavailable">Receives what was asked for and cannot be had, in words, or null.</param>
    /// <returns><c>gbdt</c>, <c>dart</c> or <c>goss</c>.</returns>
    /// <remarks>
    ///     LightGBM 4 calls GOSS a way of sampling (<c>data_sample_strategy=goss</c>) and still takes the older
    ///     <c>boosting=goss</c>. ML.NET has it as a booster of its own, which therefore cannot be combined with dart.
    /// </remarks>
    private static string Boosting(IReadOnlyDictionary<string, object?> @params, out string? unavailable)
    {
        unavailable = null;
        string boosting = (@params.GetValueOrDefault("boosting") as string ?? "gbdt").ToLowerInvariant();
        bool goss = (@params.GetValueOrDefault("data_sample_strategy") as string ?? "").ToLowerInvariant() == "goss";
        switch (boosting)
        {
            case "gbdt" or "gbrt":
                return goss ? "goss" : "gbdt";
            case "goss":
                return "goss";
            case "dart":
                if (goss)
                    unavailable = "`data_sample_strategy` = `goss` together with `dart`";
                return "dart";
            default:
                unavailable = $"`boosting` = `{boosting}`";
                return goss ? "goss" : "gbdt";
        }
    }

    /// <summary>The metric that the tuner optimizes, under LightGBM's main name: the last one of a list, like the tuner.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <param name="task">The task, whose own metric is LightGBM's default.</param>
    /// <returns>The metric's name without a cutoff.</returns>
    private static string MetricName(IReadOnlyDictionary<string, object?> @params, LgbmTask task)
    {
        object? metric = @params.GetValueOrDefault("metric");
        if (metric is IEnumerable names and not string)
            metric = names.Cast<object?>().LastOrDefault();
        return metric is string { Length: > 0 } name
            ? Alias.MetricName(name)
            : task switch
            {
                LgbmTask.Binary => "binary_logloss",
                LgbmTask.Multiclass => "multi_logloss",
                LgbmTask.Ranking => "ndcg",
                _ => "l2",
            };
    }

    /// <summary>ML.NET's own value for the metric that early stopping is to watch.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <param name="task">The task; each ML.NET trainer has an enumeration of its own.</param>
    /// <returns>The enumeration value of the task's trainer, or null when it does not know the metric (<c>mape</c>, for example).</returns>
    private static Enum? StoppingMetric(IReadOnlyDictionary<string, object?> @params, LgbmTask task)
        => (task, MetricName(@params, task)) switch
        {
            (LgbmTask.Regression, "l2") => LightGbmRegressionTrainer.Options.EvaluateMetricType.MeanSquaredError,
            (LgbmTask.Regression, "rmse") => LightGbmRegressionTrainer.Options.EvaluateMetricType.RootMeanSquaredError,
            (LgbmTask.Regression, "l1") => LightGbmRegressionTrainer.Options.EvaluateMetricType.MeanAbsoluteError,
            (LgbmTask.Binary, "binary_logloss") => LightGbmBinaryTrainer.Options.EvaluateMetricType.Logloss,
            (LgbmTask.Binary, "binary_error") => LightGbmBinaryTrainer.Options.EvaluateMetricType.Error,
            (LgbmTask.Binary, "auc") => LightGbmBinaryTrainer.Options.EvaluateMetricType.AreaUnderCurve,
            (LgbmTask.Multiclass, "multi_logloss") => LightGbmMulticlassTrainer.Options.EvaluateMetricType.LogLoss,
            (LgbmTask.Multiclass, "multi_error") => LightGbmMulticlassTrainer.Options.EvaluateMetricType.Error,
            (LgbmTask.Ranking, "ndcg") => LightGbmRankingTrainer.Options.EvaluateMetricType.NormalizedDiscountedCumulativeGain,
            (LgbmTask.Ranking, "map") => LightGbmRankingTrainer.Options.EvaluateMetricType.MeanAveragedPrecision,
            _ => null,
        };

    /// <summary>Whether a multiclass objective trains one model per class against the rest, instead of a softmax.</summary>
    /// <param name="params">The parameters under their main names.</param>
    /// <returns>Whether the objective is <c>multiclassova</c> or one of its aliases.</returns>
    private static bool IsOneVersusAll(IReadOnlyDictionary<string, object?> @params)
        => (@params.GetValueOrDefault("objective") as string ?? "").ToLowerInvariant()
            is "multiclassova" or "multiclass_ova" or "ova" or "ovr";

    // ---- Task resolution ----

    /// <summary>Selects the ML.NET task family from the LightGBM objective, using regression for unrecognized objectives.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="trainSet">The dataset used for training or cross-validation.</param>
    /// <param name="numClass">Receives the multiclass label count, or zero for other task families.</param>
    /// <returns>The selected trainer family; multiclass selection also sets the class count.</returns>
    private static LgbmTask ResolveTask(IReadOnlyDictionary<string, object?> @params, Dataset trainSet, out int numClass)
    {
        numClass = 0;
        string objective = (@params.GetValueOrDefault("objective") as string ?? "").ToLowerInvariant();

        if (objective is "binary")
            return LgbmTask.Binary;

        // The LightGBM multiclass family: softmax (`multiclass`) and one-vs-all (`multiclassova`) + aliases.
        if (objective is "multiclass" or "softmax" or "multiclassova" or "multiclass_ova" or "ova" or "ovr")
        {
            numClass = ResolveNumClass(@params, trainSet);
            return LgbmTask.Multiclass;
        }

        // The LightGBM ranking family.
        if (objective is "lambdarank" or "rank_xendcg" or "rank_xendcg_mart" or "xendcg" or "xendcg_mart" or "xe_ndcg"
            or "xe_ndcg_mart")
            return LgbmTask.Ranking;

        // Regression family + unknown objective -> plain L2 regression (LightGBM's default task). ML.NET's
        // regression LightGBM only trains L2, so the poisson/gamma/tweedie/quantile variants are approximated.
        return LgbmTask.Regression;
    }

    /// <summary>Resolves the multiclass count without allowing a configured count to omit observed labels.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="trainSet">The dataset used for training or cross-validation.</param>
    /// <returns>The class count covering every observed label and any larger configured count.</returns>
    private static int ResolveNumClass(IReadOnlyDictionary<string, object?> @params, Dataset trainSet)
    {
        double[] y = trainSet.GetLabelOrZeros();
        int inferred = 1;
        foreach (var v in y)
        {
            int c = (int)Math.Round(v);
            if (c + 1 > inferred) inferred = c + 1;
        }

        // `num_class` is the LightGBM-required class count; honor it but never let it
        // fall below the labels actually present (an under-count silently drops classes as ML.NET key overflow).
        if (TryInt(@params, "num_class", out var nc) && nc > 0)
            return Math.Max(nc, inferred);
        return inferred;
    }

    // ---- Fitting ----

    /// <summary>Selects and trains the task-specific ML.NET LightGBM pipeline.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="trainSet">The dataset used for training or cross-validation.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    /// <param name="stopOn">
    ///     The data on which the parameters' <c>early_stopping_round</c> watches the metric, or null to train all rounds.
    /// </param>
    /// <returns>The fitted transformer and scoring metadata, with a null transformer for the tolerated stump failure.</returns>
    private static FitResult FitModel(
        IReadOnlyDictionary<string, object?> @params, Dataset trainSet, int numBoostRound, Dataset? stopOn = null)
    {
        var task = ResolveTask(@params, trainSet, out int numClass);
        // The context needs the seed as well as LightGBM: above 65,536 rows ML.NET makes the bins from a random sample of the
        // rows, which it draws with the context's generator, so an unseeded one gives another model at every fit.
        var ml = new MLContext(ReadCore(@params).Seed);

        int rounds = numBoostRound;
        if (stopOn is not null)
            ml.Log += (_, line) =>
            {
                if (KeptRounds.Match(line.Message) is { Success: true } kept)
                    rounds = int.Parse(kept.Groups[1].Value, CultureInfo.InvariantCulture);
            };

        ITransformer? model;
        switch (task)
        {
            case LgbmTask.Binary:
            {
                var trainer = ml.BinaryClassification.Trainers.LightGbm(BuildBinaryOptions(@params, numBoostRound));
                model = TryFit(() => stopOn is null
                    ? trainer.Fit(LoadBinary(ml, trainSet))
                    : trainer.Fit(LoadBinary(ml, trainSet), LoadBinary(ml, stopOn)));
                break;
            }
            case LgbmTask.Multiclass:
            {
                var trainer = ml.MulticlassClassification.Trainers.LightGbm(BuildMulticlassOptions(@params, numBoostRound));
                model = TryFit(() => stopOn is null
                    ? trainer.Fit(LoadMulticlass(ml, trainSet, numClass))
                    : trainer.Fit(LoadMulticlass(ml, trainSet, numClass), LoadMulticlass(ml, stopOn, numClass)));
                break;
            }
            case LgbmTask.Ranking:
            {
                var trainer = ml.Ranking.Trainers.LightGbm(BuildRankingOptions(@params, numBoostRound));
                model = TryFit(() => stopOn is null
                    ? trainer.Fit(LoadRanking(ml, trainSet))
                    : trainer.Fit(LoadRanking(ml, trainSet), LoadRanking(ml, stopOn)));
                break;
            }
            default:
            {
                var trainer = ml.Regression.Trainers.LightGbm(BuildRegressionOptions(@params, numBoostRound));
                model = TryFit(() => stopOn is null
                    ? trainer.Fit(LoadRegression(ml, trainSet))
                    : trainer.Fit(LoadRegression(ml, trainSet), LoadRegression(ml, stopOn)));
                break;
            }
        }
        return new FitResult(model, task, numClass, rounds);
    }

    /// <summary>
    ///     Fit, tolerating ML.NET's degenerate-tree crash. LightGBM legitimately produces a single-leaf
    ///     stump when a round finds no useful split (strong <c>lambda_l1</c>/<c>lambda_l2</c>, low signal,
    ///     a large <c>min_child_samples</c>) — a valid constant predictor that ML.NET's tree-parameter
    ///     builder cannot represent (it throws <see cref="ArgumentNullException" /> on the null split
    ///     arrays). Returning <c>null</c> here makes the caller fall back to constant predictions for the
    ///     fit, so the tuner keeps going exactly as it would with real LightGBM's constant-predicting stump.
    /// </summary>
    /// <param name="fit">The training callback; ArgumentNullException is treated as the known degenerate-tree failure.</param>
    /// <returns>The fitted transformer, or null when the adapter tolerates an ArgumentNullException from stump construction.</returns>
    /// <exception cref="System.DllNotFoundException">LightGBM's native library cannot be loaded; the message says what to install.</exception>
    /// <exception cref="System.Exception">The fit callback throws an exception other than the tolerated ArgumentNullException.</exception>
    private static ITransformer? TryFit(Func<ITransformer> fit)
    {
        try
        {
            return LightGbmLibrary.Explained(fit);
        }
        catch (ArgumentNullException)
        {
            return null;
        }
    }

    /// <summary>Maps shared LightGBM regularization and sampling parameters to native booster options.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>Native options for shared tree regularization and sampling, on the booster that the parameters ask for.</returns>
    /// <remarks>
    ///     What is not given gets LightGBM's default. ML.NET's own differ for <c>lambda_l2</c> (0.01 instead of 0),
    ///     <c>min_sum_hessian_in_leaf</c> (0.1 instead of 0.001) and <c>max_drop</c> (1 instead of 50).
    /// </remarks>
    private static BoosterParameterBase.OptionsBase BuildBooster(IReadOnlyDictionary<string, object?> @params)
    {
        BoosterParameterBase.OptionsBase booster;
        switch (Boosting(@params, out _))
        {
            case "dart":
            {
                var dart = new DartBooster.Options { MaximumNumberOfDroppedTreesPerRound = 50 };
                if (TryDouble(@params, "drop_rate", out var dr)) dart.TreeDropFraction = dr;
                if (TryInt(@params, "max_drop", out var maxDrop)) dart.MaximumNumberOfDroppedTreesPerRound = maxDrop;
                if (TryDouble(@params, "skip_drop", out var sd)) dart.SkipDropFraction = sd;
                if (TryBool(@params, "uniform_drop", out var ud)) dart.UniformDrop = ud;
                if (TryBool(@params, "xgboost_dart_mode", out var xg)) dart.XgboostDartMode = xg;
                booster = dart;
                break;
            }
            case "goss":
            {
                var goss = new GossBooster.Options();
                if (TryDouble(@params, "top_rate", out var top)) goss.TopRate = top;
                if (TryDouble(@params, "other_rate", out var other)) goss.OtherRate = other;
                booster = goss;
                break;
            }
            default:
                booster = new GradientBooster.Options();
                break;
        }

        booster.L2Regularization = 0.0;
        booster.MinimumChildWeight = 1e-3;
        if (TryDouble(@params, "feature_fraction", out var ff)) booster.FeatureFraction = ff;
        if (TryDouble(@params, "bagging_fraction", out var bf)) booster.SubsampleFraction = bf;
        if (TryInt(@params, "bagging_freq", out var bfreq)) booster.SubsampleFrequency = bfreq;
        if (TryDouble(@params, "lambda_l1", out var l1)) booster.L1Regularization = l1;
        if (TryDouble(@params, "lambda_l2", out var l2)) booster.L2Regularization = l2;
        if (TryInt(@params, "max_depth", out var md)) booster.MaximumTreeDepth = md;
        if (TryDouble(@params, "min_gain_to_split", out var mg)) booster.MinimumSplitGain = mg;
        if (TryDouble(@params, "min_sum_hessian_in_leaf", out var mh)) booster.MinimumChildWeight = mh;
        return booster;
    }

    // The LightGBM-core numeric knobs shared by every ML.NET trainer Options, with LightGBM's defaults for what is not given:
    // left to itself, ML.NET would choose a learning rate and a tree size by the number of rows.
    private readonly record struct CoreParams(double Lr, int Leaves, int MinChild, int MaxBin, int Threads, int Seed);

    /// <summary>Reads the numeric options shared by the task-specific LightGBM trainers.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>
    ///     Learning rate, leaf, bin and child settings, thread count and seed. The thread count is 1 unless given, where
    ///     LightGBM would take every processor of the machine, also in a container that may use only two of them.
    /// </returns>
    private static CoreParams ReadCore(IReadOnlyDictionary<string, object?> @params) => new(
        TryDouble(@params, "learning_rate", out var lr) ? lr : 0.1,
        TryInt(@params, "num_leaves", out var nl) ? nl : 31,
        TryInt(@params, "min_data_in_leaf", out var mcs) ? mcs : 20,
        TryInt(@params, "max_bin", out var mb) ? mb : 255,
        TryInt(@params, "num_threads", out var nt) ? nt : 1,
        TryInt(@params, "seed", out var seed) ? seed : DefaultSeed);

    /// <summary>
    ///     Sets everything that the four ML.NET trainers have in common, so that a parameter cannot work for one task and be
    ///     forgotten for another.
    /// </summary>
    /// <typeparam name="TOptions">The trainer's options type.</typeparam>
    /// <typeparam name="TOutput">What the trainer's model predicts.</typeparam>
    /// <typeparam name="TTransformer">The transformer that a fit returns.</typeparam>
    /// <typeparam name="TModel">The trained model's parameters.</typeparam>
    /// <param name="o">The options to fill.</param>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    private static void SetShared<TOptions, TOutput, TTransformer, TModel>(
        LightGbmTrainerBase<TOptions, TOutput, TTransformer, TModel>.OptionsBase o,
        IReadOnlyDictionary<string, object?> @params, int numBoostRound)
        where TOptions : LightGbmTrainerBase<TOptions, TOutput, TTransformer, TModel>.OptionsBase, new()
        where TTransformer : ISingleFeaturePredictionTransformer<TModel>
        where TModel : class
    {
        var c = ReadCore(@params);
        o.LabelColumnName = LabelCol;
        o.FeatureColumnName = FeatureCol;
        o.NumberOfIterations = numBoostRound;
        o.Booster = BuildBooster(@params);
        o.Silent = true;
        o.LearningRate = c.Lr;
        o.NumberOfLeaves = c.Leaves;
        o.MinimumExampleCountPerLeaf = c.MinChild;
        o.MaximumBinCountPerFeature = c.MaxBin;
        o.NumberOfThreads = c.Threads;
        o.Seed = c.Seed;
        if (TryBool(@params, "deterministic", out var deterministic)) o.Deterministic = deterministic;
        if (TryBool(@params, "force_col_wise", out var columns)) o.ForceColumnWise = columns;
        if (TryBool(@params, "force_row_wise", out var rows)) o.ForceRowWise = rows;
        if (TryBool(@params, "use_missing", out var missing)) o.HandleMissingValue = missing;
        if (TryBool(@params, "zero_as_missing", out var zero)) o.UseZeroAsMissingValue = zero;
        // Only there when ReadParams found that the fit can stop early; it needs a validation set to have an effect.
        if (TryInt(@params, "early_stopping_round", out var patience)) o.EarlyStoppingRound = patience;
    }

    /// <summary>Builds the ML.NET regression options from LightGBM parameter names.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    /// <returns>Configured native regression trainer options.</returns>
    private static LightGbmRegressionTrainer.Options BuildRegressionOptions(
        IReadOnlyDictionary<string, object?> @params, int numBoostRound)
    {
        var o = new LightGbmRegressionTrainer.Options();
        SetShared(o, @params, numBoostRound);
        if (StoppingMetric(@params, LgbmTask.Regression) is LightGbmRegressionTrainer.Options.EvaluateMetricType metric)
            o.EvaluationMetric = metric;
        return o;
    }

    /// <summary>Builds the ML.NET binary-classification options from LightGBM parameter names.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    /// <returns>Configured native binary-classification trainer options.</returns>
    /// <remarks>
    ///     <c>is_unbalance</c> and <c>scale_pos_weight</c> together are LightGBM's own error ("Cannot set is_unbalance and
    ///     scale_pos_weight at the same time"), which the fit throws.
    /// </remarks>
    private static LightGbmBinaryTrainer.Options BuildBinaryOptions(
        IReadOnlyDictionary<string, object?> @params, int numBoostRound)
    {
        var o = new LightGbmBinaryTrainer.Options { Sigmoid = Sigmoid(@params) };
        SetShared(o, @params, numBoostRound);
        if (TryBool(@params, "is_unbalance", out var unbalanced)) o.UnbalancedSets = unbalanced;
        if (TryDouble(@params, "scale_pos_weight", out var weight)) o.WeightOfPositiveExamples = weight;
        if (StoppingMetric(@params, LgbmTask.Binary) is LightGbmBinaryTrainer.Options.EvaluateMetricType metric)
            o.EvaluationMetric = metric;
        return o;
    }

    /// <summary>The steepness of the sigmoid behind the binary, one-vs-all and ranking objectives.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>The given value or LightGBM's default of 1, where ML.NET would take 0.5 and learn at another pace.</returns>
    private static double Sigmoid(IReadOnlyDictionary<string, object?> @params)
        => TryDouble(@params, "sigmoid", out var sigmoid) ? sigmoid : 1.0;

    /// <summary>Builds the ML.NET multiclass options from LightGBM parameter names.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    /// <returns>Configured native multiclass trainer options.</returns>
    private static LightGbmMulticlassTrainer.Options BuildMulticlassOptions(
        IReadOnlyDictionary<string, object?> @params, int numBoostRound)
    {
        var o = new LightGbmMulticlassTrainer.Options { Sigmoid = Sigmoid(@params) };
        SetShared(o, @params, numBoostRound);
        // One-vs-all when the objective is the `multiclassova` family, else softmax.
        o.UseSoftmax = !IsOneVersusAll(@params);
        if (TryBool(@params, "is_unbalance", out var unbalanced)) o.UnbalancedSets = unbalanced;
        if (StoppingMetric(@params, LgbmTask.Multiclass) is LightGbmMulticlassTrainer.Options.EvaluateMetricType metric)
            o.EvaluationMetric = metric;
        return o;
    }

    /// <summary>Builds the ML.NET ranking options from LightGBM parameter names.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="numBoostRound">The requested number of boosting rounds for each trial.</param>
    /// <returns>Configured native ranking trainer options.</returns>
    private static LightGbmRankingTrainer.Options BuildRankingOptions(
        IReadOnlyDictionary<string, object?> @params, int numBoostRound)
    {
        var o = new LightGbmRankingTrainer.Options { RowGroupColumnName = GroupCol, Sigmoid = Sigmoid(@params) };
        SetShared(o, @params, numBoostRound);
        o.CustomGains = LabelGain(@params);
        if (StoppingMetric(@params, LgbmTask.Ranking) is LightGbmRankingTrainer.Options.EvaluateMetricType metric)
            o.EvaluationMetric = metric;
        return o;
    }

    /// <summary>Reads how much each relevance label is worth to the ranking objective.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>
    ///     The given <c>label_gain</c> (a list, or LightGBM's text form <c>0,1,3,7</c>), or LightGBM's default <c>2^i - 1</c> for
    ///     31 labels. ML.NET's own default skips the 1 and has 12 labels, so it would fail at a label of 12.
    /// </returns>
    /// <exception cref="System.FormatException">An entry is not a number.</exception>
    /// <exception cref="System.OverflowException">An entry does not fit an integer, the only type ML.NET takes here.</exception>
    private static int[] LabelGain(IReadOnlyDictionary<string, object?> @params)
        => @params.GetValueOrDefault("label_gain") switch
        {
            string text => text.Split(',').Select(g => Convert.ToInt32(double.Parse(g, CultureInfo.InvariantCulture))).ToArray(),
            IEnumerable gains => gains.Cast<object?>().Select(g => Convert.ToInt32(g, CultureInfo.InvariantCulture)).ToArray(),
            _ => Enumerable.Range(0, 31).Select(i => (1 << i) - 1).ToArray(),
        };

    // ---- Metric evaluation ----

    /// <summary>Scores the fitted model on validation data using the metric family for its task.</summary>
    /// <param name="fit">The fitted model and task metadata, or the callback that fits a model when a delegate is expected.</param>
    /// <param name="validSet">The held-out dataset on which metrics are evaluated.</param>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>Metric names mapped to their validation scores.</returns>
    private static IReadOnlyDictionary<string, double> EvaluateMetrics(
        FitResult fit, Dataset validSet, IReadOnlyDictionary<string, object?> @params)
    {
        double[] y = validSet.GetLabelOrZeros();

        // A degenerate stump ML.NET could not build (see TryFit): score it as a constant predictor.
        if (fit.Model is null)
            return DegenerateMetrics(fit, validSet, y, @params);

        var ml = new MLContext();

        switch (fit.Task)
        {
            case LgbmTask.Binary:
            {
                var scored = fit.Model.Transform(LoadBinary(ml, validSet));
                var probs = ml.Data.CreateEnumerable<BinOut>(scored, reuseRowObject: false)
                    .Select(r => (double)r.Probability).ToArray();
                return BinaryMetrics(y, probs);
            }
            case LgbmTask.Multiclass:
            {
                var scored = fit.Model.Transform(LoadMulticlass(ml, validSet, fit.NumClass));
                var probs = ml.Data.CreateEnumerable<MultiOut>(scored, reuseRowObject: false)
                    .Select(r => r.Score).ToArray();
                return MulticlassMetrics(y, probs);
            }
            case LgbmTask.Ranking:
            {
                var scored = fit.Model.Transform(LoadRanking(ml, validSet));
                var scores = ml.Data.CreateEnumerable<RankOut>(scored, reuseRowObject: false)
                    .Select(r => (double)r.Score).ToArray();
                return RankingMetrics(y, scores, validSet.Group!, @params);
            }
            default:
            {
                var scored = fit.Model.Transform(LoadRegression(ml, validSet));
                var preds = ml.Data.CreateEnumerable<RegOut>(scored, reuseRowObject: false)
                    .Select(r => (double)r.Score).ToArray();
                return RegressionMetrics(y, preds);
            }
        }
    }

    // The constant-predictor scores for a degenerate stump (Model == null): zero for regression / ranking,
    // 0.5 for binary, and a uniform 1/K for multiclass — a valid, poor score so the trial completes.
    /// <summary>Computes metrics from constant fallback predictions when ML.NET cannot represent the fitted stump.</summary>
    /// <param name="fit">The fitted model and task metadata, or the callback that fits a model when a delegate is expected.</param>
    /// <param name="validSet">The held-out dataset on which metrics are evaluated.</param>
    /// <param name="y">One target or class-label value per sample, in training-row order.</param>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>Metric scores for the task's constant fallback predictions.</returns>
    private static IReadOnlyDictionary<string, double> DegenerateMetrics(
        FitResult fit, Dataset validSet, double[] y, IReadOnlyDictionary<string, object?> @params)
    {
        switch (fit.Task)
        {
            case LgbmTask.Ranking:
                return RankingMetrics(y, new double[y.Length], validSet.Group!, @params);
            case LgbmTask.Multiclass:
            {
                int k = Math.Max(1, fit.NumClass);
                var uniform = new float[y.Length][];
                for (int i = 0; i < y.Length; i++)
                {
                    uniform[i] = new float[k];
                    Array.Fill(uniform[i], 1f / k);
                }
                return MulticlassMetrics(y, uniform);
            }
            case LgbmTask.Binary:
            {
                var half = new double[y.Length];
                Array.Fill(half, 0.5);
                return BinaryMetrics(y, half);
            }
            default:
                return RegressionMetrics(y, new double[y.Length]);
        }
    }

    /// <summary>Computes the supported regression metric values and LightGBM aliases.</summary>
    /// <param name="y">One target or class-label value per sample, in training-row order.</param>
    /// <param name="pred">The predicted regression values in validation-row order.</param>
    /// <returns>The supported regression metric names and their computed values.</returns>
    private static IReadOnlyDictionary<string, double> RegressionMetrics(double[] y, double[] pred)
    {
        int n = y.Length;
        double sqSum = 0, absSum = 0, apeSum = 0;
        int apeCount = 0;
        for (int i = 0; i < n; i++)
        {
            double d = pred[i] - y[i];
            sqSum += d * d;
            absSum += Math.Abs(d);
            if (y[i] != 0.0)
            {
                apeSum += Math.Abs(d / y[i]);
                apeCount++;
            }
        }
        double l2 = n > 0 ? sqSum / n : 0.0;
        return new Dictionary<string, double>
        {
            ["l2"] = l2,
            ["l1"] = n > 0 ? absSum / n : 0.0,
            ["rmse"] = Math.Sqrt(l2),
            ["mape"] = apeCount > 0 ? apeSum / apeCount : 0.0,
        };
    }

    /// <summary>Computes the supported binary classification metrics from positive-class probabilities.</summary>
    /// <param name="y">One target or class-label value per sample, in training-row order.</param>
    /// <param name="prob">The predicted positive-class probabilities in validation-row order.</param>
    /// <returns>The supported binary metric names and their computed values.</returns>
    private static IReadOnlyDictionary<string, double> BinaryMetrics(double[] y, double[] prob)
    {
        int n = y.Length;
        const double eps = 1e-15;
        double logloss = 0;
        int errors = 0;
        for (int i = 0; i < n; i++)
        {
            double p = Math.Min(1 - eps, Math.Max(eps, prob[i]));
            double yi = IsPositive(y[i]) ? 1.0 : 0.0;
            logloss += -(yi * Math.Log(p) + (1 - yi) * Math.Log(1 - p));
            int predLabel = prob[i] >= 0.5 ? 1 : 0;
            if (predLabel != (int)yi) errors++;
        }
        return new Dictionary<string, double>
        {
            ["binary_logloss"] = n > 0 ? logloss / n : 0.0,
            ["binary_error"] = n > 0 ? (double)errors / n : 0.0,
            ["auc"] = Auc(y, prob),
        };
    }

    /// <summary>Multiclass log-loss + error from per-class probabilities (<c>Score[c] = P(class c)</c>, 0-based).</summary>
    /// <param name="y">One target or class-label value per sample, in training-row order.</param>
    /// <param name="probs">One class-probability vector per validation row.</param>
    /// <returns>The supported multiclass metric names and their computed values.</returns>
    internal static IReadOnlyDictionary<string, double> MulticlassMetrics(double[] y, float[][] probs)
    {
        int n = y.Length;
        const double eps = 1e-15;
        double logloss = 0;
        int errors = 0;
        for (int i = 0; i < n; i++)
        {
            int trueCls = (int)Math.Round(y[i]);
            float[] pr = probs[i];
            double pTrue = trueCls >= 0 && trueCls < pr.Length ? pr[trueCls] : 0.0;
            logloss += -Math.Log(Math.Min(1 - eps, Math.Max(eps, pTrue)));

            int arg = 0;
            for (int c = 1; c < pr.Length; c++)
                if (pr[c] > pr[arg]) arg = c;
            if (arg != trueCls) errors++;
        }
        return new Dictionary<string, double>
        {
            ["multi_logloss"] = n > 0 ? logloss / n : 0.0,
            ["multi_error"] = n > 0 ? (double)errors / n : 0.0,
        };
    }

    /// <summary>
    ///     ndcg@k / map@k over the validation set's query groups — standard textbook definitions (gain
    ///     <c>2^rel - 1</c> or the given <c>label_gain</c>, the one that is trained with, too; discount
    ///     <c>log2(rank + 1)</c>; MAP over binary relevance <c>rel &gt; 0</c>),
    ///     averaged over groups. Adapter metrics: not LightGBM's byte-for-byte, but higher-is-better and
    ///     monotone, which is all the stepwise search needs.
    /// </summary>
    /// <param name="rel">The relevance label of each ranking row.</param>
    /// <param name="score">The predicted score of each validation row, with larger scores ranking ahead.</param>
    /// <param name="group">Positive contiguous query-group sizes whose sum equals the row count; null when ranking groups are not supplied.</param>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <returns>Query-averaged ranking metrics keyed by metric name and cutoff.</returns>
    internal static IReadOnlyDictionary<string, double> RankingMetrics(
        double[] rel, double[] score, int[] group, IReadOnlyDictionary<string, object?> @params)
    {
        var ndcgKs = ResolveEvalAt(@params, "ndcg");
        var mapKs = ResolveEvalAt(@params, "map");
        var ndcgSums = ndcgKs.ToDictionary(k => k, _ => 0.0);
        var mapSums = mapKs.ToDictionary(k => k, _ => 0.0);

        double[] gains = rel;
        if (ndcgKs.Count > 0)
        {
            int[]? table = @params.GetValueOrDefault("label_gain") is null ? null : LabelGain(@params);
            gains = Array.ConvertAll(rel, r => table is null ? Math.Pow(2.0, r) - 1.0 : table[(int)r]);
        }

        int numGroups = group.Length;
        int offset = 0;
        foreach (int gsize in group)
        {
            var idx = Enumerable.Range(offset, gsize).ToArray();
            var order = idx.OrderByDescending(i => score[i]).ToArray();   // predicted ranking
            var ideal = idx.OrderByDescending(i => rel[i]).ToArray();     // ideal ranking

            foreach (int k in ndcgKs) ndcgSums[k] += NdcgAtK(order, ideal, gains, k);
            foreach (int k in mapKs) mapSums[k] += MapAtK(order, rel, k);
            offset += gsize;
        }

        var result = new Dictionary<string, double>();
        foreach (int k in ndcgKs) result[string.Create(CultureInfo.InvariantCulture,
            $"ndcg@{k}")] = numGroups > 0 ? ndcgSums[k] / numGroups : 0.0;
        foreach (int k in mapKs) result[string.Create(CultureInfo.InvariantCulture,
            $"map@{k}")] = numGroups > 0 ? mapSums[k] / numGroups : 0.0;
        return result;
    }

    /// <summary>Computes normalized discounted cumulative gain for one query at the requested cutoff.</summary>
    /// <param name="order">Row indices ordered by descending predicted score within one query group.</param>
    /// <param name="ideal">Row indices ordered by descending relevance for the same query group.</param>
    /// <param name="gains">What each row is worth at the top of the ranking.</param>
    /// <param name="k">The maximum ranking position included in the metric.</param>
    /// <returns>Normalized gain at k, or one when ideal gain is zero.</returns>
    private static double NdcgAtK(int[] order, int[] ideal, double[] gains, int k)
    {
        double dcg = Dcg(order, gains, k);
        double idcg = Dcg(ideal, gains, k);
        return idcg > 0 ? dcg / idcg : 1.0;   // an all-zero-relevance query is trivially "perfectly" ranked
    }

    /// <summary>Computes the discounted cumulative gain of the first k ranked rows.</summary>
    /// <param name="order">Row indices ordered by descending predicted score within one query group.</param>
    /// <param name="gains">What each row is worth at the top of the ranking.</param>
    /// <param name="k">The maximum ranking position included in the metric.</param>
    /// <returns>The discounted relevance gain through the requested cutoff.</returns>
    private static double Dcg(int[] order, double[] gains, int k)
    {
        int limit = Math.Min(k, order.Length);
        double sum = 0;
        for (int r = 0; r < limit; r++)
            sum += gains[order[r]] / Math.Log(r + 2, 2);   // discount = log2((r+1)+1)
        return sum;
    }

    /// <summary>Computes average precision at k for one query, treating positive relevance as relevant.</summary>
    /// <param name="order">Row indices ordered by descending predicted score within one query group.</param>
    /// <param name="rel">The relevance label of each ranking row.</param>
    /// <param name="k">The maximum ranking position included in the metric.</param>
    /// <returns>Average precision at k, or one when the query contains no relevant documents.</returns>
    private static double MapAtK(int[] order, double[] rel, int k)
    {
        int limit = Math.Min(k, order.Length);
        int totalRelevant = order.Count(i => rel[i] > 0.0);
        if (totalRelevant == 0) return 1.0;

        int hits = 0;
        double sumPrec = 0;
        for (int r = 0; r < limit; r++)
            if (rel[order[r]] > 0.0)
            {
                hits++;
                sumPrec += (double)hits / (r + 1);   // precision at rank r+1
            }
        return sumPrec / Math.Min(totalRelevant, k);
    }

    /// <summary>Port of the <c>eval_at</c> resolution in <c>_metric_with_eval_at</c>, returning the full list.</summary>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="metric">The LightGBM metric name used for optimization or reporting.</param>
    /// <returns>The configured cutoff positions, or the LightGBM-compatible default positions.</returns>
    private static List<int> ResolveEvalAt(IReadOnlyDictionary<string, object?> @params, string metric)
    {
        object? evalAt = @params.GetValueOrDefault("eval_at")
            ?? @params.GetValueOrDefault($"{metric}_at")
            ?? @params.GetValueOrDefault($"{metric}_eval_at");

        if (evalAt is null || evalAt is string)
            return new List<int> { 1, 2, 3, 4, 5 };   // LightGBM's documented default

        if (evalAt is IEnumerable seq)
        {
            var list = new List<int>();
            foreach (var item in seq)
                list.Add(Convert.ToInt32(item, CultureInfo.InvariantCulture));
            return list.Count > 0 ? list : new List<int> { 1, 2, 3, 4, 5 };
        }

        return new List<int> { Convert.ToInt32(evalAt, CultureInfo.InvariantCulture) };
    }

    /// <summary>Rank-based AUC (Mann–Whitney U); ties get the average rank.</summary>
    /// <param name="y">One target or class-label value per sample, in training-row order.</param>
    /// <param name="score">The predicted score of each validation row, with larger scores ranking ahead.</param>
    /// <returns>The rank-based area under the ROC curve, accounting for tied scores.</returns>
    private static double Auc(double[] y, double[] score)
    {
        int n = y.Length;
        var order = Enumerable.Range(0, n).OrderBy(i => score[i]).ToArray();
        var rank = new double[n];
        int idx = 0;
        while (idx < n)
        {
            int j = idx;
            while (j < n && score[order[j]] == score[order[idx]]) j++;
            double avgRank = (idx + j - 1) / 2.0 + 1.0; // ranks are 1-based
            for (int k = idx; k < j; k++) rank[order[k]] = avgRank;
            idx = j;
        }

        double sumRankPos = 0;
        int nPos = 0;
        for (int i = 0; i < n; i++)
        {
            if (IsPositive(y[i]))
            {
                sumRankPos += rank[i];
                nPos++;
            }
        }
        int nNeg = n - nPos;
        if (nPos == 0 || nNeg == 0)
            return 0.0;
        return (sumRankPos - nPos * (nPos + 1) / 2.0) / ((double)nPos * nNeg);
    }

    // ---- Data loading ----

    /// <summary>Builds a float-label ML.NET data view for regression training or scoring.</summary>
    /// <param name="ml">The ML.NET context used to construct the typed data view.</param>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <returns>A data view with float32 features and continuous labels.</returns>
    private static IDataView LoadRegression(MLContext ml, Dataset set)
    {
        int n = set.NumRows, d = set.NumFeatures;
        double[] label = set.GetLabelOrZeros();
        var rows = new RegInputRow[n];
        for (int i = 0; i < n; i++)
            rows[i] = new RegInputRow { Features = set.Data[i], Label = (float)label[i] };

        var schema = SchemaDefinition.Create(typeof(RegInputRow));
        schema[nameof(RegInputRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, d);
        return ml.Data.LoadFromEnumerable(rows, schema);
    }

    /// <summary>Builds a Boolean-label ML.NET data view for binary training or scoring.</summary>
    /// <param name="ml">The ML.NET context used to construct the typed data view.</param>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <returns>A data view with float32 features and Boolean labels.</returns>
    private static IDataView LoadBinary(MLContext ml, Dataset set)
    {
        int n = set.NumRows, d = set.NumFeatures;
        double[] label = set.GetLabelOrZeros();
        var rows = new BinInputRow[n];
        for (int i = 0; i < n; i++)
            rows[i] = new BinInputRow { Features = set.Data[i], Label = IsPositive(label[i]) };

        var schema = SchemaDefinition.Create(typeof(BinInputRow));
        schema[nameof(BinInputRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, d);
        return ml.Data.LoadFromEnumerable(rows, schema);
    }

    /// <summary>Builds a keyed-label ML.NET data view for multiclass training or scoring.</summary>
    /// <param name="ml">The ML.NET context used to construct the typed data view.</param>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <param name="numClass">The multiclass label count, inferred from labels and bounded below by the configured count.</param>
    /// <returns>A data view with float32 features and one-based keyed class labels.</returns>
    private static IDataView LoadMulticlass(MLContext ml, Dataset set, int numClass)
    {
        int n = set.NumRows, d = set.NumFeatures;
        double[] label = set.GetLabelOrZeros();
        var rows = new MultiInputRow[n];
        for (int i = 0; i < n; i++)
            rows[i] = new MultiInputRow { Features = set.Data[i], Label = (uint)Math.Max(0, (int)Math.Round(label[i])) };

        var schema = SchemaDefinition.Create(typeof(MultiInputRow));
        schema[nameof(MultiInputRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, d);
        // 0-based class id as a Key column (ML.NET's multiclass label contract; Score[c] is then P(class c)).
        schema[nameof(MultiInputRow.Label)].ColumnType = new KeyDataViewType(typeof(uint), (ulong)Math.Max(1, numClass));
        return ml.Data.LoadFromEnumerable(rows, schema);
    }

    /// <summary>Builds a relevance-label and query-group ML.NET data view for ranking.</summary>
    /// <param name="ml">The ML.NET context used to construct the typed data view.</param>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <returns>A data view with float32 features, relevance labels, and query-group keys.</returns>
    private static IDataView LoadRanking(MLContext ml, Dataset set)
    {
        int n = set.NumRows, d = set.NumFeatures;
        double[] label = set.GetLabelOrZeros();
        uint[] groupIds = set.RowGroupIds();
        var rows = new RankInputRow[n];
        for (int i = 0; i < n; i++)
            rows[i] = new RankInputRow { Features = set.Data[i], Label = (float)label[i], GroupId = groupIds[i] };

        var schema = SchemaDefinition.Create(typeof(RankInputRow));
        schema[nameof(RankInputRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, d);
        schema[nameof(RankInputRow.GroupId)].ColumnType = new KeyDataViewType(typeof(uint), (ulong)Math.Max(1, set.NumGroups));
        return ml.Data.LoadFromEnumerable(rows, schema);
    }

    // ---- Folding ----

    /// <summary>Selects row-based or whole-query-group cross-validation according to the training task.</summary>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <param name="params">LightGBM parameter names and values, using native LightGBM spellings.</param>
    /// <param name="nFold">The requested number of cross-validation folds.</param>
    /// <param name="shuffle">Whether to shuffle row or query-group order before assigning folds.</param>
    /// <param name="seed">The training or fold-shuffling seed, as specified by the operation.</param>
    /// <returns>Training and validation datasets for each cross-validation fold.</returns>
    private static List<(Dataset Train, Dataset Val)> BuildFolds(
        Dataset set, IReadOnlyDictionary<string, object?> @params, int nFold, bool shuffle, int seed)
    {
        var task = ResolveTask(@params, set, out _);
        if (task == LgbmTask.Ranking)
            return MakeGroupFolds(set, nFold, shuffle, seed);

        return MakeRowFolds(set.NumRows, nFold, shuffle, seed)
            .Select(f => (Subset(set, f.TrainIdx), Subset(set, f.ValIdx)))
            .ToList();
    }

    /// <summary>Copies selected rows and corresponding labels, weights, and feature metadata into a dataset.</summary>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <param name="idx">The source row indices retained in the resulting dataset, in output order.</param>
    /// <returns>The new dataset containing the selected rows in their supplied order.</returns>
    private static Dataset Subset(Dataset set, IReadOnlyList<int> idx)
    {
        var data = new float[idx.Count][];
        var label = set.Label is null ? null : new double[idx.Count];
        var weight = set.Weight is null ? null : new double[idx.Count];
        for (int i = 0; i < idx.Count; i++)
        {
            data[i] = set.Data[idx[i]];
            if (label is not null) label[i] = set.Label![idx[i]];
            if (weight is not null) weight[i] = set.Weight![idx[i]];
        }
        return new Dataset(data, label, weight, set.FeatureName);
    }

    /// <summary>Partitions row indices into complementary training and validation folds with optional seeded shuffling.</summary>
    /// <param name="n">The number of training rows used to bound leaves or construct folds.</param>
    /// <param name="nFold">The requested number of cross-validation folds.</param>
    /// <param name="shuffle">Whether to shuffle row or query-group order before assigning folds.</param>
    /// <param name="seed">The training or fold-shuffling seed, as specified by the operation.</param>
    /// <returns>Complementary training and validation row-index arrays for each fold.</returns>
    private static List<(int[] TrainIdx, int[] ValIdx)> MakeRowFolds(int n, int nFold, bool shuffle, int seed)
    {
        var order = Enumerable.Range(0, n).ToArray();
        if (shuffle)
        {
            var rng = new Random(seed);
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        var folds = new List<(int[], int[])>();
        for (int f = 0; f < nFold; f++)
        {
            var val = new List<int>();
            var train = new List<int>();
            for (int i = 0; i < n; i++)
                (i % nFold == f ? val : train).Add(order[i]);
            folds.Add((train.ToArray(), val.ToArray()));
        }
        return folds;
    }

    // Ranking folds must never split a query group, so they partition whole GROUPS (not rows) into folds.
    /// <summary>Partitions complete ranking queries so a query never spans training and validation.</summary>
    /// <param name="set">The dataset whose rows or complete groups are split.</param>
    /// <param name="nFold">The requested number of cross-validation folds.</param>
    /// <param name="shuffle">Whether to shuffle row or query-group order before assigning folds.</param>
    /// <param name="seed">The training or fold-shuffling seed, as specified by the operation.</param>
    /// <returns>Fold datasets containing disjoint complete query groups.</returns>
    /// <exception cref="NumSharp.ValueError">The ranking dataset does not provide query-group sizes.</exception>
    private static List<(Dataset Train, Dataset Val)> MakeGroupFolds(Dataset set, int nFold, bool shuffle, int seed)
    {
        int g = set.NumGroups;
        if (g == 0)
            throw new ValueError("Ranking cross-validation requires the dataset's `group` sizes.");

        var order = Enumerable.Range(0, g).ToArray();
        if (shuffle)
        {
            var rng = new Random(seed);
            for (int i = g - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        var folds = new List<(Dataset, Dataset)>();
        for (int f = 0; f < nFold; f++)
        {
            var val = new List<int>();
            var train = new List<int>();
            for (int i = 0; i < g; i++)
                (i % nFold == f ? val : train).Add(order[i]);
            val.Sort();
            train.Sort();
            folds.Add((set.SelectGroups(train), set.SelectGroups(val)));
        }
        return folds;
    }

    // ---- ILightGbmBoosterStore (model_dir persistence) ----

    /// <inheritdoc />
    /// <exception cref="System.IO.IOException">A model or metadata file cannot be read or written.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the model or metadata path is denied.</exception>
    public void SaveBooster(Booster booster, string path)
    {
        // Publish metadata last. Existing readers can finish using the previous generation.
        WriteMeta(path + MetaExt, new BoosterMeta
        {
            ModelId = SaveModel(new MLContext(), booster.Model, path),
            CurrentIteration = booster.CurrentIteration,
            BestScore = booster.BestScore.ToDictionary(
                kv => kv.Key, kv => kv.Value.ToDictionary(m => m.Key, m => m.Value)),
        });
    }

    /// <inheritdoc />
    /// <exception cref="System.IO.IOException">A model or metadata file cannot be read or written.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the model or metadata path is denied.</exception>
    /// <exception cref="System.Text.Json.JsonException">The metadata JSON is malformed or incompatible with the expected representation.</exception>
    public Booster LoadBooster(string path)
    {
        var meta = ReadMeta<BoosterMeta>(path + MetaExt);
        var model = LoadModel(new MLContext(), ModelPath(path, meta.ModelId));
        var best = meta.BestScore.ToDictionary(
            kv => kv.Key, kv => (IReadOnlyDictionary<string, double>)kv.Value);
        return new Booster(best, meta.CurrentIteration, model);
    }

    /// <inheritdoc />
    /// <exception cref="System.IO.IOException">A model or metadata file cannot be read or written.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the model or metadata path is denied.</exception>
    public void SaveCvBooster(CvBooster booster, string path)
    {
        var ml = new MLContext();
        var ids = new Guid[booster.Boosters.Count];
        try
        {
            for (int i = 0; i < ids.Length; i++)
                ids[i] = SaveModel(ml, booster.Boosters[i], FoldPath(path, i));
        }
        catch
        {
            // The new manifest has never been visible. No reader can reference these files.
            for (int i = 0; i < ids.Length; i++)
            {
                if (ModelPath(FoldPath(path, i), ids[i]) is not { } file)
                    continue;
                try { File.Delete(file); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            throw;
        }
        WriteMeta(path + CvMetaExt, new CvMeta
        {
            BestIteration = booster.BestIteration, NumFolds = ids.Length, ModelIds = ids
        });
    }

    /// <inheritdoc />
    /// <exception cref="System.IO.IOException">A model or metadata file cannot be read or written.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the model or metadata path is denied.</exception>
    /// <exception cref="System.Text.Json.JsonException">The metadata JSON is malformed or incompatible with the expected representation.</exception>
    public CvBooster LoadCvBooster(string path)
    {
        var meta = ReadMeta<CvMeta>(path + CvMetaExt);
        var ml = new MLContext();
        var models = new List<object?>();
        foreach (string? modelPath in FoldModels(path, meta))
            models.Add(LoadModel(ml, modelPath));
        return new CvBooster(models, meta.BestIteration);
    }

    /// <inheritdoc />
    public bool BoosterExists(string path)
    {
        if (File.Exists(path + MetaExt))
        {
            var meta = ReadMeta<BoosterMeta>(path + MetaExt);
            var file = ModelPath(path, meta.ModelId);
            return file is null || File.Exists(file);
        }
        return File.Exists(path + CvMetaExt)
            && FoldModels(path, ReadMeta<CvMeta>(path + CvMetaExt)).All(file => file is null || File.Exists(file));
    }

    /// <summary>Saves a model under a unique name before publishing its metadata.</summary>
    /// <param name="ml">The model serializer.</param>
    /// <param name="model">A trained model or a score-only stump.</param>
    /// <param name="path">The booster or fold path.</param>
    /// <returns>The saved generation, or an empty identifier for an intentional stump.</returns>
    private static Guid SaveModel(MLContext ml, object? model, string path)
    {
        if (model is null)
            return Guid.Empty;
        if (model is not ITransformer transformer)
            throw new ArgumentException("The model must be an ML.NET transformer.", nameof(model));
        var id = Guid.NewGuid();
        DurableFile.Publish(ModelPath(path, id)!, s => ml.Model.Save(transformer, null, s), overwrite: false);
        return id;
    }

    /// <summary>Resolves legacy optional files and current explicitly named model generations.</summary>
    /// <param name="path">The booster or fold path.</param>
    /// <param name="id">Model identifier, absent in legacy metadata.</param>
    /// <returns>A required path or null for a score-only stump.</returns>
    private static string? ModelPath(string path, Guid? id)
    {
        if (id is null)
            return File.Exists(path + ModelExt) ? path + ModelExt : null;
        return id == Guid.Empty ? null : $"{path}.{id:N}{ModelExt}";
    }

    /// <summary>Reads a saved transformer, reporting a missing required file.</summary>
    /// <param name="ml">The model serializer.</param>
    /// <param name="file">A required model file or null for a score-only stump.</param>
    /// <returns>The transformer or null for a stump.</returns>
    private static ITransformer? LoadModel(MLContext ml, string? file)
    {
        if (file is null)
            return null;
        using var stream = RetryWindow.OpenFile(file, FileMode.Open, FileAccess.Read, FileShare.Read);
        return ml.Model.Load(stream, out _);
    }

    /// <summary>Builds a culture-independent fold base name.</summary>
    /// <param name="path">Booster base path.</param>
    /// <param name="index">Zero-based fold number.</param>
    /// <returns>Fold base path.</returns>
    private static string FoldPath(string path, int index)
        => string.Create(CultureInfo.InvariantCulture, $"{path}.fold{index}");

    /// <summary>Resolves every fold from the same metadata generation.</summary>
    /// <param name="path">Booster base path.</param>
    /// <param name="meta">Published fold manifest.</param>
    /// <returns>Model paths in fold order, including null stumps.</returns>
    private static IEnumerable<string?> FoldModels(string path, CvMeta meta)
    {
        if (meta.ModelIds is not null && meta.ModelIds.Length != meta.NumFolds)
            throw new InvalidDataException("The model manifest does not match the fold count.");
        for (int i = 0; i < meta.NumFolds; i++)
            yield return ModelPath(FoldPath(path, i), meta.ModelIds?[i]);
    }

    /// <summary>Writes model-scoring metadata as a JSON sidecar.</summary>
    /// <param name="path">The model store's extensionless base path, or the concrete JSON path for metadata helpers.</param>
    /// <param name="meta">The managed metadata object serialized beside the model.</param>
    /// <exception cref="System.IO.IOException">The metadata file cannot be written.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the metadata file is denied.</exception>
    private static void WriteMeta(string path, object meta)
        => DurableFile.Publish(path, stream => JsonSerializer.Serialize(stream, meta), overwrite: true);

    /// <summary>Reads and deserializes a model-scoring JSON sidecar.</summary>
    /// <param name="path">The model store's extensionless base path, or the concrete JSON path for metadata helpers.</param>
    /// <returns>The deserialized model metadata.</returns>
    /// <typeparam name="T">The metadata DTO type expected in the JSON sidecar.</typeparam>
    /// <exception cref="NumSharp.ValueError">The metadata JSON deserializes to null.</exception>
    /// <exception cref="System.Text.Json.JsonException">The sidecar JSON is malformed or does not match the expected metadata shape.</exception>
    /// <exception cref="System.IO.IOException">The metadata file cannot be read.</exception>
    /// <exception cref="System.UnauthorizedAccessException">Access to the metadata file is denied.</exception>
    private static T ReadMeta<T>(string path)
        => JsonSerializer.Deserialize<T>(RetryWindow.Poll(() => File.ReadAllText(path), RetryWindow.FileBusy))
           ?? throw new ValueError($"The booster metadata at {path} could not be read.");

    // ---- Param access helpers ----

    /// <summary>Reads an optional numeric parameter as a double; malformed present values propagate conversion failures.</summary>
    /// <param name="p">The LightGBM parameter dictionary to query.</param>
    /// <param name="key">The native LightGBM parameter name to read.</param>
    /// <param name="value">Receives the converted numeric value, or zero when the entry is missing or null.</param>
    /// <returns>Whether a nonnull parameter was found and converted successfully.</returns>
    /// <exception cref="System.FormatException">A present parameter string cannot be parsed as the requested number.</exception>
    /// <exception cref="System.InvalidCastException">A present parameter value does not support the requested numeric conversion.</exception>
    /// <exception cref="System.OverflowException">The parameter value is outside the requested numeric type's range.</exception>
    private static bool TryDouble(IReadOnlyDictionary<string, object?> p, string key, out double value)
    {
        if (p.TryGetValue(key, out var v) && v is not null)
        {
            value = Convert.ToDouble(v, CultureInfo.InvariantCulture);
            return true;
        }
        value = 0;
        return false;
    }

    /// <summary>Reads an optional numeric parameter as an integer; malformed present values propagate conversion failures.</summary>
    /// <param name="p">The LightGBM parameter dictionary to query.</param>
    /// <param name="key">The native LightGBM parameter name to read.</param>
    /// <param name="value">Receives the converted numeric value, or zero when the entry is missing or null.</param>
    /// <returns>Whether a nonnull parameter was found and converted successfully.</returns>
    /// <exception cref="System.FormatException">A present parameter string cannot be parsed as the requested number.</exception>
    /// <exception cref="System.InvalidCastException">A present parameter value does not support the requested numeric conversion.</exception>
    /// <exception cref="System.OverflowException">The parameter value is outside the requested numeric type's range.</exception>
    private static bool TryInt(IReadOnlyDictionary<string, object?> p, string key, out int value)
    {
        if (p.TryGetValue(key, out var v) && v is not null)
        {
            value = Convert.ToInt32(v, CultureInfo.InvariantCulture);
            return true;
        }
        value = 0;
        return false;
    }

    /// <summary>Reads an optional Boolean parameter in any form that LightGBM's users write: true, 1, "true", "+".</summary>
    /// <param name="p">The LightGBM parameter dictionary to query.</param>
    /// <param name="key">The native LightGBM parameter name to read.</param>
    /// <param name="value">Receives the value, or false when the entry is missing or null.</param>
    /// <returns>Whether a nonnull parameter was found.</returns>
    /// <exception cref="System.FormatException">The text is neither a truth value nor LightGBM's <c>+</c> or <c>-</c>.</exception>
    /// <exception cref="System.InvalidCastException">The value cannot be read as a truth value.</exception>
    private static bool TryBool(IReadOnlyDictionary<string, object?> p, string key, out bool value)
    {
        value = false;
        if (!p.TryGetValue(key, out var v) || v is null)
            return false;
        value = v switch
        {
            string text when text.Trim() is "+" or "1" => true,
            string text when text.Trim() is "-" or "0" => false,
            _ => Convert.ToBoolean(v, CultureInfo.InvariantCulture),
        };
        return true;
    }

    private sealed class RegInputRow
    {
        /// <summary>The row's ordered float32 feature vector exposed to the ML.NET schema.</summary>
        public float[] Features { get; set; } = Array.Empty<float>();
        /// <summary>The training label encoded in the trainer's required scalar type.</summary>
        public float Label { get; set; }
    }

    private sealed class BinInputRow
    {
        /// <summary>The row's ordered float32 feature vector exposed to the ML.NET schema.</summary>
        public float[] Features { get; set; } = Array.Empty<float>();
        /// <summary>The training label encoded in the trainer's required scalar type.</summary>
        public bool Label { get; set; }
    }

    private sealed class MultiInputRow
    {
        /// <summary>The row's ordered float32 feature vector exposed to the ML.NET schema.</summary>
        public float[] Features { get; set; } = Array.Empty<float>();
        /// <summary>The training label encoded in the trainer's required scalar type.</summary>
        public uint Label { get; set; }
    }

    private sealed class RankInputRow
    {
        /// <summary>The row's ordered float32 feature vector exposed to the ML.NET schema.</summary>
        public float[] Features { get; set; } = Array.Empty<float>();
        /// <summary>The training label encoded in the trainer's required scalar type.</summary>
        public float Label { get; set; }
        /// <summary>The dataset's zero-based query-group identifier carried by the ML.NET ranking row.</summary>
        public uint GroupId { get; set; }
    }

    private sealed class RegOut
    {
        /// <summary>The model's predicted response or ranking score.</summary>
        public float Score { get; set; }
    }

    private sealed class BinOut
    {
        /// <summary>The predicted positive-class probability.</summary>
        public float Probability { get; set; }
    }

    private sealed class MultiOut
    {
        /// <summary>The predicted class-score vector.</summary>
        [VectorType]
        public float[] Score { get; set; } = Array.Empty<float>();
    }

    private sealed class RankOut
    {
        /// <summary>The model's predicted response or ranking score.</summary>
        public float Score { get; set; }
    }

    private sealed class BoosterMeta
    {
        /// <summary>Generation of the saved transformer. Empty denotes an intentional stump.</summary>
        public Guid? ModelId { get; set; }
        /// <summary>The boosting-round count persisted with a single fitted model.</summary>
        public int CurrentIteration { get; set; }
        /// <summary>Validation scores grouped by validation-set name and metric name.</summary>
        public Dictionary<string, Dictionary<string, double>> BestScore { get; set; } = new();
    }

    private sealed class CvMeta
    {
        /// <summary>Model generation for each fold. Legacy metadata omits this list.</summary>
        public Guid[]? ModelIds { get; set; }
        /// <summary>The boosting iteration persisted with the cross-validation models.</summary>
        public int BestIteration { get; set; }
        /// <summary>The number of fold model slots described by the metadata.</summary>
        public int NumFolds { get; set; }
    }
}
