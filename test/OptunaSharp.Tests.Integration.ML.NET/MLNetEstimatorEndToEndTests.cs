using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using AwesomeAssertions;
using Microsoft.ML;
using Microsoft.ML.Data;
using NumSharp;
using OptunaSharp.Distributions;
using OptunaSharp.Integration;
using OptunaSharp.Logging;

namespace OptunaSharp.Tests.Integration.MLNet;

/// <summary>
///     End-to-end test of the default <see cref="MLNetEstimator" /> backend for <see cref="OptunaSearchCV" />:
///     a small FastTree regression hyperparameter search on synthetic data. This is the adapter half of
///     Phase 6 — validated by running the real ML.NET stack rather than by bit-parity against Python.
/// </summary>
[TestClass]
public class MLNetEstimatorEndToEndTests
{
    private const int NumFeatures = 3;

    private sealed class RegRow
    {
        [VectorType(NumFeatures)]
        public float[] Features = default!;

        public float Label;
    }

    private static List<RegRow> GenerateData(int n)
    {
        var random = new Random(0);
        var rows = new List<RegRow>(n);
        for (int i = 0; i < n; i++)
        {
            var f = new float[NumFeatures];
            for (int j = 0; j < NumFeatures; j++)
                f[j] = (float)random.NextDouble();

            // A smooth linear target with light noise — learnable, so tuning moves R^2.
            float label = 2.0f * f[0] - 1.0f * f[1] + 0.5f * f[2] + (float)((random.NextDouble() - 0.5) * 0.1);
            rows.Add(new RegRow { Features = f, Label = label });
        }

        return rows;
    }

    [TestMethod]
    public void EndToEnd_FastTreeRegressionSearch_FitsAndPredicts()
    {
        var ml = new MLContext(seed: 0);
        IDataView data = ml.Data.LoadFromEnumerable(GenerateData(150));

        IEstimator<ITransformer> PipelineFactory(IReadOnlyDictionary<string, object?> parameters)
        {
            int numberOfLeaves = (int)(long)parameters["num_leaves"]!;
            double learningRate = (double)parameters["learning_rate"]!;
            return ml.Regression.Trainers.FastTree(
                labelColumnName: "Label",
                featureColumnName: "Features",
                numberOfLeaves: numberOfLeaves,
                numberOfTrees: 20,
                learningRate: learningRate);
        }

        double Scorer(MLContext context, ITransformer model, IDataView view)
            => context.Regression.Evaluate(model.Transform(view), labelColumnName: "Label").RSquared;

        var estimator = new MLNetEstimator(ml, data, PipelineFactory, Scorer, folds: 3, seed: 0);

        var space = new Dictionary<string, BaseDistribution>
        {
            ["num_leaves"] = new IntDistribution(4, 32),
            ["learning_rate"] = new FloatDistribution(0.05, 0.5, log: true),
        };

        var search = new OptunaSearchCV(estimator, space, nTrials: 5, randomState: 0);

        search.Fit();

        search.NTrials.Should().Be(5);
        search.NSplits.Should().Be(3);
        double.IsNaN(search.BestScore).Should().BeFalse();
        search.BestParams.Should().ContainKeys("num_leaves", "learning_rate");

        // The best estimator was refit and can predict / score.
        estimator.BestModel.Should().NotBeNull();
        estimator.Predict(data).Should().NotBeNull();
        double.IsNaN(estimator.Score(data)).Should().BeFalse();
    }

    /// <summary>Collects the library's warnings for the length of a test.</summary>
    private sealed class Warnings : ILogHandler, IDisposable
    {
        private readonly ConcurrentQueue<(string Message, Exception? Exception)> _records = new();

        /// <summary>Starts to listen.</summary>
        public Warnings() => OptunaLogging.AddHandler(this);

        /// <summary>The warnings so far, in order, with their exceptions.</summary>
        public (string Message, Exception? Exception)[] Records => _records.ToArray();

        /// <summary>Keeps a record that is a warning or worse.</summary>
        /// <param name="record">The record.</param>
        public void Emit(in LogRecord record)
        {
            if (record.Level >= LogLevel.Warning)
                _records.Enqueue((record.Message, record.Exception));
        }

        /// <summary>Stops listening.</summary>
        public void Dispose() => OptunaLogging.RemoveHandler(this);
    }

    /// <summary>
    ///     A pipeline that throws says why (ML-10 of the production review of 2026-12-25): once per trial in the log, with the
    ///     exception, and in the error that ends the search. A misspelled column used to leave "The value nan is not acceptable"
    ///     and "No trials are completed yet", and its name appeared nowhere.
    /// </summary>
    [TestMethod]
    public void APipelineThatThrows_SaysWhy()
    {
        var ml = new MLContext(seed: 0);
        IDataView data = ml.Data.LoadFromEnumerable(GenerateData(60));
        var estimator = new MLNetEstimator(ml, data,
            _ => ml.Regression.Trainers.FastTree(labelColumnName: "Labell", featureColumnName: "Features", numberOfTrees: 3),
            (context, model, view) => context.Regression.Evaluate(model.Transform(view)).RSquared, folds: 3, seed: 0);
        var search = new OptunaSearchCV(estimator,
            new Dictionary<string, BaseDistribution> { ["unused"] = new FloatDistribution(0, 1) }, nTrials: 2, randomState: 0);

        using var warnings = new Warnings();
        var error = ((Action)(() => search.Fit())).Should().Throw<ValueError>().Which;

        error.Message.Should().StartWith("No trials are completed yet. The last fold that failed: ").And.Contain("Labell");
        error.InnerException.Should().NotBeNull();
        var folds = Array.FindAll(warnings.Records, r => r.Message.Contains("folds failed"));
        folds.Should().HaveCount(2, "one line per trial, not one per fold");
        folds[0].Message.Should().StartWith("Trial 0: 3 of 3 folds failed and count as nan. 3 x ").And.Contain("Labell");
        folds[0].Exception.Should().NotBeNull("the stack trace shows where");
    }

    /// <summary>One bad fold does not end the trial: its score is left out, and the log says which reason it had.</summary>
    [TestMethod]
    public void OneFoldThatThrows_IsLeftOutAndMentioned()
    {
        var ml = new MLContext(seed: 0);
        IDataView data = ml.Data.LoadFromEnumerable(GenerateData(60));
        int calls = 0;
        var estimator = new MLNetEstimator(ml, data,
            _ => ml.Regression.Trainers.FastTree(labelColumnName: "Label", featureColumnName: "Features", numberOfTrees: 3),
            (context, model, view) => ++calls == 2
                ? throw new InvalidOperationException("the second fold has no rows")
                : context.Regression.Evaluate(model.Transform(view)).RSquared, folds: 3, seed: 0);
        var search = new OptunaSearchCV(estimator,
            new Dictionary<string, BaseDistribution> { ["unused"] = new FloatDistribution(0, 1) }, nTrials: 1, randomState: 0);

        using var warnings = new Warnings();
        search.Fit();

        double.IsNaN(search.BestScore).Should().BeFalse();
        Array.FindAll(warnings.Records, r => r.Exception is not null).Should().ContainSingle().Which.Message.Should().Be(
            "Trial 0: 1 of 3 folds failed and count as nan. 1 x InvalidOperationException: the second fold has no rows");
    }
}
