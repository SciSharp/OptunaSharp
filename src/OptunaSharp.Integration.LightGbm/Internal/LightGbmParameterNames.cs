using System;
using System.Collections.Generic;

namespace OptunaSharp.Integration.LightGbm;

/// <summary>
///     LightGBM's names for the parameters that <see cref="MlNetLightGbmTrainer" /> can act on. LightGBM accepts several
///     spellings for one option (<c>random_state</c>, <c>random_seed</c> and <c>seed</c>), and a trainer that knows only one
///     of them would leave the others without effect. Everything the table does not hold is reported to the caller instead of
///     being dropped in silence.
/// </summary>
/// <remarks>
///     The names and aliases are those of LightGBM 4.6 (<c>docs/Parameters.rst</c>), the version that ML.NET 6 brings along.
///     The tuner's own <see cref="Alias" /> handling runs before this one and covers only the parameters that are tuned.
/// </remarks>
internal static class LightGbmParameterNames
{
    // LightGBM's main name first, then its other spellings.
    private static readonly (string Name, string[] Aliases)[] Table =
    {
        // What is trained.
        ("objective", new[] { "objective_type", "app", "application", "loss" }),
        ("metric", new[] { "metrics", "metric_types" }),
        ("num_class", new[] { "num_classes" }),
        ("boosting", new[] { "boosting_type", "boost" }),
        ("data_sample_strategy", Array.Empty<string>()),
        ("num_iterations", new[]
        {
            "num_iteration", "n_iter", "num_tree", "num_trees", "num_round", "num_rounds", "nrounds", "num_boost_round",
            "n_estimators", "max_iter",
        }),
        ("early_stopping_round", new[] { "early_stopping_rounds", "early_stopping", "n_iter_no_change" }),

        // The trees.
        ("learning_rate", new[] { "shrinkage_rate", "eta" }),
        ("num_leaves", new[] { "num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes" }),
        ("max_depth", Array.Empty<string>()),
        ("min_data_in_leaf", new[] { "min_data_per_leaf", "min_data", "min_child_samples", "min_samples_leaf" }),
        ("min_sum_hessian_in_leaf",
            new[] { "min_sum_hessian_per_leaf", "min_sum_hessian", "min_hessian", "min_child_weight" }),
        ("min_gain_to_split", new[] { "min_split_gain" }),
        ("lambda_l1", new[] { "reg_alpha", "l1_regularization" }),
        ("lambda_l2", new[] { "reg_lambda", "lambda", "l2_regularization" }),

        // Sampling of rows and columns.
        ("bagging_fraction", new[] { "sub_row", "subsample", "bagging" }),
        ("bagging_freq", new[] { "subsample_freq" }),
        ("feature_fraction", new[] { "sub_feature", "colsample_bytree" }),
        ("top_rate", Array.Empty<string>()),
        ("other_rate", Array.Empty<string>()),
        ("drop_rate", new[] { "rate_drop" }),
        ("max_drop", Array.Empty<string>()),
        ("skip_drop", Array.Empty<string>()),
        ("uniform_drop", Array.Empty<string>()),
        ("xgboost_dart_mode", Array.Empty<string>()),

        // Bins and missing values.
        ("max_bin", new[] { "max_bins" }),
        ("use_missing", Array.Empty<string>()),
        ("zero_as_missing", Array.Empty<string>()),

        // Objectives.
        ("is_unbalance", new[] { "unbalance", "unbalanced_sets" }),
        ("scale_pos_weight", Array.Empty<string>()),
        ("sigmoid", Array.Empty<string>()),
        ("label_gain", Array.Empty<string>()),

        // How it runs.
        ("num_threads", new[] { "num_thread", "nthread", "nthreads", "n_jobs" }),
        ("seed", new[] { "random_seed", "random_state" }),
        ("deterministic", Array.Empty<string>()),
        ("force_col_wise", Array.Empty<string>()),
        ("force_row_wise", Array.Empty<string>()),

        // Read by the tuner and by the ranking metrics under each of their names, so they stay apart: an `ndcg_at` that became
        // an `eval_at` here would score another position than the one the tuner looks up.
        ("eval_at", Array.Empty<string>()),
        ("ndcg_at", Array.Empty<string>()),
        ("ndcg_eval_at", Array.Empty<string>()),
        ("map_at", Array.Empty<string>()),
        ("map_eval_at", Array.Empty<string>()),

        // Nothing to do for these two, and nothing lost: ML.NET keeps LightGBM silent, and every fit builds its bins anew, so
        // a filter made for another `min_data_in_leaf` never applies.
        ("verbosity", new[] { "verbose" }),
        ("feature_pre_filter", Array.Empty<string>()),
    };

    // Every spelling, the main name included -> the main name.
    private static readonly Dictionary<string, string> MainNames = BuildMainNames();

    /// <summary>Turns <see cref="Table" /> into the look-up from any accepted spelling to LightGBM's main name.</summary>
    /// <returns>The look-up; a spelling listed twice would be a mistake in the table and throws at the first use.</returns>
    /// <exception cref="System.ArgumentException">Two rows of the table share a spelling.</exception>
    private static Dictionary<string, string> BuildMainNames()
    {
        var names = new Dictionary<string, string>();
        foreach (var (name, aliases) in Table)
        {
            names.Add(name, name);
            foreach (string alias in aliases)
                names.Add(alias, name);
        }
        return names;
    }

    /// <summary>
    ///     Rewrites a caller's parameters to LightGBM's main names, so that the trainer reads each option under one name, and
    ///     lists the names the trainer cannot act on.
    /// </summary>
    /// <param name="given">The parameters as the caller or the tuner wrote them; not changed.</param>
    /// <param name="unread">
    ///     Receives every given name that is not in the table: an option ML.NET does not offer (<c>monotone_constraints</c>)
    ///     or a misspelled one. The caller has to say so to the user, or they will believe that the option was used.
    /// </param>
    /// <returns>A new dictionary with main names only. A parameter whose value is null is left out, as Python's LightGBM does.</returns>
    /// <remarks>
    ///     When one option is given under several names, LightGBM's own order decides: the main name first, then the shortest
    ///     spelling, then the first one in alphabetical order.
    /// </remarks>
    internal static Dictionary<string, object?> Resolve(
        IReadOnlyDictionary<string, object?> given, out List<string> unread)
    {
        unread = new List<string>();
        var chosen = new Dictionary<string, string>();
        foreach (var (spelling, value) in given)
        {
            if (value is null)
                continue;
            if (!MainNames.TryGetValue(spelling, out string? name))
                unread.Add(spelling);
            else if (!chosen.TryGetValue(name, out string? other) || GoesFirst(spelling, other, name))
                chosen[name] = spelling;
        }

        var resolved = new Dictionary<string, object?>(chosen.Count);
        foreach (var (name, spelling) in chosen)
            resolved[name] = given[spelling];
        return resolved;
    }

    /// <summary>LightGBM's rule for an option that is given under two names at once (<c>Config::SortAlias</c>).</summary>
    /// <param name="spelling">The spelling just met.</param>
    /// <param name="other">The spelling chosen so far.</param>
    /// <param name="name">The option's main name, which beats every alias.</param>
    /// <returns>Whether the value under <paramref name="spelling" /> counts instead of the one under <paramref name="other" />.</returns>
    private static bool GoesFirst(string spelling, string other, string name)
    {
        if (other == name)
            return false;
        if (spelling == name)
            return true;
        return spelling.Length != other.Length
            ? spelling.Length < other.Length
            : string.CompareOrdinal(spelling, other) < 0;
    }
}
