# Regenerates lightgbm_adapter.json: what Python's LightGBM scores for parameters that OptunaSharp's default trainer
# (MlNetLightGbmTrainer) passes on to ML.NET's LightGBM. Both sides run the same native library, so a parameter that arrives gives
# the same trees and the same score up to the float32 of ML.NET's predictions; one that is dropped, misread or left at ML.NET's own
# default does not.
#
# Prereqs: pip install "lightgbm==4.6.0" numpy   (4.6.0 is the native library that Microsoft.ML.LightGbm 6.0.0 brings along;
#          after a bump of that package, take its LightGBM version here and in LightGbmAdapterParityTests)
# Run:     python gen_lightgbm_adapter_oracle.py   (writes lightgbm_adapter.json next to this file)
import json
import os

import lightgbm as lgb
import numpy as np

ROWS, VALID, COLUMNS = 600, 200, 5


def numbers(count, seed):
    """A linear congruential generator: the same doubles in Python and C#, without a table in the oracle."""
    out, state = np.empty(count), seed
    for i in range(count):
        state = (state * 1103515245 + 12345) % 2147483648
        out[i] = state / 2147483648.0
    return out


def data(kind):
    """The features as float32, as ML.NET has them, and a target that a tree can learn but not perfectly."""
    n = ROWS + VALID
    u = numbers(n * (COLUMNS + 1), 7).reshape(n, COLUMNS + 1)
    x, noise = u[:, :COLUMNS].astype(np.float32), u[:, COLUMNS]
    signal = 3.0 * x[:, 0].astype(float) - 2.0 * x[:, 1].astype(float) * x[:, 2].astype(float) + 0.5 * noise
    if kind == "regression":
        return x, signal
    if kind == "binary":
        return x, (signal > 1.9).astype(float)
    if kind == "signs":  # -1 and +1
        return x, np.where(signal > 1.9, 1.0, -1.0)
    return x, np.digitize(signal, [0.7, 1.5, 2.2]).astype(float)  # four classes or grades of relevance


def case(name, kind, metric, rounds=25, **params):
    x, y = data(kind)
    # ML.NET always passes a seed, and the trainer's default is 0; one thread keeps the sums in the same order.
    given = dict(params)
    full = {"num_threads": 1, "verbosity": -1, "metric": metric, **given}
    if "random_state" not in given:
        full["seed"] = 0
    group = dict(group=[20] * (ROWS // 20)) if kind == "ranking" else {}
    valid_group = dict(group=[20] * (VALID // 20)) if kind == "ranking" else {}
    train = lgb.Dataset(x[:ROWS], y[:ROWS], **group)
    valid = lgb.Dataset(x[ROWS:], y[ROWS:], reference=train, **valid_group)
    booster = lgb.train(full, train, rounds, valid_sets=[valid])
    (scores,) = booster.best_score.values()
    kept = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
    (score,) = [v for k, v in scores.items() if k == metric or k == f"{metric}@{params.get('eval_at', [0])[0]}"]
    return dict(name=name, kind=kind, metric=metric, rounds=rounds, params=given, score=score, kept=kept)


R, B, M, L = (dict(objective=o) for o in ("regression", "binary", "multiclass", "lambdarank"))
M["num_class"] = 4
cases = [
    # Nothing given: LightGBM's own defaults have to hold, not ML.NET's.
    case("defaults", "regression", "l2", **R),
    case("binary defaults", "binary", "binary_logloss", **B),
    case("multiclass defaults", "classes", "multi_logloss", **M),
    case("ranking defaults", "ranking", "ndcg", **L, eval_at=[5]),
    # One at a time, under one of its names each.
    case("learning rate", "regression", "l2", **R, eta=0.3),
    case("leaves", "regression", "l2", **R, max_leaves=7),
    case("depth", "regression", "l2", **R, max_depth=2),
    case("rows per leaf", "regression", "l2", **R, min_data_in_leaf=80),
    case("hessian per leaf", "binary", "binary_logloss", **B, min_child_weight=20.0),
    case("gain to split", "regression", "l2", **R, min_split_gain=5.0),
    case("l1", "regression", "l2", **R, reg_alpha=30.0),
    case("l2", "regression", "l2", **R, reg_lambda=30.0),
    case("bins", "regression", "l2", **R, max_bins=8),
    case("bagging", "regression", "l2", **R, subsample=0.5, subsample_freq=1),
    case("columns", "regression", "l2", **R, colsample_bytree=0.4),
    case("another seed", "regression", "l2", **R, colsample_bytree=0.4, random_state=11),
    case("rounds in the parameters", "regression", "l2", **R, n_estimators=5),
    case("dart", "regression", "l2", **R, boosting="dart"),
    case("dart with its options", "regression", "l2", **R, boosting_type="dart", rate_drop=0.3, max_drop=3, skip_drop=0.2,
         uniform_drop=True, xgboost_dart_mode=True),
    case("goss", "regression", "l2", **R, data_sample_strategy="goss", top_rate=0.3, other_rate=0.2),
    case("goss, the older name", "regression", "l2", **R, boosting="goss"),
    case("unbalanced", "binary", "binary_logloss", **B, is_unbalance=True),
    case("weight of the positive class", "binary", "binary_logloss", **B, scale_pos_weight=4.0),
    case("sigmoid", "binary", "binary_logloss", **B, sigmoid=2.0),
    case("labels -1 and +1", "signs", "binary_logloss", **B),
    case("area under the curve", "signs", "auc", **B),
    # The error, not the log loss: ML.NET scales the classes' probabilities to a sum of 1, LightGBM leaves them as they are.
    case("one against the rest", "classes", "multi_error", objective="multiclassova", num_class=4),
    case("gains of the labels", "ranking", "ndcg", **L, eval_at=[5], label_gain=[0, 1, 5, 30]),
    # Early stopping, watching the metric that is optimized.
    case("early stopping", "regression", "l2", rounds=400, **R, early_stopping_round=5, learning_rate=0.3),
    case("early stopping, binary", "binary", "auc", rounds=400, **B, n_iter_no_change=5, learning_rate=0.3),
    case("early stopping, classes", "classes", "multi_error", rounds=400, **M, early_stopping_rounds=4, learning_rate=0.3),
]

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lightgbm_adapter.json")
with open(out, "w", newline="\n") as f:
    json.dump(dict(lightgbm=lgb.__version__, rows=ROWS, valid=VALID, columns=COLUMNS, cases=cases), f, indent=1)
    f.write("\n")
for c in cases:
    print(f"{c['name']:<30} {c['metric']:<15} {c['score']:.9f}  {c['kept']} rounds")
