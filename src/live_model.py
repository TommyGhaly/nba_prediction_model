"""Train the live model: correct the simple formula using what is happening in the game.

The simple formula expects lead + pregame margin x share of game left. The model learns how the
rest of the game differs from that. Settings are tuned on games through 2022-23, kept whole,
then each later season is predicted from the seasons before it. 2025-26 stays untouched.

Usage: python src/live_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import evaluation as ev
import game_model as gm
from live import live_win_probability
from live_features import FEATURES, GAME_SECONDS, PLAYERS, STATE, TEAM_PLAY

ROOT = Path(__file__).resolve().parents[1]
TUNE_THROUGH, SEASONS = "2022-23", ["2023-24", "2024-25"]
RIDGE_GRID = [{"alpha": a} for a in (1, 100, 1000, 5000, 20000)]
TREE_GRID = [{"leaves": n, "trees": t} for n in (4, 8, 16) for t in (100, 250)]


GROUPS = {"ball, fouls, timeouts": STATE, "team play": TEAM_PLAY, "all player features": PLAYERS,
          "  long absences": ["absent", "minutes_left"], "  foul trouble": ["foul_trouble"],
          "  form vs normal": ["form", "star_form"], "  who is on court": ["on_court"]}


def share_left(d):
    return d.seconds_left.to_numpy(float) / GAME_SECONDS


def simple_expectation(d):
    return (d.lead + d.pregame * share_left(d)).to_numpy(float)


class LinearCorrection:
    """Each feature gets one weight that is constant and one that fades with the time left."""

    def __init__(self, features=FEATURES, alpha=100):
        self.features, self.alpha = list(features), alpha

    def table(self, d):
        t = share_left(d)[:, None]
        x = d[self.features].to_numpy(float)
        base = np.column_stack([d.lead, d.pregame]) * t
        return np.hstack([x, x * t, base, base * t])

    def fit(self, d):
        x, t = self.table(d), share_left(d)
        self.scale = x.std(0) + 1e-9
        self.model = Ridge(alpha=self.alpha, fit_intercept=False).fit(
            x / self.scale, d.home_margin - simple_expectation(d), sample_weight=1 / t / np.mean(1 / t))
        return self

    def predict(self, d):
        return self.model.predict(self.table(d) / self.scale)


class TreeCorrection:
    """Boosted trees, trained on every game from both teams' sides so neither is favored."""

    def __init__(self, features=FEATURES, leaves=8, trees=250):
        self.features, self.leaves, self.trees = list(features), leaves, trees

    def table(self, d, sign=1):
        t = share_left(d)
        return np.column_stack([t, sign * d.lead, sign * d.lead / np.sqrt(t), sign * d.pregame,
                                sign * d[self.features].to_numpy(float)])

    def fit(self, d):
        y, w = (d.home_margin - simple_expectation(d)).to_numpy(), 1 / share_left(d)
        self.model = HistGradientBoostingRegressor(
            learning_rate=.04, max_iter=self.trees, max_leaf_nodes=self.leaves, min_samples_leaf=1000,
            l2_regularization=50, early_stopping=False, random_state=0).fit(
            np.vstack([self.table(d), self.table(d, -1)]), np.concatenate([y, -y]), sample_weight=np.concatenate([w, w]))
        return self

    def predict(self, d):
        return (self.model.predict(self.table(d)) - self.model.predict(self.table(d, -1))) / 2


def fit_spread(error, t):
    """Most likely starting spread and late-game widening for errors at each share of game left."""
    best = None
    for spread in np.arange(11, 17, .25):
        for late in np.arange(0, .81, .05):
            score = -norm.logpdf(error / np.sqrt(t), scale=spread * (1 + late * (1 - t))).mean()
            if best is None or score < best[0]:
                best = score, float(spread), float(late)
    return best[1:]


def fold_corrections(d, make):
    """Predictions for each game from a model that did not see that game."""
    out = np.empty(len(d))
    for a, b in GroupKFold(5).split(d, groups=d.game_id):
        out[b] = make().fit(d.iloc[a]).predict(d.iloc[b])
    return out


def train(d, make):
    correction = fold_corrections(d, make)
    spread, late = fit_spread((d.home_margin - simple_expectation(d) - correction).to_numpy(), share_left(d))
    return {"model": make().fit(d), "spread": spread, "late": late}


def chance(bundle, d):
    expected = simple_expectation(d) + bundle["model"].predict(d)
    return live_win_probability(expected, d.seconds_left, 0, bundle["spread"], bundle["late"])


def tune(d, kind, grid):
    rows = []
    for g in grid:
        c = fold_corrections(d, lambda: kind(**g))
        spread, late = fit_spread((d.home_margin - simple_expectation(d) - c).to_numpy(), share_left(d))
        p = live_win_probability(simple_expectation(d) + c, d.seconds_left, 0, spread, late)
        rows.append({**g, "log_loss": gm.losses(d.assign(pred_win=p)).mean()})
    table = pd.DataFrame(rows).sort_values("log_loss")
    print(f"\n{kind.__name__} tuning on games through {TUNE_THROUGH}\n{table.round(5).to_string(index=False)}")
    return grid[table.index[0]]


def cross_validated(d, make):
    """Chances for each game from models that never saw it, spread included."""
    p = np.empty(len(d))
    for a, b in GroupKFold(5).split(d, groups=d.game_id):
        p[b] = chance(train(d.iloc[a].reset_index(drop=True), make), d.iloc[b])
    return p


def walk(live, make):
    """Each season's chances from a model trained on the seasons before it."""
    p = pd.Series(np.nan, live.index)
    for season in SEASONS:
        new = live.season == season
        p[new] = chance(train(live[live.season < season], make), live[new])
    return p[live.season.isin(SEASONS)]


def gain(d, old, new):
    """Log loss gained per moment, with a 95% range from resampling whole games."""
    g = pd.Series(gm.losses(d.assign(pred_win=old)) - gm.losses(d.assign(pred_win=new))).groupby(d.game_id.to_numpy()).mean().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(g), (3000, len(g)))
    return g.mean(), *np.percentile(g[pick].mean(1), [2.5, 97.5])


def main():
    live = pd.read_parquet(ROOT / "data/features/live.parquet")
    print(live.groupby("season").game_id.nunique().to_string())
    first = live[live.season <= TUNE_THROUGH].reset_index(drop=True)
    ridge, tree = tune(first, LinearCorrection, RIDGE_GRID), tune(first, TreeCorrection, TREE_GRID)

    print(f"\nCross-validated on {first.game_id.nunique()} games through {TUNE_THROUGH}: log loss gained over the simple formula")
    simple = live_win_probability(first.lead, first.seconds_left, first.pregame, first.spread)
    for name, make in (("linear", lambda: LinearCorrection(**ridge)), ("trees", lambda: TreeCorrection(**tree))):
        print("  {:15s} {:+.4f} ({:+.4f} to {:+.4f})".format(name, *gain(first, simple, cross_validated(first, make))))
    full = cross_validated(first, lambda: LinearCorrection(**ridge))
    bare = cross_validated(first, lambda: LinearCorrection([], alpha=1))
    print("  {:15s} {:+.4f} ({:+.4f} to {:+.4f})".format("rescaled only", *gain(first, simple, bare)))
    extra = [gain(first, bare, full)]
    print("  linear model without each group:")
    for name, group in GROUPS.items():
        less = cross_validated(first, lambda: LinearCorrection([f for f in FEATURES if f not in group], **ridge))
        print("    {:23s} {:+.4f} ({:+.4f} to {:+.4f})".format(name, *gain(first, less, full)))

    d = live[live.season.isin(SEASONS)]
    odds = {"simple formula": pd.Series(live_win_probability(d.lead, d.seconds_left, d.pregame, d.spread), d.index),
            "rescaled only": walk(live, lambda: LinearCorrection([], alpha=1)),
            "linear": walk(live, lambda: LinearCorrection(**ridge)),
            "trees": walk(live, lambda: TreeCorrection(**tree))}
    odds["linear + trees"] = (odds["linear"] + odds["trees"]) / 2
    print(f"\nLog loss by moment, {d.game_id.nunique()} games from {' and '.join(SEASONS)}")
    rows = {}
    for label, s in (("tip-off", 2880), ("after Q1", 2160), ("halftime", 1440), ("after Q3", 720), ("6 min left", 360),
                     ("2 min left", 120), ("30 sec left", 30), ("every moment", None)):
        at = d.seconds_left == s if s else d.seconds_left > 0
        rows[label] = {n: gm.losses(d[at].assign(pred_win=p[at])).mean() for n, p in odds.items()}
    print(pd.DataFrame(rows).T.round(4).to_string())
    print("\nLog loss gained over the simple formula (95% range)")
    for n in list(odds)[1:]:
        print("  {:15s} {:+.4f} ({:+.4f} to {:+.4f})".format(n, *gain(d, odds["simple formula"], odds[n])))
    extra.append(gain(d, odds["rescaled only"], odds["linear"]))
    print("\nLive features beyond rescaling: " + "; ".join(
        "{} {:+.4f} ({:+.4f} to {:+.4f})".format(n, *e) for n, e in zip(("cross-validated", "newer seasons"), extra)))
    extra_trees = gain(d, odds["linear"], odds["trees"])
    print("Trees beyond linear, newer seasons: {:+.4f} ({:+.4f} to {:+.4f})".format(*extra_trees))
    # Keep the simplest version unless a bigger one is better by more than luck.
    best = "rescaled only" if min(e[1] for e in extra) <= 0 else "trees" if extra_trees[1] > 0 else "linear"
    print(f"\n{best} calibration\n" + ev.calibration(d.assign(pred_win=odds[best])).round(3).to_string())

    kinds = {"rescaled only": lambda: LinearCorrection([], alpha=1), "linear": lambda: LinearCorrection(**ridge), "trees": lambda: TreeCorrection(**tree)}
    bundle = {**train(live, kinds[best]), "kind": best, "trained_through": live.season.max()}
    joblib.dump(bundle, ROOT / "models/live.joblib")
    print(f"\nSaved the {best} model: spread {bundle['spread']:.2f}, late widening {bundle['late']:.2f}")
    if best != "trees":
        m = bundle["model"]
        k = len(m.features)
        w = m.model.coef_ / m.scale
        print("\nPoints on the rest-of-game margin, per unit of each feature")
        print(pd.DataFrame({"half left": w[:k] + .5 * w[k:2 * k], "5 min left": w[:k] + 5 / 48 * w[k:2 * k]},
                           m.features).round(2).to_string() if k else "")
        lead, pre = w[2 * k:2 * k + 2] + .5 * w[2 * k + 2:]
        print(f"At halftime: each point of lead counts as {1 + .5 * lead:.2f}, of the pregame margin as {.5 + .5 * pre:.2f}")


if __name__ == "__main__":
    import live_model  # so the saved model can be loaded from other scripts
    live_model.main()
