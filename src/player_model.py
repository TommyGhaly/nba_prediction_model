"""Predict each player's minutes, then points, rebounds and assists per minute, given that he plays.

Settings are tuned on 2022-23; 2023-24 and 2024-25 are each predicted from the seasons before.
2025-26 stays locked for a final test.

Usage: python src/player_model.py [--groups]   (--groups also tests what each feature group adds)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import evaluation as ev
import player_features as pf

ROOT = Path(__file__).resolve().parents[1]
TUNE = "2022-23"
WINDOW = 10  # seasons of history
GRIDS = {"MIN": [{"leaves": 31, "trees": 350}, {"leaves": 31, "trees": 700}, {"leaves": 63, "trees": 350}],
         None: [{"leaves": 12, "trees": 200}, {"leaves": 12, "trees": 350}]}
TARGETS = {"MIN": None, "PTS": "MIN", "REB": "MIN", "AST": "MIN"}  # target, and what it is divided by
GROUPS = {"teammates out": pf.TEAMMATES, "win-share lineup": pf.LINEUP, "opponent": pf.OPPONENT + pf.MATCHUP,
          "his rates": pf.RATES}
LOW, HIGH = .1, .9  # the likely range holds the middle 80%


def make(leaves, trees):
    return HistGradientBoostingRegressor(learning_rate=.05, max_iter=trees, max_leaf_nodes=leaves, min_samples_leaf=300,
                                         l2_regularization=20, early_stopping=False, random_state=0)


def fit(d, target, columns, params):
    per = TARGETS[target]
    if per is None:
        return make(**params).fit(d[columns], d[target])
    d = d[d[per] > 0]
    return make(**params).fit(d[columns], d[target] / d[per], sample_weight=d[per])


def before(d, season):
    if season >= ev.TEST:
        raise ValueError(f"{season} is held back for the final test")
    seasons = sorted(d.SEASON[d.SEASON < season].unique())[-WINDOW:]
    return d[d.SEASON.isin(seasons)]


def predict(d, seasons, target, columns, params):
    """Predictions for each season from models trained on earlier ones."""
    return pd.concat([pd.Series(fit(before(d, s), target, columns, params).predict(d.loc[d.SEASON == s, columns]),
                                d.index[d.SEASON == s]) for s in seasons])


def errors(actual, guess):
    e = guess - actual
    return e.abs().mean(), (e ** 2).mean() ** .5


def edge(d, actual, old, new):
    """How much smaller the average error is, with a 95% range from resampling game days."""
    g = ((old - actual).abs() - (new - actual).abs()).groupby(d.GAME_DATE).agg(["sum", "size"])
    pick = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
    means = g["sum"].to_numpy()[pick].sum(1) / g["size"].to_numpy()[pick].sum(1)
    return g["sum"].sum() / g["size"].sum(), *np.percentile(means, [2.5, 97.5])


def range_table(guess, actual, bins=12):
    """How far results landed from projections of each size: the 10th and 90th percentile miss."""
    d = pd.DataFrame({"guess": guess, "miss": actual - guess})
    by = d.groupby(pd.qcut(d.guess, bins, duplicates="drop"), observed=True)
    return pd.DataFrame({"guess": by.guess.mean(), "low": by.miss.quantile(LOW), "high": by.miss.quantile(HIGH)}).to_numpy()


def likely_range(table, guess):
    low, high = (guess + np.interp(guess, table[:, 0], table[:, k]) for k in (1, 2))
    return np.maximum(low, 0), high


def baselines(d, target):
    """Averages over his last 5, 10 and 20 games."""
    by = d.groupby("PLAYER_ID")[target]
    return {f"last {n}": by.transform(lambda s, n=n: s.shift(1).rolling(n, min_periods=1).mean()) for n in (5, 10, 20)}


def test_groups(d, check, full, chosen):
    print("\nHow much each group helps (extra average error without it, thousandths; * = clear of zero)")
    table = {}
    for name, group in GROUPS.items():
        columns = [c for c in pf.FEATURES if c not in group]
        table[name] = {}
        for target, per in TARGETS.items():
            less = predict(d, ev.VALIDATION, target, columns, chosen[target])
            scale = 1 if per is None else check.MIN  # judge rates with the true minutes
            gain, low, high = edge(check, check[target], less * scale, full[target] * scale)
            table[name][target] = f"{1000 * gain:+.1f}{'*' if low > 0 or high < 0 else ''}"
    print(pd.DataFrame(table).T.to_string())


def main(groups=False):
    d = pd.read_parquet(ROOT / "data/features/players.parquet")
    d = d[d.min_last.notna()].reset_index(drop=True)
    base = {t: baselines(d, t) for t in TARGETS}
    d = d[d.SEASON < ev.TEST]
    tune, check = d[d.SEASON == TUNE], d[d.SEASON.isin(ev.VALIDATION)]

    chosen, minutes, ranges, tuned = {}, None, {}, {}
    for target, per in TARGETS.items():
        table, guesses, grid = [], [], GRIDS.get(target, GRIDS[None])
        for params in grid:
            guess = predict(d, [TUNE], target, pf.FEATURES, params)
            guesses.append(guess)
            truth, w = (tune[target], None) if per is None else ((tune[target] / tune[per].where(tune[per] > 0)).fillna(0), tune[per])
            table.append({**params, "rmse": np.sqrt(np.average((guess - truth) ** 2, weights=w))})
        table = pd.DataFrame(table)
        best = int(table.rmse.idxmin())
        chosen[target] = grid[best]
        tuned[target] = guesses[best] if per is None else guesses[best] * tuned["MIN"]
        ranges[target] = range_table(tuned[target], tune[target])
        print(f"{target} tuning on {TUNE}: " + ", ".join(f"{r.leaves:.0f}/{r.trees:.0f}: {r.rmse:.5f}" for r in table.itertuples()), flush=True)

    print(f"\nValidation, {' and '.join(ev.VALIDATION)}: {len(check):,} player-games")
    full = {}
    for target, per in TARGETS.items():
        guess = predict(d, ev.VALIDATION, target, pf.FEATURES, chosen[target])
        full[target] = guess
        minutes = guess if target == "MIN" else minutes
        final = guess if per is None else guess * minutes
        rows = {n: errors(check[target], b[check.index]) for n, b in base[target].items()}
        rows["model"] = errors(check[target], final)
        best = min(base[target], key=lambda n: rows[n][0])
        print(f"\n{target}\n" + pd.DataFrame(rows, ["average error", "rmse"]).T.round(3).to_string())
        print("  better than {}: {:.3f} ({:.3f} to {:.3f})".format(best, *edge(check, check[target], base[target][best][check.index], final)))
        low, high = likely_range(ranges[target], final.to_numpy())
        inside = (check[target] >= low.round()) & (check[target] <= high.round())
        big = final > final.quantile(.8)
        print(f"  80% range held {inside.mean():.1%} of results ({inside[big].mean():.1%} for the top fifth of projections)")

    if groups:
        test_groups(d, check, full, chosen)

    models = {t: fit(d[d.SEASON.isin(sorted(d.SEASON.unique())[-WINDOW:])], t, pf.FEATURES, chosen[t])
              for t in TARGETS}
    joblib.dump({"models": models, "ranges": ranges, "columns": pf.FEATURES, "trained_through": d.SEASON.max()}, ROOT / "models/players.joblib")
    print("\nSaved models/players.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", action="store_true")
    main(parser.parse_args().groups)
