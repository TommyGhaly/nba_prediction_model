"""Draw overview charts into figures/.  Usage: python src/visualize.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
BLUE, RED = "#257de0", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f4f4", "#9dc8f7", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2, "figure.dpi": 100,
})


def save(fig, name, title, subtitle):
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h))
    fig.text(0.012, 1 - 0.12 / h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.40 / h, subtitle, fontsize=10, color=MUTED, va="top")
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote figures/" + name)


def end_label(ax, s, fmt, dy=0):
    ax.plot(s.index[-1], s.iloc[-1], "o", ms=7, color=BLUE, mec="white", mew=1.5)
    ax.annotate(fmt.format(s.iloc[-1]), (s.index[-1], s.iloc[-1]), xytext=(7, dy),
                textcoords="offset points", va="center", fontweight="bold")


def all_years(x):
    """Insert missing seasons as NaN so charts show a gap instead of bridging it."""
    return x.reindex(range(x.index.min(), x.index.max() + 1))


def load():
    t = pd.read_parquet(ROOT / "data/team_games.parquet")
    a = pd.read_parquet(ROOT / "data/team_advanced.parquet")
    for d in (t, a):
        d["YEAR"] = d.SEASON.str[:4].astype(int) + 1  # label a season by its ending year
    return t, a


def home_games(t):
    """One row per game, from the home team's side.

    Neutral-site games (NBA Cup finals, Paris, Mexico City...) are listed as "@" for
    both teams from 2024-25 on; they have no home team, so they are left out.
    """
    is_home = t.MATCHUP.str.contains("vs.", regex=False)
    h = t[is_home]
    v = t[~is_home & t.GAME_ID.isin(h.GAME_ID)]
    return h.merge(v, on="GAME_ID", suffixes=("", "_AWAY"), validate="one_to_one")


def coverage(t):
    cols = ["PTS", "PLUS_MINUS", "FGM", "FTA", "PF", "FGA", "AST", "REB", "MIN",
            "OREB", "DREB", "STL", "BLK", "TOV", "FG3M", "FG3A"]
    rs = t[t.SEASON_TYPE == "Regular Season"].copy()
    rs.loc[rs.MIN == 0, "MIN"] = np.nan
    f = all_years(rs.groupby("YEAR")[cols].agg(lambda s: s.notna().mean()))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    im = ax.imshow(f.T, aspect="auto", cmap=RAMP, vmin=0, vmax=1,
                   extent=(f.index[0] - .5, f.index[-1] + .5, len(cols) - .5, -.5))
    ax.set_yticks(range(len(cols)), cols)
    ax.set_xticks(range(1950, f.index[-1] + 1, 10))
    ax.set_yticks(np.arange(-.5, len(cols)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", axis="y", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Season ending")
    cb = fig.colorbar(im, ax=ax, pad=.015, shrink=.6, format=lambda v, _: f"{v:.0%}")
    cb.outline.set_visible(False)
    save(fig, "01_data_coverage.png", "Which box-score stats exist in which season",
         "Share of regular-season team-games with a value. Pale cells are stats missing from the feed for that season.")


def trends(t, a):
    rs, ar = t[t.SEASON_TYPE == "Regular Season"], a[a.SEASON_TYPE == "Regular Season"]
    series = [("Points per team per game", rs.groupby("YEAR").PTS.mean(), "{:.0f}"),
              ("3-point attempts per team per game", rs[rs.YEAR >= 1986].groupby("YEAR").FG3A.mean(), "{:.0f}"),
              ("Points per 100 possessions", ar.groupby("YEAR").OFF_RATING.mean(), "{:.0f}"),
              ("Pace (possessions per 48 minutes)", ar.groupby("YEAR").PACE.mean(), "{:.0f}")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for ax, (name, s, fmt) in zip(axes.flat, series):
        s = all_years(s)
        ax.plot(s.index, s, color=BLUE, solid_capstyle="round")
        end_label(ax, s, fmt)
        ax.set_title(name)
        ax.margins(x=.07)
    save(fig, "02_league_trends.png", "The game keeps changing, so old seasons are not like new ones",
         "Regular-season league averages by season ending year. The last point is the season in progress.")


def home_court(g):
    rs = g[g.SEASON_TYPE == "Regular Season"]
    s = all_years(rs.groupby("YEAR").WL.agg(lambda x: (x == "W").mean() * 100))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axhline(50, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(s.index[0], 50.6, "Coin flip, 50%", color=MUTED)
    ax.plot(s.index, s, color=BLUE)
    end_label(ax, s, "{:.0f}%", dy=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Season ending")
    save(fig, "03_home_advantage.png", "Home-court advantage has shrunk",
         "Home team win rate, regular season. This is the accuracy of always picking the home team. The last point is the season in progress.")


def margins(g):
    m = g[(g.YEAR >= 1997) & (g.SEASON_TYPE == "Regular Season")].PLUS_MINUS
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(-50, 51)
    n = m.round().value_counts().reindex(x, fill_value=0) / len(m) * 100
    ax.bar(x, n, width=.75, color=BLUE)
    ax.axvline(m.mean(), color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(m.mean() + .8, n.max() * 1.04, f"Mean {m.mean():+.1f}", color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_yticks(range(int(n.max()) + 1))
    ax.set_xlabel("Home team's final margin (points)")
    ax.set_ylabel("Share of games")
    save(fig, "04_margin_distribution.png", "Single games are noisy",
         f"Home margin in {len(m):,} regular-season games since 1996-97. Standard deviation {m.std():.1f} points; "
         f"{(m.abs() <= 5).mean():.0%} were decided by 5 or fewer.")


def pregame(t):
    """Season-to-date form known BEFORE each game (shift(1) drops the game itself)."""
    r = t[(t.SEASON_TYPE == "Regular Season") & (t.YEAR >= 1997)].sort_values(["GAME_DATE", "GAME_ID"]).copy()
    by = r.groupby(["TEAM_ID", "SEASON"])
    r["GAMES"] = by.cumcount()
    r["WIN"] = (r.WL == "W").astype(float)
    r["REST"] = by.GAME_DATE.diff().dt.days.clip(upper=7)
    r["MARGIN_TD"] = by.PLUS_MINUS.transform(lambda s: s.shift(1).expanding().mean())
    r["MARGIN_L10"] = by.PLUS_MINUS.transform(lambda s: s.shift(1).rolling(10).mean())
    r["WINPCT_TD"] = by.WIN.transform(lambda s: s.shift(1).expanding().mean())
    r["EFG"] = (r.FGM + .5 * r.FG3M) / r.FGA
    r["TOV_RATE"] = r.TOV / (r.FGA + .44 * r.FTA + r.TOV)
    for c in ("EFG", "TOV_RATE", "REB"):
        r[c + "_TD"] = by[c].transform(lambda s: s.shift(1).expanding().mean())
    g = home_games(r)
    return g[(g.GAMES >= 10) & (g.GAMES_AWAY >= 10)]


def signal(t):
    g = pregame(t)
    names = {"MARGIN_TD": "Average margin, season to date", "WINPCT_TD": "Win %, season to date",
             "MARGIN_L10": "Average margin, last 10", "EFG_TD": "Effective FG %, to date",
             "REB_TD": "Rebounds, to date", "TOV_RATE_TD": "Turnover rate, to date",
             "REST": "Days of rest"}
    r = pd.Series({n: (g[c] - g[c + "_AWAY"]).corr(g.PLUS_MINUS) for c, n in names.items()})
    r = r.reindex(r.abs().sort_values().index)
    d = g.MARGIN_TD - g.MARGIN_TD_AWAY
    bins = d.groupby(pd.qcut(d, 12)).mean()
    rate = g.WIN.groupby(pd.qcut(d, 12)).mean() * 100

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    a1.axhline(50, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    a1.plot(bins, rate, "o-", color=BLUE, ms=8, mec="white", mew=1.5)
    a1.set_ylim(0, 100)
    a1.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    a1.set_title("Home win rate by pregame gap in average margin")
    a1.set_xlabel("Home minus away average margin (12 equal-size groups)")
    a2.barh(r.index, r, height=.5, color=[BLUE if v >= 0 else RED for v in r])
    for i, v in enumerate(r):
        a2.text(v + (.008 if v >= 0 else -.008), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right")
    a2.axvline(0, color=MUTED, lw=1)
    a2.grid(False)
    a2.set_xticks([])
    a2.margins(x=.16)
    a2.set_title("Correlation with final home margin")
    a2.set_xlabel("Each feature is home minus away, before tip-off")
    hit = (d > -g.PLUS_MINUS.mean()) == (g.WIN == 1)
    new = g.YEAR >= 2022
    save(fig, "05_pregame_signal.png", "Team strength before tip-off carries real signal",
         f"{len(g):,} regular-season games since 1996-97 where both teams had played at least 10. No same-game stats used.")
    print(f"baselines on those games: always home {g.WIN.mean():.1%}; "
          f"better season margin plus home edge {hit.mean():.1%}")
    print(f"since 2021-22 ({new.sum():,} games): always home {g.WIN[new].mean():.1%}; "
          f"margin plus home edge {hit[new].mean():.1%}")


def current(a):
    now = a[(a.SEASON == a.SEASON.max()) & (a.SEASON_TYPE == "Regular Season")]
    s = now.groupby("TEAM_NAME").NET_RATING.mean().sort_values()
    fig, ax = plt.subplots(figsize=(11, 8.4))
    ax.barh(s.index, s, height=.6, color=[BLUE if v >= 0 else RED for v in s])
    for i, v in enumerate(s):
        ax.text(v + (.15 if v >= 0 else -.15), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(False)
    ax.set_xticks([])
    ax.margins(x=.08, y=.01)
    save(fig, "06_current_season.png", f"{now.SEASON.iloc[0]} team strength so far",
         f"Average net rating per game (points per 100 possessions, scored minus allowed), through {now.GAME_DATE.max():%B %-d, %Y}.")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    t, a = load()
    g = home_games(t)
    coverage(t)
    trends(t, a)
    home_court(g)
    margins(g)
    signal(t)
    current(a)
