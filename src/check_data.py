"""Sanity checks on the combined parquet tables.  Usage: python src/check_data.py"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
# Known regular-season game counts (shortened seasons included).
EXPECTED = {"1998-99": 725, "2011-12": 990, "2012-13": 1229, "2019-20": 1059,
            "2020-21": 1080, **{s: 1230 for s in ("2015-16", "2018-19", "2021-22", "2022-23",
                                                  "2023-24", "2024-25", "2025-26")}}

t = pd.read_parquet(DATA / "team_games.parquet")
a = pd.read_parquet(DATA / "team_advanced.parquet")
p = pd.read_parquet(DATA / "player_games.parquet")

for name, d in (("team_games", t), ("team_advanced", a), ("player_games", p)):
    print(f"{name}: {d.shape[0]:,} x {d.shape[1]}, {d.GAME_ID.nunique():,} games, "
          f"{d.GAME_DATE.min():%Y-%m-%d} to {d.GAME_DATE.max():%Y-%m-%d}")
print("\nGames by type:\n", t.groupby("SEASON_TYPE").GAME_ID.nunique().to_string())

rs = t[t.SEASON_TYPE == "Regular Season"]
counts = rs.groupby("SEASON").GAME_ID.nunique()
print("\nSeason counts differing from expected:",
      {s: (int(counts.get(s, 0)), n) for s, n in EXPECTED.items() if counts.get(s, 0) != n} or "none")
print("Seasons missing:", sorted({f"{y}-{(y+1)%100:02d}" for y in range(1946, 2027)} - set(counts.index)) or "none")

g = t.assign(home=t.MATCHUP.str.contains("vs.", regex=False)).groupby("GAME_ID")
print("Games without exactly 2 team rows:", int((g.size() != 2).sum()))
bad_home = g.home.sum().ne(1)
print("Neutral-site games (no home team listed):", int(bad_home.sum()),
      t[t.GAME_ID.isin(bad_home[bad_home].index)].groupby("SEASON").GAME_ID.nunique().to_dict())
print("Games without exactly 1 winner:", int((g.WL.apply(lambda s: (s == "W").sum()) != 1).sum()))
m = g.PTS.agg(["max", "min"])
print("Games where |PLUS_MINUS| != score margin:",
      int((g.PLUS_MINUS.max() - (m["max"] - m["min"])).abs().gt(0.01).sum()))

pp = p.groupby(["GAME_ID", "TEAM_ID"]).PTS.sum().rename("player_pts").reset_index()
j = t.merge(pp, on=["GAME_ID", "TEAM_ID"], how="left")
print(f"Team-games with no player rows: {j.player_pts.isna().sum():,}; "
      f"player points != team points: {(j.player_pts.notna() & j.player_pts.ne(j.PTS)).sum():,}")
modern = t[t.SEASON >= "1996-97"].merge(a[["GAME_ID", "TEAM_ID", "NET_RATING"]], how="left", on=["GAME_ID", "TEAM_ID"])
print("Team-games since 1996-97 missing advanced stats:", int(modern.NET_RATING.isna().sum()),
      modern[modern.NET_RATING.isna()].groupby(["SEASON", "SEASON_TYPE"]).size().to_dict())
print("\nFirst season each column is >=95% filled (regular season):")
fill = rs.drop(columns=["SEASON_TYPE"]).groupby("SEASON").agg(lambda s: s.notna().mean())
for c in fill:
    ok = fill.index[fill[c] >= .95]
    print(f"  {c:12s} {ok[0] if len(ok) else 'never'}")
