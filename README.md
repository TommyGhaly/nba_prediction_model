# NBA prediction model

Three machine learning models that predict NBA games, project player stats, and update win odds after
every basket, with a dashboard that ties them together. Each model was tested once on a full season it
had never seen, and each beat a simple baseline.

| Model | Predicts | Held-out 2025-26 season | Simple baseline |
|---|---|---|---|
| **Games** | Margin and win probability | 69.4% correct, log loss 0.588 | 68.9%, 0.601 |
| **Players** | Minutes, points, rebounds, assists | Points off by 4.43, minutes by 4.59 | 4.68, 5.15 |
| **Live** | Win odds during the game | Log loss 0.429 | 0.437 |

**[Open the dashboard](https://tommyghaly.github.io/nba_prediction_model/):** picks and projections updated on GitHub about every 20 minutes on game days, live odds while my computer is running it, and a playable replay of the comeback below.

<img src="figures/live_odds_replay.png" width="640" alt="Win odds for the New York Knicks through Game 4 of the 2026 NBA Finals. They start at 56%, fall to 1% early in the fourth quarter, and end at 100% after a one-point win.">

*The live model replayed on Game 4 of the 2026 NBA Finals, a season it never trained on.*

## The dashboard

<img src="figures/dashboard.png" width="760" alt="The dashboard before Pelicans at Raptors on December 28, 2026, with the pregame pick, missing players and player projections.">

- **Before a game:** the pick, each team's chance of winning, who is out or may sit, and a projection with a
  likely range for every regular.
- **During a game:** a stock-style chart of the win odds after every score change, the plays that moved them
  most, team stats, and each player's numbers beside his projection.
- **All day:** a check of the official injury report every five minutes. Predictions are updated and logged when
  a report changes them, then scored the next day.

- **When my computer is off:** a [scheduled job](.github/workflows/update-picks.yml) keeps the public page going. It
  checks injuries, updates the picks, adds finished games and scores them. Its logs are on the
  [cloud branch](https://github.com/TommyGhaly/nba_prediction_model/tree/cloud).

## Results

**Games, 2025-26 (1,322 games, one-time test)**

| | Accuracy | Log loss | Average margin error |
|---|---|---|---|
| Always pick the home team | 55.4% | 0.6875 | 13.17 points |
| Home edge + average margin | 68.9% | 0.6005 | 11.51 points |
| **This model** | **69.4%** | **0.5884** | **11.19 points** |

The accuracy edge over the simple baseline is small. The real gain is in the probabilities: log loss
improves by 0.012 (95% range 0.004 to 0.020).

**Players, 2025-26 (28,613 player-games, one-time test, given that the player played)**

| Average error | Rolling average | This model | Improvement (95% range) |
|---|---|---|---|
| Minutes | 5.147 | **4.589** | 0.558 (0.488 to 0.640) |
| Points | 4.683 | **4.430** | 0.248 (0.213 to 0.290) |
| Rebounds | 1.927 | **1.837** | 0.088 (0.076 to 0.100) |
| Assists | 1.364 | **1.310** | 0.053 (0.045 to 0.061) |

The rolling average is the last 5 games for minutes and the last 20 for the rest, whichever was
toughest to beat in validation. Full output is in [results/](results/).

**Live win odds, 2025-26 (1,316 games, one-time test)**

| Log loss | Simple formula | This model | Picks the winner |
|---|---|---|---|
| Halftime | 0.4722 | **0.4638** | 77.3% |
| After the 3rd quarter | 0.3645 | **0.3624** | 82.8% |
| 6 minutes left | 0.2721 | **0.2696** | 86.9% |
| Every minute of every game | 0.4365 | **0.4289** | 78.5% |

The overall gain is 0.0076 (95% range 0.0038 to 0.0113). Most of it comes from weighing the lead and the
pregame prediction better. Possession, lineups, fouls and player form added a clear 0.003 on 2023-24 and
2024-25, but only 0.0014 here (95% range -0.0010 to 0.0038), so on this season alone their part could be luck.

**Live record.** Predictions are logged with a timestamp in [predictions/](predictions/) and pushed
before games start. The running score is in [results/live_record.txt](results/live_record.txt).

## How it works

1. **Data.** Every NBA box score since 1946-47 from stats.nba.com, and one official injury report
   per game day since December 2018.
2. **Features.** Season form blended with last season, Elo, rest, home edge, and the win shares
   missing because of injuries. A "questionable" player counts as partly missing, based on how often
   such players sat out in earlier seasons.
3. **Game model.** Ridge regression with 24 weights predicts the home margin, which becomes a win
   probability. Boosted trees were tried and did slightly worse.
4. **Player models.** Boosted trees predict minutes, then points, rebounds and assists per minute.
   Each projection comes with a range meant to hold 80% of results.
5. **Live odds.** Each game is rebuilt from play-by-play: score, lineups, fouls, possession and every
   player's stats. A linear model then corrects a simple random-walk formula. If the feed fails, or a
   game goes to overtime, the simple formula takes over.

![Pregame signal](figures/05_pregame_signal.png)

## Keeping the test honest

- **Split by time.** Models are tuned and compared on earlier seasons. 2025-26 stayed locked until the
  pass mark was written down, and the test scripts refuse to run twice.
- **Leakage tests.** The [tests](tests/test_pipeline.py) scramble every result from a chosen day on and
  check that no feature up to that day changes.
- **One code path.** Tonight's games go through the same feature code as the training data.
- **Reports before tip-off only.** Each past game uses the newest injury report printed before it began.

## What helped and what did not

| Idea | Outcome |
|---|---|
| Missing players, weighted by win shares | Clear gain |
| Injury reports instead of "missed the last game" | Gain, mostly when a strong player's status had just changed |
| Missing teammates, for player minutes | The largest gain of the feature groups tested |
| Minutes and win shares each team still has available, during a game | Small gain in validation, not confirmed in the final test |
| Hot or cold shooting, during a game | No measurable gain beyond the score |
| A player's record against tonight's opponent | No measurable gain |
| A player's record against top defenses and rebounders | No measurable gain |

## Run it

Python 3.13. Everything runs from the project folder.

```bash
git clone https://github.com/TommyGhaly/nba_prediction_model.git
cd nba_prediction_model
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Build everything once. The downloads are deliberately slow so the servers do not block you: allow about an
hour for the first two.

```bash
.venv/bin/python src/fetch_data.py
.venv/bin/python src/fetch_injuries.py
.venv/bin/python src/features.py
.venv/bin/python src/game_model.py
.venv/bin/python src/player_features.py
.venv/bin/python src/player_model.py
```

The live model also needs play-by-play. The quick way is to put the `cdnnba` season files from
[shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) in `data/archive/`. The first script
downloads one season from the NBA, which takes over an hour, so the second can check the archive against it.

```bash
.venv/bin/python src/play_by_play.py 2022-23
.venv/bin/python src/import_archive.py
.venv/bin/python src/live_features.py
.venv/bin/python src/live_model.py
```

Then, on a game day:

| Command | What it does |
|---|---|
| `.venv/bin/python src/dashboard.py` | Opens a page at http://127.0.0.1:8765 with all three models. It checks the injury report on demand or every 5 minutes, and replaces the next three commands. Add `--share` to feed the public page, read-only (needs `cloudflared` and `gh`; set your own repository and page address in `src/share.py`) |
| `.venv/bin/python src/tonight.py --watch` | Loads new results, scores old predictions, and updates tonight's picks as injury reports change |
| `.venv/bin/python src/player_tonight.py` | Projects tonight's players. Add team codes, such as `BOS CLE`, to show only those |
| `.venv/bin/python src/live.py --watch 30` | Live win odds, refreshed every 30 seconds |
| `.venv/bin/python src/cloud.py --snapshot` | Uploads the models and data the scheduled job starts from. Run it after training again |

The scheduled job cannot use stats.nba.com, which does not answer GitHub's servers, so `src/box_scores.py` works
out the same tables from each box score and play-by-play. Checked on 25 games, the results differed from the
NBA's by at most one possession per team, and no win probability moved by more than 0.1 points.
| `.venv/bin/python src/score.py --refresh` | Scores every logged prediction |
| `.venv/bin/python -m pytest -q` | Runs the tests (needs the downloaded data) |

## Limits

- One game is very hard to predict: results land about 14 points either side of even a good forecast.
- Player projections cover regulars and assume the player plays. His chance of sitting out is shown
  next to them.
- The live model has only been tested by replaying past games so far. The NBA feed does not flag injuries during a
  game, so a player who leaves hurt only shows up as being off the court for a long time.
- 2025-26 appeared in early exploratory charts, though no model was trained or tuned on it.
- The models are trained through 2024-25.
- There is no comparison with betting markets, which would be the toughest benchmark.

## Files

| Path | Contents |
|---|---|
| `src/fetch_data.py`, `src/fetch_injuries.py`, `src/play_by_play.py`, `src/import_archive.py` | Downloads |
| `src/features.py`, `src/availability.py`, `src/win_shares.py`, `src/injuries.py` | Pregame features |
| `src/game_model.py`, `src/evaluation.py`, `src/final_test.py` | Game model and testing |
| `src/player_features.py`, `src/player_model.py`, `src/final_test_players.py` | Player models |
| `src/tonight.py`, `src/player_tonight.py`, `src/live.py`, `src/score.py`, `src/dashboard.py` | Daily use |
| `src/build_demo.py`, `src/share.py`, `docs/` | Public page and its live feed |
| `src/game_state.py`, `src/live_features.py`, `src/live_model.py`, `src/final_test_live.py` | Live model |
| `src/visualize.py`, `src/check_data.py` | Charts and data checks |

Data comes from public NBA endpoints and, for bulk play-by-play, from shufinskiy/nba_data (Apache-2.0). This project is not affiliated with the NBA.
