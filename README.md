# makefun-roblox-radar-01

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tpl11295/makefun-roblox-radar-01/rank.svg)](https://make.fun/leaderboard/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tpl11295/makefun-roblox-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar ranks the Roblox games most likely to pass 100,000 visits within 30 days. A 120-tree depth-2 logistic gradient-boosting model (pure standard library at run time, weights in `weights.json`) scores every eligible game under 25,000 visits on 21 features — recent-visit levels, robust growth, log-trends over 7 and 14 days, one-day spikes, favorite share, session length, age, and two week-level regime stats (established-game median growth and platform drift) — and a regime rule caps the list at 0, 3, 6 or 10 picks depending on how strong the week looks. Leave-one-snapshot-out validation on the 12 practice snapshots totals 7.71/12 DCG; the fitted model passes 11 of 12 practice cases at bar 0.4 plus the worked example.

## Run it

```sh
python3 main.py [snapshot.in [answer.out]]
```

With no arguments it reads the single `*.in` file in `/input` and writes `/output/<id>.out`. Runs in ~0.1s per snapshot, deterministic, standard library only.
