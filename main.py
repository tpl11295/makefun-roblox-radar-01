"""Undervisited Radar: rank Roblox games likely to pass 100,000 visits in 30 days.

Pure standard library. Reads one snapshot JSON and writes {"ranked": [...]}
with at most 10 eligible game ids (visits < 25000), likeliest first.

Method: a 120-tree depth-2 logistic gradient-boosting model (weights.json,
fitted on the 12 public practice snapshots) scores every eligible game on
22 features -- recent-visit levels including the peak of the last 3 days,
robust growth, log-trends, spikes, favorite share, session length, age,
and two week-level regime stats (established-game median growth and
platform drift). A week-regime rule then caps how many games are named:
0 in a dead week, 3 in a quiet week, 6 in a normal week, 10 in a viral week.

Usage: python3 main.py [input.in [output.out]]
  - input defaults to the single *.in file in /input, else stdin
  - output defaults to /output/<id>.out, else stdout
"""
import glob
import json
import math
import os
import sys


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(xs[m])
    return (xs[m - 1] + xs[m]) / 2.0


def ols_slope(vals):
    """OLS slope of vals vs day index 0..n-1."""
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    num = 0.0
    den = 0.0
    for i, v in enumerate(vals):
        dx = i - mx
        num += dx * (v - my)
        den += dx * dx
    return num / den if den else 0.0


def week_stats(games):
    """Week-regime stats.

    established = days_since_release > 60 AND visits >= 25000.
    est_med = median over established games of (mean last-7 daily /
              mean first-7 daily), skipping games with a zero first-7 mean.
    plat = (sum of last-7 daily over all games) /
           (sum of first-7 daily over all games).
    """
    ratios = []
    sum_last = 0.0
    sum_first = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        first7 = d[:7]
        last7 = d[-7:]
        sum_first += sum(first7)
        sum_last += sum(last7)
        if g.get("days_since_release", 0) > 60 and g.get("visits", 0) >= 25000:
            mf = sum(first7) / 7.0
            if mf > 0:
                ratios.append((sum(last7) / 7.0) / mf)
    est_med = median(ratios) if ratios else 1.0
    plat = (sum_last / sum_first) if sum_first > 0 else 1.0
    return est_med, plat


def game_features(g, est_med, plat):
    d = g.get("daily_visits") or []
    n = len(d)
    last7 = d[-7:]
    first7 = d[:7]
    last3 = d[-3:]
    med3 = median(last3)
    med7 = median(last7)
    last1 = d[-1] if d else 0
    mean3 = sum(last3) / len(last3) if last3 else 0.0
    nz_last7 = [v for v in last7 if v > 0]
    nz_first7 = [v for v in first7 if v > 0]
    lastnz = median(nz_last7) if nz_last7 else 0.0
    firstnz = median(nz_first7) if nz_first7 else 0.0
    rg = math.log(max(1e-6, lastnz / max(1.0, firstnz))) if firstnz > 0 else 0.0
    # Bound rg: when a game's last-7 nonzero median collapses toward zero
    # the 1e-6 floor above yields about -13.8 (z near -27), far outside
    # the fitted range (practice games sit in [-1.2, 2.6]). A hidden game
    # that died in its last week could hit that floor; clipping keeps the
    # direction (strong decline still lands in the lowest bin) while the
    # standardized value stays in a sane range. No-op on all practice data.
    rg = max(-4.0, min(4.0, rg))
    slope = ols_slope([math.log1p(v) for v in last7])
    slope14 = ols_slope([math.log1p(v) for v in d])
    spike = max(d) / max(1.0, med7) if d else 0.0
    visits = g.get("visits", 0)
    favpct = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0) / 10.0
    logage = math.log1p(g.get("days_since_release", 0))
    is_new = 1.0 if g.get("days_since_release", 0) <= 4 else 0.0
    nzfrac = (sum(1 for v in d if v > 0) / n) if n else 0.0
    logvisits = math.log1p(visits)
    logneed = math.log1p((100000 - visits) / 30.0)
    slope_new = slope * is_new
    fav_slope = favpct * slope
    nz_last3 = [v for v in last3 if v > 0]
    logmed3nz = math.log1p(median(nz_last3)) if nz_last3 else 0.0
    # Peak recent level: the median smooths a single breakout day away,
    # but a game whose last 3 days contain one very big day is showing a
    # launch spike that the median (med3) hides. log1p keeps it bounded.
    logmax3 = math.log1p(max(last3)) if last3 else 0.0
    return [1.0, math.log1p(med3), math.log1p(med7), math.log1p(last1),
            math.log1p(mean3), rg, slope, slope14, spike, favpct, sess,
            logage, is_new, nzfrac, logvisits, logneed, est_med, plat,
            slope_new, fav_slope, logmed3nz, logmax3]


def k_policy(est_med):
    if est_med < 0.90:
        return 0
    if est_med < 0.99:
        return 3
    if est_med < 1.15:
        return 6
    return 10


def score_game(feats, weights):
    """P(breakout) under the fitted GBM: sigmoid(base + lr * sum leaf values)."""
    mean = weights["mean"]
    std = weights["std"]
    z = [(f - m) / s for f, m, s in zip(feats, mean, std)]
    total = 0.0
    for (j, t, tL, tR, vals) in weights["trees"]:
        x = z[j]
        if x <= t:
            leaf = 0 if (tL is None or x <= tL) else 1
        else:
            leaf = 2 if (tR is None or x <= tR) else 3
        total += vals[leaf]
    f = weights["base"] + weights["lr"] * total
    if f >= 0:
        return 1.0 / (1.0 + math.exp(-f))
    e = math.exp(f)
    return e / (1.0 + e)


def sustain_discount(g):
    """Discount for an unsustainably steep 14-day log-growth trend.

    Picked false positives have a much steeper 14-day log slope than
    picked breakouts (median 0.36 vs 0.20 on the practice snapshots):
    a near-vertical log trend over 14 days is usually a launch spike
    that fades within days, and the fitted trees overweight it. Above
    a slope of 0.30 the probability is scaled down linearly, never
    below 0.7x, so steady growers are untouched and steep risers are
    only demoted, never removed.
    """
    d = g.get("daily_visits") or []
    if len(d) < 2:
        return 1.0
    slope14 = ols_slope([math.log1p(v) for v in d])
    if slope14 <= 0.30:
        return 1.0
    return max(0.7, 1.0 - 1.1 * (slope14 - 0.30))


def rank_snapshot(snap, weights):
    games = snap.get("games", [])
    est_med, plat = week_stats(games)
    scored = []
    for g in games:
        if g.get("visits", 0) < 25000:
            feats = game_features(g, est_med, plat)
            scored.append((score_game(feats, weights) * sustain_discount(g), g["id"]))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda p: (-p[0], p[1]))
    k = k_policy(est_med)
    return [gid for _, gid in scored[:k]]


def discover_input():
    if len(sys.argv) > 1:
        return sys.argv[1], os.path.splitext(os.path.basename(sys.argv[1]))[0]
    ins = sorted(glob.glob("/input/*.in"))
    if len(ins) == 1:
        return ins[0], os.path.splitext(os.path.basename(ins[0]))[0]
    if ins:
        return ins[0], os.path.splitext(os.path.basename(ins[0]))[0]
    return None, None


def main():
    in_path, case_id = discover_input()
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
    else:
        snap = json.load(sys.stdin)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        weights = json.load(fh)
    ranked = rank_snapshot(snap, weights)
    out_text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    elif case_id is not None and os.path.isdir("/output"):
        out_path = os.path.join("/output", case_id + ".out")
    elif case_id is not None:
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", case_id + ".out")
    else:
        out_path = None
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(out_text)
    else:
        sys.stdout.write(out_text + "\n")


if __name__ == "__main__":
    main()
