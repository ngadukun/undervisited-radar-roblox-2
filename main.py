#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox games (each with 14 daily visit counts)
and writes a ranked list of at most 10 eligible games (under 25,000 total
visits) most likely to pass 100,000 visits within the next 30 days.

Design
------
A logistic regression over 19 features scores every eligible game. Three
growth estimators separate sustained growers from one-day spikes:

* the plain OLS slope of log daily visits is spike-sensitive, so it is
  penalised (negative weight);
* the winsorised OLS slope and the Theil-Sen median pairwise slope are
  spike-robust, and carry the strongest positive weights.

New launches are scored mostly on their level (mean nonzero daily visits
against the visits still needed), flat high-quality games are not chased
(session length and favourite rate help, but a flat slope keeps the
probability low), and a platform-drift factor R (the whole snapshot's
last-day visits over its first-day visits) gates the output: in a
no-breakout week (R < 1.08) the answer is empty, and R also caps how many
picks may be listed (quiet weeks ~2, normal weeks ~6, viral weeks ~10).

The weights, means and standard deviations below were fitted on the
public practice snapshots shipped with the competition kit.

Usage: python3 -P -s main.py [input.json [output.json]]
Reads $MAKEFUN_INPUT_DIR (default /input) and writes to
$MAKEFUN_OUTPUT_DIR (default /output). No network, no third-party
packages, deterministic.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model (logistic regression, features in the order listed below).
# ---------------------------------------------------------------------------

WEIGHTS = [
    0.3149, 0.4416, 0.1692, -0.4657, -0.1929, 0.7647, 0.9569, 0.1191,
    0.2800, 0.6266, 0.2059, -0.1897, 0.2259, 0.1499, 0.2598, -0.0196,
    0.3241, -0.1495, 0.4910,
]
INTERCEPT = -5.2756

MEANS = [
    4.6971, 4.6818, 4.5933, 0.0153, 0.0146, 0.0107, 0.0073, -0.0007,
    -3.3487, -3.1138, 13.8987, 3.1408, 8.0594, 11.9316, 0.1437, -0.3263,
    0.1756, 0.5154, 1.4333,
]
SDS = [
    1.5566, 1.5892, 1.5462, 0.0869, 0.1431, 0.0641, 0.0784, 0.1082,
    1.589, 0.5999, 7.7481, 1.1051, 1.3163, 4.0278, 0.3507, 0.89,
    1.0154, 0.3631, 0.4603,
]

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
MIN_PROB = 0.10
FALLBACK_PROB = 0.08


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _ols_slope(xs, ys):
    """Least-squares slope of y against x (0 when x has no spread)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _log_slope(daily):
    """OLS slope of log(v) against day index over the days with v > 0.

    Returns 0 when fewer than three positive days exist.
    """
    points = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(points) < 3:
        return 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return _ols_slope(xs, ys)


def _theil_sen(daily):
    """Median pairwise slope of log(v) over the days with v > 0."""
    points = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(points) < 3:
        return 0.0
    slopes = []
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            dx = points[b][0] - points[a][0]
            if dx:
                slopes.append((points[b][1] - points[a][1]) / dx)
    return _median(slopes) if slopes else 0.0


def _features(game, drift):
    """Build the 19 model features for one game, in model order."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)

    nonzero = [v for v in daily if v > 0]
    nz = len(nonzero)
    mnz = _mean(nonzero)
    m3 = _mean(daily[-3:])
    m7 = _mean(daily[-7:])

    need = max((BREAKOUT_VISITS - visits) / 30.0, 1.0)
    fav_rate = favorites / visits if visits > 0 else 0.0

    s14 = _log_slope(daily)
    s7 = _log_slope(daily[-7:])

    med14 = _median(daily)
    cap = 3.0 * med14 if med14 > 0 else 0.0
    winsorised = [min(v, cap) if cap else v for v in daily]
    s_wins = _log_slope(winsorised)

    s_ts = _theil_sen(daily)

    log_mnz = math.log(max(mnz, 1.0))
    log_m3 = math.log(max(m3, 1.0))
    log_m7 = math.log(max(m7, 1.0))
    log_mnzneed = math.log(max(mnz, 1.0) / need)
    log_fav = math.log(max(fav_rate, 0.002))
    log_age60 = math.log(min(age, 60.0))
    log_visits = math.log(max(visits, 1.0))

    newlaunch = 1.0 if (age <= 5 and nz <= 5) else 0.0
    last = daily[-1] if daily else 0.0
    newl_x_lastneed = newlaunch * math.log(max(last, 1.0) / need)

    if len(daily) >= 4:
        fade_log = math.log((last + 1.0) / (_mean(daily[-4:-1]) + 1.0))
    else:
        fade_log = 0.0

    first_week_median = _median(daily[:7])
    frac_above = (
        sum(1 for v in daily[-7:] if v > first_week_median) / 7.0
        if daily
        else 0.0
    )

    return [
        log_mnz, log_m3, log_m7, s14, s7, s_wins, s_ts, s7 - s14,
        log_mnzneed, log_fav, sess, log_age60, log_visits, float(nz),
        newlaunch, newl_x_lastneed, fade_log, frac_above, drift,
    ]


def _probability(features):
    z = INTERCEPT
    for w, f, mu, sd in zip(WEIGHTS, features, MEANS, SDS):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _drift(games):
    """Platform drift: last-day visits over first-day visits, all games."""
    first = sum((g.get("daily_visits") or [0])[0] for g in games)
    last = sum((g.get("daily_visits") or [0])[-1] for g in games)
    if first <= 0:
        return 1.0
    return last / first


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift = _drift(games)
    if drift < 1.08:
        return []
    if drift < 1.30:
        maxlen = 2
    elif drift < 1.70:
        maxlen = 6
    else:
        maxlen = 10

    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_VISITS:
            continue
        gid = game.get("id")
        if gid is None:
            continue
        p = _probability(_features(game, drift))
        scored.append((-p, str(gid), p))
    scored.sort()

    picks = [gid for _neg, gid, p in scored[:maxlen] if p >= MIN_PROB]
    if not picks and scored and scored[0][2] >= FALLBACK_PROB:
        picks = [scored[0][1]]
    return picks[:10]

def _first_input_file(input_dir):
    try:
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        return None
    if not names:
        return None
    return os.path.join(input_dir, names[0])


def _write_output(path, ranked):
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        return False
    return True


def main(argv):
    input_path = None
    output_path = None
    if len(argv) > 1:
        input_path = argv[1]
    if len(argv) > 2:
        output_path = argv[2]

    if input_path is None:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        input_path = _first_input_file(input_dir)

    if output_path is None:
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        stem = "answer"
        if input_path:
            base = os.path.basename(input_path)
            stem = base[:-3] if base.endswith(".in") else os.path.splitext(base)[0]
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError:
            output_dir = "."
        output_path = os.path.join(output_dir, stem + ".out")

    ranked = []
    if input_path:
        try:
            with open(input_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank(snapshot)
        except (OSError, ValueError, TypeError, AttributeError):
            ranked = []
    _write_output(output_path, ranked)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))