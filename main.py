#!/usr/bin/env python3
"""Undervisited Radar: rank the games likeliest to break out.

Reads one snapshot of game records per case from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out: the eligible games (visits < 25000)
most likely to reach 100000 total visits within 30 days, likeliest first,
at most 10 of them, or an empty list when the week looks like a no-breakout
week.

Method: a regularized logistic model over per-game trajectory features
(momentum, growth, spike shape, staying power) plus platform-wide drift
features that identify the kind of week. The model was fitted offline on
the 12 public practice snapshots and its weights are frozen below. Pick
count is chosen per snapshot by maximizing the expected contest score
under the fitted probabilities; a dual-layer gate (best candidate
probability, plus platform drift combined with the top-3 probability mass)
suppresses all picks in dead weeks.
"""

import json
import math
import os

# --- frozen model parameters (fitted on the 12 practice snapshots) ---
MEANS = [4.903007, 0.670152, 0.120216, 0.046656, 6.11251, 0.205437, 0.643292,
         0.97036, 0.052467, 1.387996, 0.144649, 0.547756, 4.527256, 4.727516,
         4.624823, 0.675743, 8.060291, 3.651685, 0.409214, 0.579785, 0.350917,
         0.713214, 0.089912, -0.129697, 0.259502, 0.830897, 0.324154, 6.212052,
         0.27305]
STDS = [1.577487, 1.064003, 0.195407, 0.27024, 1.736986, 0.182625, 0.231713,
        1.099217, 0.029847, 0.767515, 0.100567, 0.369869, 1.598756, 1.571009,
        1.50224, 1.154989, 1.31499, 1.480906, 0.299962, 0.362476, 0.265911,
        0.738664, 0.194671, 1.504468, 0.219863, 0.214192, 0.062454, 0.238633,
        0.234008]
WEIGHTS = [-0.28984, 0.243182, -0.176987, -0.233639, -0.553389, 0.068949,
           0.589105, 0.154027, 0.260938, 0.247403, 0.091354, 0.264318,
           0.315554, 0.667196, 0.342438, -0.200025, 0.145834, -0.124679,
           0.440532, 0.317892, 0.423948, -0.353159, -0.239668, 0.231369,
           0.013954, 0.43153, 0.422633, -0.183355, 0.020204]
BIAS = -5.591405
# Dual-layer empty-week gate: stay silent when the best candidate is weak
# on its own, or when both the platform drift and the top of the list are
# weak together.
GATE_P1 = 0.155    # minimum top-candidate probability
GATE_MACRO = 0.010  # platform log-drift below this counts as a dead week
GATE_TOP3 = 0.36   # minimum summed probability of the top 3 in a dead-drift week

RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM_W = [0.0]
for _w in RANK_W:
    CUM_W.append(CUM_W[-1] + _w)


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        num += (x - mx) * (y - my)
        den += (x - mx) * (x - mx)
    return num / den if den else 0.0


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def base_stats(g):
    """Raw trajectory quantities for one game with 14 daily counts."""
    dv = g["daily_visits"]
    logs = [math.log1p(x) for x in dv]
    ls = slope(list(range(14)), logs)
    ls_a = slope(list(range(7)), logs[:7])
    ls_b = slope(list(range(7)), logs[7:])
    my = sum(logs) / 14
    ss_tot = sum((y - my) ** 2 for y in logs)
    ss_res = sum((y - (my + ls * (x - 6.5))) ** 2 for x, y in zip(range(14), logs))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    s14 = sum(dv)
    mean_d = s14 / 14.0
    sd_d = math.sqrt(sum((x - mean_d) ** 2 for x in dv) / 14)
    return {
        "ls": ls, "ls_a": ls_a, "ls_b": ls_b, "r2": r2,
        "s_first": sum(dv[:7]), "s_last": sum(dv[7:]), "s14": s14,
        "sd_d": sd_d, "mean_d": mean_d,
    }


def game_row(g, st, ctx):
    """The 29 model features for one eligible game."""
    dv = g["daily_visits"]
    visits = g["visits"]
    s_first = st["s_first"]
    s_last = st["s_last"]
    s14 = st["s14"]
    mean7 = s_last / 7.0
    mxv = max(dv)
    fav = g["favorites"] / max(visits, 1)
    asm = g["avg_session_min"]
    first7 = sorted(dv[:7])
    floor_lift = min(dv[-4:]) / (first7[3] + 1)
    ls_c = clip(st["ls"], -0.3, 0.6)
    return [
        math.log(max((100000 - visits) / (s_last + 1), 1e-3)),
        clip(math.log((s_last + 1) / (s_first + 1)), -2.5, 2.5),
        ls_c,
        clip(st["ls_b"] - st["ls_a"], -0.5, 0.5),
        math.log1p(s_last - max(dv[7:])),
        mxv / (s14 + 1),
        (sum(dv[-2:]) / 2.0) / (mxv + 1),
        math.log1p(min(floor_lift, 50.0)),
        clip(fav, 0.0, 0.3),
        clip(asm, 0.0, 40.0) / 10.0,
        math.log1p(asm) * fav,
        s14 / max(visits, 1),
        math.log1p(visits / max(g["days_since_release"], 1)),
        math.log1p(dv[-1]),
        math.log1p(mean7),
        ls_c * math.log1p(mean7),
        math.log1p(visits),
        math.log1p(g["days_since_release"]),
        st["r2"],
        dv.index(mxv) / 13.0,
        sum(dv[-3:]) / (s14 + 1),
        clip(st["sd_d"] / (st["mean_d"] + 1), 0.0, 3.0),
        ls_c - ctx["med_ls"],
        math.log1p(mean7) - ctx["med_log_mean7"],
        ctx["pdrift"] * 10.0,
        ctx["mean_ls_all"] * 10.0,
        ctx["frac_grow"],
        ctx["mean_top_ls"] * 10.0,
        ctx["plat_ratio"],
    ]


def predict(games):
    """Rank picks for a standard snapshot (every game has 14 daily counts)."""
    stats = [base_stats(g) for g in games]
    totals = [0] * 14
    for g in games:
        dv = g["daily_visits"]
        for d in range(14):
            totals[d] += dv[d]
    all_ls = [st["ls"] for st in stats]
    elig = [i for i, g in enumerate(games) if g["visits"] < 25000]
    ctx = {
        "pdrift": slope(list(range(14)), [math.log1p(t) for t in totals]),
        "mean_ls_all": sum(all_ls) / len(all_ls),
        "frac_grow": sum(1 for x in all_ls if x > 0.05) / len(all_ls),
        "mean_top_ls": sum(sorted(all_ls, reverse=True)[:15]) / 15.0,
        "plat_ratio": math.log((sum(totals[-3:]) / 3.0 + 1) / (sum(totals[:3]) / 3.0 + 1)),
        "med_ls": median([stats[i]["ls"] for i in elig]),
        "med_log_mean7": median([math.log1p(stats[i]["s_last"] / 7.0) for i in elig]),
    }
    scored = []
    for i in elig:
        row = game_row(games[i], stats[i], ctx)
        z = BIAS
        for j in range(29):
            z += WEIGHTS[j] * (row[j] - MEANS[j]) / STDS[j]
        p = 1.0 / (1.0 + math.exp(-clip(z, -30.0, 30.0)))
        scored.append((games[i]["id"], p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    if not scored:
        return []
    top3 = sum(p for _, p in scored[:3])
    if scored[0][1] < GATE_P1 or (ctx["pdrift"] < GATE_MACRO and top3 < GATE_TOP3):
        return []
    t_hat = sum(p for _, p in scored)
    denom_base = min(int(round(t_hat)), 10)

    def expected(k):
        m = k if k > denom_base else denom_base
        return sum(scored[i][1] * RANK_W[i] for i in range(k)) / CUM_W[m]

    # Grow the list while the expected score rises; keep growing a little
    # past the peak while the next candidate's probability is still a good
    # fraction of the running expected score (it pays for its denominator
    # share), then stop.
    k = 1
    while k < 10:
        e_now = expected(k)
        if expected(k + 1) >= e_now or scored[k][1] > 0.6 * e_now:
            k += 1
        else:
            break
    return [gid for gid, _ in scored[:k]]


def fallback(games):
    """Nonstandard snapshot (e.g. the brief's short example): name the one
    eligible game with the strongest recent days, or none."""
    best_id = None
    best_key = None
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        dv = g.get("daily_visits") or []
        if not dv:
            continue
        recent = sum(dv[-3:]) / float(len(dv[-3:]))
        key = (recent, dv[-1])
        if best_key is None or key > best_key or (key == best_key and g["id"] < best_id):
            best_key = key
            best_id = g["id"]
    return [best_id] if best_id is not None else []


def solve(games):
    standard = len(games) >= 50 and all(
        len(g.get("daily_visits") or []) == 14 for g in games)
    if standard:
        return predict(games)
    return fallback(games)


def main():
    in_dir = "/input"
    out_dir = "/output"
    if not os.path.isdir(in_dir):
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as f:
            snap = json.load(f)
        picks = solve(snap.get("games", []))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
