# Undervisited Radar

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty. `main.py` (Python 3, standard library only) reads each snapshot
from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`:
the games under 25,000 visits most likely to reach 100,000 visits within
30 days, likeliest first, at most 10, or an empty list for a week that
looks like nothing breaks out.

## Method

1. **Macro module.** Platform-wide drift is computed over *all* games in
   the snapshot (big games included — they are the low-noise thermometer):
   the log-slope of total daily visits, the mean and top-end of per-game
   growth, and the platform's recent-vs-early level ratio identify the
   kind of week.
2. **Per-game model.** A regularized logistic regression over trajectory
   features of each eligible game — distance to the 100k line, week-over-week
   and log-linear growth, acceleration, spike shape (concentration,
   tail-vs-peak, floor lift), and staying power (favorites share, session
   length) — plus week-relative and macro features. Weights were fitted
   offline on the 12 public practice snapshots and are frozen in the code.
3. **Gate + dynamic truncation.** A dual-layer gate returns an empty list
   when the best candidate is weak, or when platform drift and the top-3
   probability mass are both weak (a no-breakout week). Otherwise the pick
   count is chosen per snapshot by maximizing the expected contest score
   under the fitted probabilities, so viral weeks fill all 10 slots and
   quiet weeks stop early.

The program is deterministic: same input, same output bytes, every run.
