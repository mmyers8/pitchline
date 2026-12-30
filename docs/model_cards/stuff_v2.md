# Model card: Stuff+ v2

Same inputs, seasons, settings and 100-centered scale as v1 (see stuff_v1.md).
Only the training target changed.

## What changed and why
v1 learns from each pitch's actual run value, which is mostly luck: the same pitch can
be a whiff or a home run. v2 learns from the average run value of the pitch's outcome
(ball, called strike, whiff, foul, in play, hit by pitch) in that count. Those averages
come from the training days only, never from the days held back for early stopping or
from the test season. Both versions are evaluated against actual run values.

Command: uv run python -m pitchline.models train --version v2

## Results on 2025
| Check | v1 | v2 |
|---|---|---|
| Stability, first half vs second half | 0.907 | 0.950 |
| Pitcher Stuff+ vs whiff rate (500+ pitches) | 0.454 | 0.535 |
| Pitcher Stuff+ vs run value prevented | 0.256 | 0.282 |
| Pitch type Stuff+ vs whiff rate (100+ pitches) | 0.137 | 0.176 |
| Pitch type Stuff+ vs run value prevented | 0.102 | 0.081 |
| Pitch-level RMSE | 0.22204 | 0.22204 |

## Is the improvement real?
95% ranges for the pitcher-level gain, from resampling pitchers 2,000 times:

| Gain, v2 minus v1 | Tested on 2025 | Inside 2024 only |
|---|---|---|
| Whiff rate correlation | +0.02 to +0.14 | +0.09 to +0.25 |
| Run value correlation | -0.04 to +0.09 | -0.10 to +0.07 |

- Whiff rate: a real gain. It also holds inside 2024 (train before July 15, test after,
  300+ pitches), so it does not depend on having looked at 2025 first.
- Run value: no proven gain. Both ranges include zero.

## Known weaknesses
- Every ball in play in a given count is worth the same to v2, so it cannot learn which
  pitches cause weak contact. It favors swing-and-miss stuff over ground-ball stuff.
- Everything listed for v1 except the noisy target still applies, including no location.

## Which to use
v2 for questions about swing-and-miss. For run prevention, neither is proven better.
