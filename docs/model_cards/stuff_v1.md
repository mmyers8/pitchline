# Model card: Stuff+ v1

## What it does
Grades each pitch on its physical traits only, on a scale where 100 is league
average, higher is better for the pitcher, and 10 points is one standard deviation.

## Inputs
Velocity, spin rate, spin axis, horizontal and vertical movement, release height and
side, extension, and differences in velocity and movement from the pitcher's primary
fastball. Left-handers are mirrored. Location, count and batter are not used.

## Target
delta_run_exp: the change in expected runs caused by the pitch (positive = good for
the batter).

## Training and testing
- Trained on: 2024 regular season (704,241 pitches)
- Tested on: 2025 regular season (705,769 pitches)
- Scale fixed by 2024 predictions, so 2025 is graded on the 2024 curve.
- Command: uv run python -m pitchline.models train
- Full metrics: reports/stuff_v1_metrics.json

## Results on 2025
| Check | Result |
|---|---|
| Pitch-level RMSE vs league average | 0.22204 vs 0.22208 (expected: one pitch is mostly luck) |
| Stability, first half vs second half | 0.91 |
| Pitcher Stuff+ vs whiff rate (500+ pitches) | 0.45 |
| Pitcher Stuff+ vs run value prevented | 0.26 |

## Known weaknesses
- No location: a great pitch thrown down the middle still grades well.
- Pitches a pitcher rarely throws have few examples and noisy grades.
- The reference fastball is averaged over the whole season, so a pitcher who changes
  his fastball mid-season is compared against a blend of old and new.
- The target is noisy (a ball, a strike and a home run are all "the same pitch"),
  which limits how much the model can learn. See the stretch step.

## How to use it
Compare pitches of the same type, or a pitcher against himself over time. Treat grades
from under about 100 pitches as rough.

## In my own words
A coach can use Stuff+ to tell whether a pitcher's results (his own or an opponent's) come from a real change in his pitches or from luck, location and defense. Better stuff tends to produce more whiffs and fewer runs, which is why it's worth tracking. It is especially useful for measuring a change: if a coach adjusts a pitcher's arm angle, his fastball might jump a few points even before his results improve, and the same tracking can flag fatigue late in the season or progress after an injury.

I would not trust it on small samples (under about 100 pitches of a pitch type), as a measure of a pitcher's overall value, or to compare different pitch types, because it ignores location and command. A pitcher with great stuff and poor command can still get hit hard.