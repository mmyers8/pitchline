# Model card: whiff rate v1

## What it does
Estimates each pitcher's whiffs per swing for each pitch type, with a 90% range.
Small samples are pulled toward the league average for that pitch type.

## Data
Trained on 2024 and tested on 2025, for 1,461 pitcher and pitch-type pairs with at
least 50 swings in 2025.

## Results (RMSE predicting 2025)
| Guess | All | Under 50 swings in 2024 |
|---|---|---|
| Raw 2024 rate | 0.093 | 0.151 |
| League average | 0.075 | 0.078 |
| Pooled estimate | 0.063 | 0.075 |

Sampler health: r-hat 1.005, 0 divergences.

## Known weaknesses
- It knows results only, not pitch shape: a new, better slider looks like the old one.
- It ignores the quality of the batters faced and the count.
- It assumes a pitcher is the same all season.

## In my own words
When a pitcher has only a few swings against a pitch, an extreme whiff rate is usually part skill and part luck. Pulling it toward the league average removes some of that luck, so it predicts next season better: a typical miss of about 6 points, compared with 9 for raw rates. As he collects more swings, his own record takes over and the pull fades to almost nothing.

Each estimate comes with a 90% range, and a wide range means we don't know yet. The model does not see the pitch's shape, its location, or changes over time, so if a pitcher truly developed a better pitch, it will be slow to believe it.