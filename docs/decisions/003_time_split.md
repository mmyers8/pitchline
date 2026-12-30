# 003: Validate the Stuff+ model on a later season

## Decision
Train on the 2024 season and test once on 2025. Inside 2024, the last 30 days are
held back to decide when to stop adding trees (early stopping).

## Alternatives considered
- Random train/test split of pitches: the same pitcher's same pitch, thrown the same
  week, lands on both sides, so the model is graded on pitches it has nearly seen.
  Scores look better than they will be in real use.
- Cross-validation with TimeSeriesSplit inside 2024: good for tuning, and the next
  step if we tune more settings. Not needed for one early-stopping decision.

## Why
The model will always be trained on the past and used on the future. Testing on a
later season measures exactly that, including changes between seasons
(new pitchers, pitchers who changed their arsenal, ball and rule changes).

## What would change this
If we grade draft prospects or minor leaguers, the question becomes "does it work
on pitchers it has never seen?", and we would also split by pitcher (GroupKFold).