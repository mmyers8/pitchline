# 002: Quarantine bad pitches, reject broken batches

## Decision
Pitches that break a rule are set aside in data/quarantine/ and the rest are saved.
A batch is rejected outright if a column is missing or more than 1% of its pitches are bad.

## Alternatives considered
- Reject the whole batch on any failure: safest, but one radar glitch blocks a day of data.
- Silently drop bad rows: keeps data flowing, but hides problems and loses the evidence.

## Why
Coaches need a fresh update every morning, so a few bad readings shouldn't block it.
Keeping the bad pitches in a file means someone can review them, and the 1% limit
catches upstream failures instead of quietly saving a mostly broken batch.