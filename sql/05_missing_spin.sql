-- Data check: how many pitches are missing spin rate, by day
SELECT game_date,
       count(*) AS pitches,
       count(*) FILTER (WHERE release_spin_rate IS NULL) AS missing_spin,
       round(100.0 * missing_spin / count(*), 2) AS pct_missing
FROM pitches
GROUP BY game_date
ORDER BY pct_missing DESC
LIMIT 20;