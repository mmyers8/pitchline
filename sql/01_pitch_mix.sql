-- Share of each pitch type for every pitcher with at least 200 pitches
SELECT player_name, pitch_type,
       count(*) AS pitches,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY pitcher), 1) AS pct
FROM pitches
WHERE pitch_type IS NOT NULL
GROUP BY pitcher, player_name, pitch_type
QUALIFY sum(count(*)) OVER (PARTITION BY pitcher) >= 200
ORDER BY player_name, pitches DESC;