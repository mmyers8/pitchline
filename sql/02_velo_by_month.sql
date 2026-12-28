-- League-average four-seam fastball velocity by month
SELECT date_trunc('month', game_date) AS month,
       round(avg(release_speed), 2) AS avg_ff_velo,
       count(*) AS pitches
FROM pitches
WHERE pitch_type = 'FF'
GROUP BY month
ORDER BY month;