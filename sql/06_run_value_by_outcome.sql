-- Which way does delta_run_exp point? Average run value of a pitch by what happened.
SELECT description,
       round(avg(delta_run_exp), 3) AS avg_run_value,
       count(*) AS pitches
FROM pitches
GROUP BY description
ORDER BY pitches DESC
LIMIT 6;