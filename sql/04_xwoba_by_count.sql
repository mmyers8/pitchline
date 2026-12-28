-- Expected wOBA on balls in play, by ball-strike count
SELECT balls || '-' || strikes AS count,
       round(avg(estimated_woba_using_speedangle), 3) AS xwoba_on_contact,
       count(*) AS balls_in_play
FROM pitches
WHERE estimated_woba_using_speedangle IS NOT NULL
GROUP BY balls, strikes
ORDER BY balls, strikes;