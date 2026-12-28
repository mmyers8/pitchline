-- Whiff rate (misses per swing) by pitch type
SELECT pitch_type,
       count(*) FILTER (WHERE description IN ('swinging_strike', 'swinging_strike_blocked')) AS whiffs,
       count(*) FILTER (WHERE description IN ('swinging_strike', 'swinging_strike_blocked',
                                              'foul', 'foul_tip', 'hit_into_play')) AS swings,
       round(100.0 * whiffs / nullif(swings, 0), 1) AS whiff_pct
FROM pitches
WHERE pitch_type IS NOT NULL
GROUP BY pitch_type
HAVING swings >= 500
ORDER BY whiff_pct DESC;