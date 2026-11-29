# Decisions

## 1. Where I’d send the technician

I’d send the technician to S04. Its temperatures look plausible, but its daily highs pull away from the network in sunshine. In the evidence summary, S04’s elevation-adjusted daily highs were about 4.4 °C above the median of the other stations in the final week. The script uses Sunday-ending UTC weeks, so the first and last bins are partial. The current flag excludes 4,032 of 6,048 temperature records (66.7%), counting the 28 flagged days at 144 readings per day. The size of the error varies with sunlight, so a fixed correction would be hard to justify.

I’d spend the first 10 minutes photographing the shield from all sides and checking the louvres, painted post and fence before moving anything. I’d book the visit near sunny midday and spend 15 minutes logging side-by-side readings with a shielded reference at the same height. I’d use the next 25 minutes to fix any obvious shielding or siting issue and repeat the comparison. In the last 10 minutes I’d check the rain funnel, which volunteers cleared on 2 April, and record what changed.

S03 comes second. Its error codes and long run at exactly 6.5 °C are easy for the checker to catch. The flags exclude 485 of 6,048 records (8.0%). The 85 °C readings suggest a probe reset or a connection problem. A technician could check the probe’s documented power-on value and see whether reseating the connector stops the spikes.

## 2. My least certain call

My least certain call is excluding S04 temperature from 15 March (the repaint date), when the effect is only clearly visible from 20 March. The maintenance log says the fence and the post holding the shield were repainted that day. Starting on 15 March takes out 28 days. Starting on 20 March would take out 23, so the conservative choice may discard five days of usable readings.

The excess shows up in sunshine, while nighttime temperatures still agree with nearby stations. At roughly the same moisture content, air that was really 4 °C warmer would be expected to show a drop of about eight percentage points in relative humidity under the conditions used for that estimate. S04 doesn’t show that drop. The widening gap over several weeks and the lack of a clear wind response leave the physical cause open. A sunny midday comparison with a shielded reference would test whether the station reads too warm.

## 3. Where the AI was wrong

An early AI pass took the median of short-window wind ratios. At about 4.3×, S07 fell into the code’s “no standard unit explains a factor of …, so exclude” branch. Ratios get unstable when winds are nearly calm. Using wind totals gave 3.68 in an intermediate pass. The final `flags.csv` reports a best fit of 3.85 and recommends multiplying by 3.6, the standard conversion from m/s to km/h. The 26 March maintenance entry records a replacement anemometer from a different brand, which helps explain the abrupt change.

The `ai_logs/` session shows Claude caught the wind-ratio issue when the estimate changed after switching to totals. Claude also wrote, “I tuned thresholds until the tests passed and silently broke the real-data result.” The scorer exposed that second mistake by checking the real pack: the S07 flag disappeared and four ordinary weather blips were flagged as faults.

## 4. Running 500 stations unattended

I’d compare stations close in distance and elevation, validate thresholds across seasons and rank alerts by data loss and whether the fault is worsening. I’d keep cheap checks for error codes and impossible values. I’d review checks that generate frequent alerts nobody acts on and keep routine weather flags out of the main queue.

I’d require approval for measurement corrections and technician dispatch. Using the repaint date to start the S04 exclusion was a conservative compromise. At scale, I’d use volunteer notes to suggest dates for review and require corroborating measurements or a reviewer’s approval before extending an exclusion.

## 5. Solar noon at S04 on 20 March 2025

1. S04 is at 105.146° W (`stations.csv`). At 4 minutes per degree, the westward delay is 105.146 × 4 = 420.584 minutes, or about 7 h 00 min 35 s.
2. Mean solar noon = 12:00 UTC + 7 h 00 min 35 s = 19:00:35 UTC.
3. The equation of time on 20 March is about −7.5 minutes (apparent minus mean solar time). Subtracting that negative offset gives 19:00:35 + 7 min 30 s = 19:08:05 UTC, or about **19:08 UTC**.

The estimate gives a reference for when the sunlight peak should occur. A shift of several hours can point to a logger clock problem, as with S06 after the battery swap.
