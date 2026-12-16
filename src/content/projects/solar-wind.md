---
title: Solar wind storm detection
subtitle: Does machine learning beat a simple baseline when alerts are expensive?
order: 3
featured: true
context: Personal
status: Public repo
dates: August 2026 to present
summary: At equal alert budgets, the baseline's +0.141 precision lead over Isolation Forest shrank to +0.048, within noise.
stack: [Python, NumPy, SciPy, pandas, scikit-learn, GitHub Actions]
metrics:
  - { value: "66.1%", label: "recall: 162 of 245 storm hours" }
  - { value: "1,172", label: "of 3,696 hours flagged" }
  - { value: "15.6%", label: "quiet-time false alarms, averaged across five storm windows" }
repo: https://github.com/chrishoangle/space-weather-anomaly-detection
---

I built two data pipelines over 3,696 hours of NASA and NOAA solar wind data (plasma speed, density, and temperature, plus interplanetary magnetic field strength), and benchmarked anomaly detectors at matched alert budgets so alert volume could not decide the comparison.

## Why this exists

Rare events break the usual leaderboard. A detector can post high recall just by alerting often, and an operator stops trusting it. I wanted a comparison where alert volume could not decide the winner.

## What I built

This is a solo project; I wrote all of it.

- Two data pipelines that process 3,696 hours of NASA and NOAA solar wind plasma and interplanetary magnetic field data
- Two detectors behind one shared interface: a 3-sigma statistical process control baseline and an Isolation Forest
- A benchmark of each detector against documented geomagnetic storm periods
- A re-evaluation of every comparison at matched alert budgets

## Key decisions

**Compare at matched alert budgets.** An operator does not pick a threshold; they pick how many alerts a team can triage, so I compared detectors at the same alert budget. Full precision-recall curves would have been better in principle, but my export only shipped yes/no decisions at the time. Matched recall could not work because event recall was saturated for every configuration. Tuning each detector to its own best F1 would have tuned on the evaluation set, which with five storm windows is overfitting.

## Results

The highest-recall configuration reached 66.1% recall, but at a 15.6% false-alarm rate. Ranked by recall alone it looks like the best detector; in practice it is likely the first one an operator would mute. That is why the comparison uses matched alert budgets instead of recall.

## What didn't work

My first comparisons let detectors run at different alert volumes, so part of each difference measured how often a detector fired rather than how well it detected.

At default thresholds, the 3-sigma SPC baseline beat the Isolation Forest on precision by +0.141 (p = 0.013). At matched alert budgets the gap fell to +0.048 (p = 0.306), which is within noise across five storm windows. I kept both numbers because the correction is the result.

## What I'd do next

- **Add Bz, or a solar wind coupling function.** Southward interplanetary magnetic field is the controlling parameter for storms, and the current features leave it out even though the loader already requests it. This is the one change that could move the conclusions.
- **Write the concept of operations:** what decision an alert triggers, and how a false alarm costs compared with a missed storm. That cost ratio says where to sit on the precision-recall curve.

## Changelog

| Date | Change |
| --- | --- |
| 2026-10-19 | Project site redesigned for recruiting |
| 2026-08-04 | Pipeline went live with its first unattended run |
| 2026-08-03 | First commit; CI matrix and scheduled detection job added |
