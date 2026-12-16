---
title: Rotation optimizer
subtitle: Can a solver beat a dinner schedule built by hand?
order: 5
featured: false
context: Personal
status: Public repo
dates: October 2026
summary: For an alumni dinner I co-ran, CP-SAT scored 341 vs my hand-built 309 and proved it optimal in about 0.01 s.
stack: [Python, OR-Tools CP-SAT, pytest, GitHub Actions, GitHub Pages]
metrics:
  - { value: "341 vs 309", label: "solver match score vs the schedule I built by hand" }
  - { value: "Optimal", label: "proven in about 0.01 s: score equals the solver's upper bound" }
  - { value: "3 → 2", label: "zero-match slots; 2 is the provable minimum for this data" }
repo: https://github.com/chrishoangle/rotation-optimizer
site: https://chrishoangle.github.io/rotation-optimizer
---

A scheduling tool for networking dinners. It assigns rotating hosts to seated groups so no group meets the same host twice, and maximizes how well each host's background matches each group's interests.

## Why this exists

I co-coordinated a UCLA alumni dinner with 10 career-themed host tables, 10 groups of admitted transfer students (67 admits), and 2 rounds. I built the rotation by hand. Afterward I wanted to know how good that schedule actually was, and whether a solver could do better.

## What I built

This is a solo project.

- A CP-SAT model with three hard constraints: each host sits at one table per round, each group gets one host per round, and no host–group pair repeats
- A match score for every host–group pair: the overlap (Jaccard similarity) between a host's career tags and a group's interests
- A "Plan your dinner" web app and a "Build it by hand" schedule builder on the project site
- Tests in GitHub Actions on Python 3.10 and 3.12 that check every constraint, the proven optimum, the hand schedule's score, and that the numbers on the project site match a fresh solve

## Key decisions

**An exact solver, not a heuristic.** At this size CP-SAT returns both a schedule and an upper bound. When the two are equal, the schedule is provably optimal, so there is nothing left to argue about.

**Test the write-up against the code.** CI re-solves the problem and checks the numbers published on the project site, so the write-up cannot drift from what the solver returns.

## Results

On the real dinner, the solver scored 341 against my hand schedule's 309, and proved 341 optimal. My hand schedule had three slots where a group met a host with zero overlap. The solver's has two, and a counting argument shows two is the minimum for this data.

| Rounds | Score | Bound | Proven optimal | Time (s) |
| --- | --- | --- | --- | --- |
| 1 | 193 | 193 | Yes | 0.004 |
| 2 | 341 | 341 | Yes | 0.008 |
| 3 | 442 | 442 | Yes | 0.069 |
| 4 | 497 | 526 | No | 10.0 |
| 5 | 515 | 567 | No | 10.1 |
| 10 | 542 | 1,093 | No | 10.0 |

10 hosts, 10 groups, 10-second time limit. Up to three rounds, every schedule is proven optimal in under a tenth of a second.

## What didn't work

Past three rounds, the solver stops proving optimality inside the 10-second limit. At four rounds it found 497 against a bound of 526, and the gap widens quickly: 542 against 1,093 at ten rounds.

## What I'd do next

- Run it with the next STEW coordinator for a real dinner, and find out where their RSVPs actually live
- If they live in a Google Sheet, add "Update from your Sheet": paste the current list, see what changed, and keep everyone else's seat, with no Google sign-in needed

## Changelog

| Date | Change |
| --- | --- |
| 2026-10-24 | v0.23 live on the project site |
| 2026-10-21 | First commit |
