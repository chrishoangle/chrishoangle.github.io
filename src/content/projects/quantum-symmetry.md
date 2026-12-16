---
title: Symmetry and degeneracy in quantum states
subtitle: How symmetry creates matching energy levels, and how breaking it splits them
order: 6
featured: false
context: Coursework · UCLA
status: Class project
dates: "2025"
summary: An interactive widget showing how symmetry creates matching energy levels in a 2D quantum well, and how stretching the well splits them apart.
stack: [Python, NumPy, SciPy, Matplotlib]
site: https://chrishoangle.github.io/symmetry_quantum/
---

## What I built

I modeled a particle in a 2D infinite potential well and showed computationally how exchange symmetry in a square well produces degenerate energy levels, and how stretching the square into a rectangle breaks that symmetry and splits them.

- Enumerated eigenstates up to a basis cutoff, sorted energy levels, and detected degenerate clusters with tolerance-based grouping
- Swept the aspect ratio to track how degenerate levels split as symmetry is broken
- Visualized the spectrum with level diagrams and splitting curves, plus an interactive widget on the project site

## Results

At an aspect ratio of 1, exchange symmetry produces degeneracy. As the well stretches, the degenerate levels split continuously, and the splitting grows with the deformation.
