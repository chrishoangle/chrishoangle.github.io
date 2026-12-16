---
title: LLM cost analysis
subtitle: Where $62K of production LLM spend actually went
order: 2
featured: true
context: Internship · Cadence Group
status: Shipped
dates: "2026"
summary: 5 to 10% of legal cases drove 45% of $62K in LLM spend. $34K a year in projected savings, and a $5,800 spike traced to two defects.
stack: [SQL, BigQuery]
metrics:
  - { value: "$62K", label: "production usage costs analyzed" }
  - { value: "45%", label: "of spend came from 5 to 10% of legal cases" }
  - { value: "$34K", label: "projected annual savings" }
note: Internal analysis at Cadence Group Software. Details are limited for confidentiality.
---

## What I built

- SQL queries over billing and product-event data that break LLM costs down by API function
- A per-prompt view of execution time, so cost could be compared against how long each prompt ran
- A concentration analysis of spend by legal case

## Results

Across $62K in production usage costs, 5 to 10% of legal cases accounted for 45% of spend. That concentration suggests cost is driven by a small set of heavy cases rather than overall volume. The analysis projects $34K in annual savings.

Separately, a $5,800 anomaly looked like a single incident but traced to two independent defects. A single root-cause story would have fixed one and missed the other.
