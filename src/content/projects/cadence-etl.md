---
title: Cadence data pipeline
subtitle: Billing, product, and usage data into BigQuery, checked before anyone uses it
order: 1
featured: true
context: Internship · Cadence Group
status: Shipped
dates: April to November 2026
summary: Replaced a report run by hand in SQL. 11 Cloud Run Jobs and 29 automated checks move 968K+ rows a day into BigQuery.
stack: [BigQuery, Cloud Run, Cloud Scheduler, Supabase, PostHog, SQL, Python]
metrics:
  - { value: "968K+", label: "rows into BigQuery every day" }
  - { value: "11", label: "Cloud Run Jobs I built, on daily, weekly, and monthly schedules" }
  - { value: "29", label: "automated checks before delivery" }
note: Internal system at Cadence Group Software. Details are limited for confidentiality; no screenshots, internal names, or customer data.
---

## Why this exists

Billing, product, and usage data lived in three separate sources: billing exports, Supabase metadata, and PostHog events. The report was run by hand in SQL.

## What I built

I built the scheduled jobs, the validation checks, and the reports and dashboard downstream of BigQuery. A teammate owns the nightly Supabase sync the pipeline reads from; I patched it but did not own it.

- Ingestion from billing exports, Supabase metadata, and PostHog events into BigQuery, at 968K+ rows a day
- 11 Cloud Run Jobs orchestrated through Cloud Scheduler on daily, weekly, and monthly schedules
- Retry policies, freshness checks, and log-based alerts that monitor every pipeline run
- 29 automated checks that detect data quality issues before delivery

## Results

The report no longer depends on someone running SQL by hand. The pipeline ingests 968K+ rows a day across 11 Cloud Run Jobs, and every delivery passes through 29 automated checks first.
