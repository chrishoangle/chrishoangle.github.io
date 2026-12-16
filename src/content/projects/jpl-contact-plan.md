---
title: Contact plan trade study
subtitle: Which contact plan works better for a space network link?
order: 4
featured: true
context: Internship · NASA JPL
status: Research
dates: June to August 2025
summary: One plan peaked higher but front-loaded its sends and left the end of the window idle; the other spread them out and delivered more predictably.
stack: [Python, pexpect, REST APIs, ION, Netropy, UDP]
metrics:
  - { value: "250+", label: "routing configurations compared" }
  - { value: "10 min → 30 s", label: "per-trial setup after I automated it" }
note: NASA Jet Propulsion Laboratory. Figures are from my resume.
---

Delay-tolerant networking is routing for networks where links come and go, like spacecraft passing in and out of range. I compared time-varying and maximum-bandwidth contact plans across 250+ routing configurations, and automated the multi-node test setup the comparison ran on.

## What I built

- Automated coordination of the sender, WAN emulator, and receiver with Python, pexpect, and REST APIs, which cut per-trial setup from 10 minutes to 30 seconds
- A comparison of time-varying and maximum-bandwidth contact plans across 250+ routing configurations

## Results

AlwaysMax reached higher peak throughput but front-loaded its transmissions and left the end of the contact window idle. Matching spread transmissions across the full window and delivered more predictably.

## What didn't work: the bundle-loss bug

Before any throughput number could be trusted, I had to explain why some trials lost bundles at the receiver, but not consistently.

- **Symptom:** some trials lost bundles at the receiver, so their throughput numbers could not be trusted.
- **Cause:** two problems were stacked. 50 KB bundles were fragmenting across a 1,500-byte UDP path MTU, and losing any one fragment loses the whole bundle. Leftover bundles from earlier runs were also still sitting in the queue.
- **Fix:** I reduced payloads to 1,300 bytes and cleared bundle queues between trials, so every trial started from the same conditions.
- **Lesson:** check the transport before trusting a throughput number.
