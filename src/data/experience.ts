import type { Photo } from './community';

export interface Job {
  company: string;
  role: string;
  dates: string;
  location: string;
  outcome: string;
  bullets: string[];
  stack?: string[];
  link?: { href: string; label: string };
  highlight?: boolean;
  photos?: Photo[]; // slideshow, shown on the Experience page only
}

export const jobs: Job[] = [
  {
    company: 'Cadence Group Software',
    role: 'Data Analyst Intern',
    dates: 'April to November 2026',
    location: 'Remote',
    outcome: 'Built the ETL pipeline moving 968K+ rows a day into BigQuery, with 11 Cloud Run Jobs and 29 automated checks.',
    highlight: true,
    bullets: [
      'Built an ETL pipeline that ingests 968K+ rows daily from billing exports, Supabase metadata, and PostHog events into BigQuery, with 29 automated checks that detect data quality issues before delivery.',
      'Built and orchestrated 11 Cloud Run Jobs through Cloud Scheduler on daily, weekly, and monthly schedules, with retry policies, freshness checks, and log-based alerts.',
      'Queried billing and product-event data in SQL to analyze LLM costs by API function and execution time for individual prompts.',
      'Analyzed $62K in production usage costs: 5 to 10% of legal cases drove 45% of spend. Projected $34K in annual savings and traced a $5,800 anomaly to two independent defects.',
    ],
    stack: ['BigQuery', 'Cloud Run', 'Cloud Scheduler', 'Supabase', 'PostHog', 'SQL', 'Python'],
    link: { href: '/projects/cadence-etl', label: 'Read the project write-up' },
  },
  {
    company: 'NASA Jet Propulsion Laboratory',
    role: 'Telecommunications Engineer Intern',
    dates: 'June to August 2025',
    location: 'Pasadena, CA',
    outcome: 'Compared contact plans across 250+ routing configurations; cut per-trial setup from 10 minutes to 30 seconds.',
    highlight: true,
    bullets: [
      'Compared time-varying and maximum-bandwidth contact plans across 250+ routing configurations. One plan reached higher peak throughput but left the end of each contact window idle; the other delivered more predictably.',
      'Built a 3-node delay-tolerant networking test bed (sender, WAN emulator, receiver) with a throughput profile scaling between 100 Kbps and 2 Mbps to model orbital telemetry links.',
      'Automated sender, WAN emulator, and receiver coordination with Python, pexpect, and REST APIs, cutting per-trial setup from 10 minutes to 30 seconds.',
      'Diagnosed receiver losses caused by 50 KB bundles fragmenting across a 1,500-byte UDP path MTU; reduced payloads to 1,300 bytes and cleared bundle queues between trials.',
    ],
    stack: ['Python', 'pexpect', 'REST APIs', 'ION', 'Netropy', 'UDP'],
    link: { href: '/projects/jpl-contact-plan', label: 'Read the project write-up' },
  },
  {
    company: 'Glenair',
    role: 'Test Engineer Intern',
    dates: 'June to August 2024',
    location: 'Los Angeles, CA',
    outcome: 'Built an uncertainty budget covering 224 instruments against the 4:1 minimum test uncertainty ratio.',
    bullets: [
      'Verified DC voltage accuracy across 53 Fluke 87V multimeters and 51 test points against a Fluke 5560A reference, achieving a 50:1 test uncertainty ratio for every measurement.',
      'Developed an uncertainty budget covering 224 instruments, verified compliance with the minimum 4:1 test uncertainty ratio, and documented a repeatable calibration protocol.',
      'Calculated Type A uncertainty for humidity-chamber temperature, analyzing 150 measurement sets across three temperatures.',
      'Verified temperature uniformity in a thermal shock chamber (−75 °C to +210 °C) against the ±1.5 °C datasheet specification.',
    ],
  },
  {
    company: 'Advanced Space Systems Laboratory, UCLA',
    role: 'Researcher',
    dates: 'December 2022 to June 2026',
    location: 'Los Angeles, CA',
    outcome: 'C++ firmware and MATLAB models for a 4 kV elastomer actuator; presented at the 2025 APS March Meeting.',
    bullets: [
      'Developed C++ firmware for multi-channel pulse-width modulation on an embedded microcontroller to control a 4 kV elastomer actuator.',
      'Validated MATLAB actuator models against measured 8 to 12% strain and 2.3% hysteresis; presented at the 2025 APS March Meeting, with a manuscript under peer review.',
      'Measured 3D surface deflection of translucent soft actuators for solar sail systems in a NASA-funded project, using laser displacement sensors and opaque markers where lidar scanning failed.',
      'Supported 18 device demonstrations involving titanium exfoliation on silicon substrates for 2D materials research.',
    ],
    photos: [
      { src: '/photos/space-lab/aps-poster.webp', width: 1600, height: 1177, caption: 'Presenting our poster at the 2025 APS March Meeting', alt: 'Christopher Le in a suit standing beside a research poster titled Temporal 3D Mapping of Deforming Translucent Surfaces' },
      { src: '/photos/space-lab/xy-stage.webp', slide: true, width: 1600, height: 899, caption: 'XY stage and laser scanner: assembled cage and 3D-printed laser brackets', alt: 'Slide showing a 600 by 600 by 400 aluminum-frame cage on a lab bench and two orange 3D-printed brackets. Text: assembled cage; designed and printed 3 versions of brackets for laser' },
      { src: '/photos/space-lab/power-controller.webp', slide: true, width: 1600, height: 897, caption: 'Power controller: output terminals, printed base board, soldered sockets and resistors', alt: 'Slide showing an enclosure with two circuit boards on orange 3D-printed base boards and a row of ten red and black output terminals. Text: added output terminals; redesigned and printed base board; soldered sockets and resistors' },
    ],
  },
];

export const education: { school: string; degree: string; minors?: string; dates: string }[] = [
  { school: 'Georgia Institute of Technology', degree: 'M.S. Analytics (part-time)', dates: 'August 2026 to May 2028 (expected)' },
  { school: 'University of California, Los Angeles', degree: 'B.S. Physics, B.S. Applied Mathematics, B.S. Statistics and Data Science', minors: 'Film, Television & Digital Media; Atmospheric & Oceanic Sciences', dates: 'September 2022 to June 2026' },
];

export const skills = [
  { group: 'Data', items: 'SQL, BigQuery, Cloud Run, Cloud Scheduler, ETL pipelines, data validation, Supabase, PostHog' },
  { group: 'Languages', items: 'Python (pandas, NumPy, SciPy, scikit-learn), SQL, C++, MATLAB, R, Bash' },
  { group: 'Tools', items: 'Git, Linux, pytest, CI/CD, GitHub Actions, REST APIs, OR-Tools' },
];
