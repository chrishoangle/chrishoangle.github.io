// UCLA communities shown on the Life page, grouped by category, then organization.
// Order here doesn't matter: roles and organizations are sorted by `start`, newest first.
export interface Photo {
  src: string; // file in public/
  alt: string;
  caption: string;
  width: number;
  height: number;
}
export interface Role {
  title: string;
  dates: string;
  start: string; // YYYY-MM, used only for sorting
  bullets?: string[];
  link?: { href: string; label: string };
  photos?: Photo[]; // shown as a slideshow; the card goes full width
}
export interface Org {
  name: string;
  short?: string; // acronym
  blurb: string; // one plain line on what the org is; hidden while empty
  roles: Role[];
}
export interface Category {
  name: string;
  orgs: Org[];
}

const data: Category[] = [
  {
    name: 'Culture night productions',
    orgs: [
      {
        name: 'Taiwanese Culture Night',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Main Actor', dates: 'October 2025 to April 2026', start: '2025-10' },
        ],
      },
      {
        name: 'United Khmer Society Culture Night',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Backstage Facilitator', dates: 'January to April 2026', start: '2026-01' },
          { title: 'Side Actor', dates: 'January to April 2025', start: '2025-01' },
        ],
      },
      {
        name: 'Vietnamese Culture Night',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Backstage Facilitator', dates: 'October 2025 to January 2026', start: '2025-10' },
        ],
      },
    ],
  },
  {
    name: 'Teaching and mentorship',
    orgs: [
      {
        name: 'Khmer Outreach Retention Education',
        short: 'KORE',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'High School Student Mentor', dates: 'October 2025 to June 2026', start: '2025-10' },
          { title: 'High School Student Mentor', dates: 'October 2024 to June 2025', start: '2024-10' },
        ],
      },
      {
        name: 'SEA Clear',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Student Mentor', dates: 'October 2025 to June 2026', start: '2025-10' },
        ],
      },
      {
        name: 'Vietnamese Student Union',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Family Head', dates: 'September 2024 to June 2025', start: '2024-09' },
        ],
      },
      {
        name: 'Cal Teach Program',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          {
            title: 'Teaching Assistant', dates: 'January to June 2025', start: '2025-01',
            bullets: [
              'Taught gravity and friction to 8th grade science classes through interactive demonstrations and hands-on experiments',
              'Designed an age-appropriate presentation introducing gravity and free fall to 4th and 5th grade classes',
            ],
          },
        ],
      },
    ],
  },
  {
    name: 'Student outreach and retention',
    orgs: [
      {
        name: 'International Urban Sustainability Student Corps',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Research Division Leader', dates: 'September 2022 to June 2026', start: '2022-09' },
        ],
      },
      {
        name: 'Student Transfer Experience Weekend',
        short: 'STEW',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Workshop Facilitator', dates: 'March to May 2026', start: '2026-03' },
          {
            title: 'Professional Outreach Coordinator', dates: 'February to May 2026', start: '2026-02',
            link: { href: '/projects/rotation-optimizer', label: 'The alumni dinner that became the Rotation optimizer project' },
            photos: [
              { src: '/photos/stew/group.webp', width: 1500, height: 1000, caption: 'Everyone at the STEW alumni dinner', alt: 'Large group of students and alumni posing in front of a screen reading Welcome to the 15th Annual STEW in the Clouds' },
              { src: '/photos/stew/alumni-panel.webp', width: 1500, height: 1000, caption: 'The alumni panel', alt: 'Alumni and coordinators standing in a row in front of a STEW Alumni Panel slide' },
              { src: '/photos/stew/hosts-and-coordinators.webp', width: 1500, height: 1000, caption: 'Alumni with their portraits and gift bags', alt: 'Alumni holding up printed portraits and gift bags, with two coordinators kneeling in front holding up their phones' },
              { src: '/photos/stew/coordinators.webp', width: 1000, height: 1500, caption: 'Coordinator photo shoot', alt: 'Two people posing on a parking structure rooftop at night' },
            ],
          },
          { title: 'Tour Coordinator', dates: 'March to May 2025', start: '2025-03' },
          { title: 'Tour Facilitator', dates: 'March to May 2025', start: '2025-03' },
        ],
      },
      {
        name: 'Student Experience Weekend',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Tour Coordinator', dates: 'February to April 2026', start: '2026-02' },
          { title: 'Tour Facilitator', dates: 'February to April 2025', start: '2025-02' },
        ],
      },
      {
        name: 'High School Conference',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Tour Coordinator', dates: 'October to November 2025', start: '2025-10' },
          { title: 'Tour Facilitator', dates: 'September to November 2024', start: '2024-09' },
          { title: 'Tour Facilitator', dates: 'September to November 2023', start: '2023-09' },
        ],
      },
      {
        name: 'Southeast Asian Transfer Enrichment Day',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Tour Facilitator', dates: 'March to May 2024', start: '2024-03' },
        ],
      },
    ],
  },
  {
    name: 'Community volunteering',
    orgs: [
      {
        name: 'LA Injury Prevention Program',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Volunteer', dates: 'April to June 2026', start: '2026-04' },
        ],
      },
      {
        name: 'Higher Opportunity Program for Education',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Volunteer', dates: 'April to June 2026', start: '2026-04' },
        ],
      },
      {
        name: 'Medical Education Retention Outreach',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Volunteer', dates: 'October 2025 to June 2026', start: '2025-10' },
        ],
      },
      {
        name: 'Casa Heiwa Angelina Mentorship Program',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Mentor', dates: 'October 2023 to June 2025', start: '2023-10' },
        ],
      },
      {
        name: 'Vietnamese Community Health',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Volunteer', dates: 'October 2022 to June 2024', start: '2022-10' },
        ],
      },
      {
        name: 'UNICEF at UCLA',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Member', dates: 'October 2022 to June 2023', start: '2022-10' },
        ],
      },
    ],
  },
];

const newest = (o: Org) => o.roles[0].start;

export const community: Category[] = data.map((c) => ({
  ...c,
  orgs: c.orgs
    .map((o) => ({ ...o, roles: [...o.roles].sort((a, b) => b.start.localeCompare(a.start)) }))
    .sort((a, b) => newest(b).localeCompare(newest(a))),
}));

const orgs = community.flatMap((c) => c.orgs);
const roles = orgs.flatMap((o) => o.roles);
const years = roles.flatMap((r) => (r.dates.match(/\d{4}/g) ?? []).map(Number));

export const totals = {
  roles: roles.length,
  orgs: orgs.length,
  from: Math.min(...years),
  to: Math.max(...years),
};
