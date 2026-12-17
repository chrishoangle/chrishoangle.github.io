// UCLA communities shown on the Life page, grouped by category, then organization.
// Order here doesn't matter: roles and organizations are sorted by `start`, newest first.
export interface Photo {
  src: string; // file in public/
  alt: string;
  caption: string;
  width: number;
  height: number;
  slide?: boolean; // a presentation slide: filled around with white instead of a blur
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
          {
            title: 'Main Actor', dates: 'October 2025 to April 2026', start: '2025-10',
            photos: [
              { src: '/photos/tcn/teenage-fever-poster.webp', width: 480, height: 640, caption: 'Poster for Teenage Fever, Taiwanese Culture Night 2026', alt: 'Show poster of a person in a light blue shirt looking to the side, with the title Teenage Fever in Chinese and English and the text Taiwanese Culture Night 2026, Royce Hall, April 17th' },
              { src: '/photos/tcn/curtain-call.webp', width: 1600, height: 1200, caption: 'Curtain call', alt: 'Cast and crew clapping on stage at the end of the show, several wearing blue Class of 2026 sashes' },
              { src: '/photos/tcn/after-the-show.webp', width: 1600, height: 1200, caption: 'With friends and family after the show', alt: 'Large group on the steps outside the theater at night around a person in a 2026 sash holding bouquets of flowers' },
              { src: '/photos/tcn/alone-on-bench.webp', width: 768, height: 510, caption: 'Alone under the lamppost', alt: 'An actor sitting alone on a bench with head in hands under a lamppost against a blue and purple backdrop' },
              { src: '/photos/tcn/friends-on-stage.webp', width: 1500, height: 1002, caption: 'Three friends mid-scene', alt: 'Three actors in casual clothes standing in front of a blue-lit backdrop' },
              { src: '/photos/tcn/red-table.webp', width: 1500, height: 1002, caption: 'A tense talk over the red table', alt: 'An actor in a gray hoodie facing an actor in a red sweater and scarf across a red-covered table' },
              { src: '/photos/tcn/classroom.webp', width: 1500, height: 1002, caption: 'In class', alt: 'Two actors in blue school uniform shirts sitting at a desk while an actor in a white shirt looks on' },
              { src: '/photos/tcn/noodles.webp', width: 1500, height: 1002, caption: 'Giant noodles', alt: 'Two actors using oversized chopsticks to lift giant prop noodles from black bowls' },
              { src: '/photos/tcn/cafe.webp', width: 1500, height: 1002, caption: 'Meeting at the cafe', alt: 'An actor with a backpack shaking hands with an actor in a red apron beside a cafe sign' },
              { src: '/photos/tcn/food-stall.webp', width: 1500, height: 1002, caption: 'At the food stall', alt: 'Three actors talking under a red banner with Chinese characters for tofu and noodles' },
              { src: '/photos/tcn/bench-lamppost.webp', width: 1500, height: 1002, caption: 'On the bench under the lamppost', alt: 'Two actors in school uniforms sitting on a bench by a lamppost against a purple backdrop' },
              { src: '/photos/tcn/bench-talk.webp', width: 1500, height: 1002, caption: 'A talk on the bench', alt: 'Two actors in matching blue uniform shirts talking on a bench against a deep blue backdrop' },
              { src: '/photos/tcn/match-day.webp', width: 1500, height: 1002, caption: 'Match day', alt: 'An actor in a graduation cap and gown holding flowers and an I Matched in Emergency Medicine at UCLA sign while two others wipe away tears' },
              { src: '/photos/tcn/after-school.webp', width: 1500, height: 1002, caption: 'After school', alt: 'Two actors in school uniforms and backpacks standing with arms folded on a dark stage' },
              { src: '/photos/tcn/quiet-moment.webp', width: 1500, height: 1002, caption: 'A quiet moment', alt: 'Two actors in school uniforms sitting on a bench looking down with hands clasped' },
            ],
          },
        ],
      },
      {
        name: 'United Khmer Society Culture Night',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          { title: 'Backstage Facilitator', dates: 'January to April 2026', start: '2026-01' },
          {
            title: 'Side Actor', dates: 'January to April 2025', start: '2025-01',
            photos: [
              { src: '/photos/ukscn/2025-sharing-food.webp', width: 1500, height: 1163, caption: 'Sharing a meal', alt: 'Four actors in dark clothes sitting barefoot on stage, laughing and passing bread to each other' },
              { src: '/photos/ukscn/2025-confrontation.webp', width: 1500, height: 1095, caption: 'Confronted by a soldier', alt: 'Black and white stage scene of an actor in a cap, checkered scarf and ammunition vest facing four frightened actors in dark clothes' },
              { src: '/photos/ukscn/2025-pushed-down.webp', width: 1500, height: 1218, caption: 'Forced to the ground', alt: 'Black and white stage scene of an actor in a cap and checkered scarf pushing down the head of an actor on hands and knees' },
              { src: '/photos/ukscn/2025-guarded.webp', width: 1493, height: 1500, caption: 'Held at gunpoint', alt: 'Dim stage scene of an actor in a cap and checkered scarf holding a prop rifle over an actor sitting on the floor' },
              { src: '/photos/ukscn/2025-cast.webp', width: 1500, height: 1103, caption: 'The cast', alt: 'Sixteen people in brown, gray and black outfits posing in three rows in front of a stone railing and trees' },
              { src: '/photos/ukscn/2025-lineup.webp', width: 1500, height: 999, caption: 'Heads bowed', alt: 'Four actors in dark clothes standing with heads bowed between two actors in green caps and checkered scarves' },
              { src: '/photos/ukscn/2025-four-actors.webp', width: 1500, height: 1301, caption: 'The four of us off stage', alt: 'Four actors standing arm in arm in front of a stone railing and trees on a sunny day' },
            ],
          },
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
          {
            title: 'Workshop Facilitator', dates: 'March to May 2026', start: '2026-03',
            photos: [
              { src: '/photos/stew/workshop-team.webp', width: 1500, height: 1000, caption: 'Workshop facilitators', alt: 'Thirteen people on a rooftop parking structure at night posing with their fists under their chins' },
              { src: '/photos/stew/workshop-team-serious.webp', width: 1500, height: 1000, caption: 'The serious one', alt: 'The same group of thirteen standing and sitting with serious expressions on a rooftop at night' },
              { src: '/photos/stew/workshop-lift.webp', width: 1500, height: 1000, caption: 'Teamwork', alt: 'Five people holding up a smiling person lying sideways across their arms' },
              { src: '/photos/stew/workshop-portrait.webp', width: 1000, height: 1500, caption: 'Facilitator portrait', alt: 'Portrait of a person in a blue button-up shirt on a rooftop at night with lit buildings behind' },
            ],
          },
          {
            title: 'Tour Facilitator', dates: 'March to May 2026', start: '2026-03',
            photos: [
              { src: '/photos/stew/tour-team.webp', width: 1500, height: 1000, caption: 'Tour facilitators', alt: 'Fifteen people in navy and dark blue posing together on a rooftop parking structure at night' },
              { src: '/photos/stew/tour-trio.webp', width: 1500, height: 1000, caption: 'Three of us in navy', alt: 'Three people in navy shirts smiling with arms around each other on a rooftop at night' },
              { src: '/photos/stew/tour-portrait.webp', width: 1000, height: 1500, caption: 'Tour facilitator portrait', alt: 'Portrait of a person in a navy Alaska sweatshirt on a rooftop parking structure at night' },
            ],
          },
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
          {
            title: 'Tour Coordinator', dates: 'March to May 2025', start: '2025-03',
            photos: [
              { src: '/photos/stew/2025-tour-facilitators.webp', width: 1500, height: 1125, caption: 'STEW 2025 tour facilitators', alt: 'Group in brown STEW shirts and lanyards posing on a lawn below the brick towers of Royce Hall' },
              { src: '/photos/stew/2025-coordinators.webp', width: 1500, height: 1000, caption: 'STEW 2025 coordinator staff', alt: 'Coordinators dressed in pink, white and brown standing in rows on outdoor steps' },
              { src: '/photos/stew/2025-everyone.webp', width: 1500, height: 845, caption: 'Everyone at STEW 2025', alt: 'Very large group in brown and pink STEW shirts sitting on brick steps with handmade video game themed posters' },
              { src: '/photos/stew/2025-group-activity.webp', width: 1500, height: 1000, caption: 'Group activity', alt: 'Students and staff in STEW shirts gathered around a handwritten poster held up by two people' },
              { src: '/photos/stew/2025-trio.webp', width: 1500, height: 999, caption: 'At the family heads reveal', alt: 'Three people in brown STEW shirts posing together, one holding a camera, beside a slide reading family heads' },
              { src: '/photos/stew/2025-duo.webp', width: 1500, height: 997, caption: 'Between events', alt: 'Two people in brown STEW 2025 shirts smiling with arms around each other' },
            ],
          },
          { title: 'Tour Facilitator', dates: 'March to May 2024', start: '2024-03' },
        ],
      },
      {
        name: 'Student Experience Weekend',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          {
            title: 'Tour Coordinator', dates: 'February to April 2026', start: '2026-02',
            photos: [
              { src: '/photos/sew/tour-team.webp', width: 1500, height: 1000, caption: 'SEW tour team', alt: 'Large group in red, maroon, purple and pink posing on a lawn in front of a hedge' },
              { src: '/photos/sew/tour-team-hearts.webp', width: 1500, height: 1000, caption: 'The fun one', alt: 'The same group making hearts with their hands and striking silly poses on the lawn' },
              { src: '/photos/sew/coordinators.webp', width: 1500, height: 1000, caption: 'Tour coordinators', alt: 'Three people in dark green tops standing with arms around each other on a tree-lined walkway' },
              { src: '/photos/sew/tour-day.webp', width: 1125, height: 1500, caption: 'Tour day', alt: 'Large group in pink shirts holding rubber chickens on a sunny UCLA lawn, with brick towers behind them' },
            ],
          },
          {
            title: 'Tour Facilitator', dates: 'February to April 2025', start: '2025-02',
            photos: [
              { src: '/photos/sew/2025-event-group.webp', width: 1500, height: 1125, caption: 'With the group at SEW 2025', alt: 'Eleven people in blue and white event shirts and lanyards posing together in a ballroom' },
              { src: '/photos/sew/2025-tour-team.webp', width: 1500, height: 844, caption: 'SEW 2025 tour team', alt: 'Large group dressed in pink posing in rows on a sunny lawn' },
              { src: '/photos/sew/2025-pose.webp', width: 1500, height: 844, caption: 'Striking a pose', alt: 'Four people forming a shape together on a tree-lined walkway, one sitting on another person and saluting' },
              { src: '/photos/sew/2025-portrait.webp', width: 1500, height: 844, caption: 'Tour facilitator portrait', alt: 'Portrait of a person in a pink and purple Germany soccer jersey on a tree-lined walkway' },
              { src: '/photos/sew/2025-leading-tour.webp', width: 1500, height: 1000, caption: 'Leading a campus tour', alt: 'A person in an SEW 2025 lanyard talking to a tour group in front of a Welcome to UCLA, Go Bruins banner' },
            ],
          },
        ],
      },
      {
        name: 'High School Conference',
        blurb: '', // TODO(Chris): one line on what this is
        roles: [
          {
            title: 'Tour Coordinator', dates: 'October to November 2025', start: '2025-10',
            photos: [
              { src: '/photos/hsc/coordinators.webp', width: 1500, height: 1000, caption: 'HSC coordinators', alt: 'Group of about twenty coordinators, mostly in green, posing on a lawn in front of trees' },
              { src: '/photos/hsc/piggyback.webp', width: 1500, height: 1000, caption: 'Piggyback ride', alt: 'Two people in green shirts laughing with their palms up, one riding on the back of the other in front of a hedge' },
              { src: '/photos/hsc/tour-facilitators.webp', width: 1500, height: 1000, caption: 'Tour facilitators', alt: 'Ten tour facilitators in blue and white posing on a sunny lawn' },
              { src: '/photos/hsc/coordinator-portrait.webp', width: 1500, height: 1000, caption: 'Tour coordinator portrait', alt: 'Portrait of a person in a green Lake Tahoe T-shirt standing in front of a hedge' },
              { src: '/photos/hsc/2025-family.webp', width: 1500, height: 1125, caption: 'My HSC family, when I was an uncle', alt: 'Eleven people in pastel High School Conference shirts and name tags posing with a hand-drawn Seacooby Doo poster in front of a blue curtain' },
              { src: '/photos/hsc/2025-family-thinking.webp', width: 1125, height: 1500, caption: 'Our best Seacooby Doo detective poses', alt: 'The same family group holding the Seacooby Doo poster, each with a finger to their chin in a thinking pose' },
            ],
          },
          {
            title: 'Tour Facilitator', dates: 'September to November 2024', start: '2024-09',
            photos: [
              { src: '/photos/hsc/2024-tour-practice.webp', width: 1125, height: 1500, caption: 'On the lawn with the tour group', alt: 'Two lines of people in purple and navy High School Conference shirts facing each other and pointing across a lawn beside a UCLA Go Bruins banner' },
              { src: '/photos/hsc/2024-family.webp', width: 1500, height: 1125, caption: 'My HSC family', alt: 'Students and staff in purple and navy High School Conference shirts smiling from both sides of a long dining table covered in food' },
              { src: '/photos/hsc/2024-royce-hall.webp', width: 1125, height: 1500, caption: 'Tour facilitators at Royce Hall', alt: 'Selfie of three tour facilitators in navy shirts in front of Royce Hall, one making a peace sign' },
              { src: '/photos/hsc/2024-costco.webp', width: 1125, height: 1500, caption: 'Helping the food coordinators, Anabelle Pham and Briana Nguyen, buy food at Costco', alt: 'Open car trunk at night packed with croissants, oranges, bagels, bottled water and coffee' },
            ],
          },
          {
            title: 'Tour Facilitator', dates: 'September to November 2023', start: '2023-09',
            photos: [
              { src: '/photos/hsc/2023-family.webp', width: 1500, height: 1125, caption: 'My HSC family', alt: 'Large group in blue High School Conference shirts posing with a hand-drawn Dazsealing Seamiley Seahorses poster in front of a screen reading Thank you' },
              { src: '/photos/hsc/2023-tour.webp', width: 960, height: 720, caption: 'Leading a tour at Royce Hall with Brandon Nguyen', alt: 'Students in blue shirts standing in two lines on a sunny lawn while a tour leader in a dark shirt walks between them' },
            ],
          },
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
