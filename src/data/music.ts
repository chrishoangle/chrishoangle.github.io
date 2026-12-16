// The Music section of the Life page reads this file. Add albums or songs you love; the wall builds itself.
// tier: 'repeat' (on repeat right now), 'alltime' (all-time), 'live' (seen live)
export interface Record {
  title: string;
  artist: string;
  tier: 'repeat' | 'alltime' | 'live';
  year?: number;
  note?: string;
  link?: string; // optional Spotify / YouTube / Bandcamp link
}

export const records: Record[] = [
  // TODO(Chris): add 10 to 30 entries. Example shape:
  // { title: 'Album or song', artist: 'Artist', tier: 'repeat', year: 2024, note: 'why it is here' },
];

export const blurb = 'Mostly Vietnamese music and indie, and as many small indie shows as I can get to.';
