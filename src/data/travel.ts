// Places on the travel globe. Edit freely: lat/lon in decimal degrees.
// kind: 'home' (lived or worked there), 'been' (visited), 'next' (want to go)
export interface Place {
  name: string;
  region: string;
  lat: number;
  lon: number;
  kind: 'home' | 'been' | 'next';
  note?: string;
}

export const places: Place[] = [
  { name: 'Orlando', region: 'Florida, USA', lat: 28.54, lon: -81.38, kind: 'home', note: 'Home base' },
  { name: 'Los Angeles', region: 'California, USA', lat: 34.07, lon: -118.44, kind: 'home', note: 'UCLA, 2022 to 2026' },
  { name: 'Pasadena', region: 'California, USA', lat: 34.2, lon: -118.17, kind: 'home', note: 'NASA JPL, summer 2025' },
  { name: 'Iceland', region: 'Iceland', lat: 64.15, lon: -21.94, kind: 'been' },
  { name: 'Canadian Rockies', region: 'Alberta, Canada', lat: 51.18, lon: -115.57, kind: 'been' },
  // TODO(Chris): add the rest of the places you've been, and a few you want to go (kind: 'next').
];
