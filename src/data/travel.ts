// Places on the travel globe. Edit freely: lat/lon in decimal degrees.
// kind: 'home' (lived or worked there), 'been' (visited), 'next' (want to go)
export interface Place {
  name: string;
  region: string; // ends with the country, which groups the 'been' list
  lat: number;
  lon: number;
  kind: 'home' | 'been' | 'next';
  note?: string;
}

export const places: Place[] = [
  { name: 'Orlando', region: 'Florida, USA', lat: 28.54, lon: -81.38, kind: 'home', note: 'Home base' },
  { name: 'Los Angeles', region: 'California, USA', lat: 34.07, lon: -118.44, kind: 'home', note: 'UCLA, 2022 to 2026' },
  { name: 'Pasadena', region: 'California, USA', lat: 34.2, lon: -118.17, kind: 'home', note: 'NASA JPL, summer 2025' },
  { name: 'Glendale', region: 'California, USA', lat: 34.14, lon: -118.26, kind: 'home', note: 'Glenair, summer 2024' },
  { name: 'Iceland', region: 'Iceland', lat: 64.15, lon: -21.94, kind: 'been' },
  { name: 'Banff', region: 'Canadian Rockies, Canada', lat: 51.18, lon: -115.57, kind: 'been' },
  { name: 'Calgary', region: 'Alberta, Canada', lat: 51.05, lon: -114.07, kind: 'been' },
  { name: 'Edmonton', region: 'Alberta, Canada', lat: 53.55, lon: -113.49, kind: 'been' },
  { name: 'Oslo', region: 'Norway', lat: 59.91, lon: 10.75, kind: 'been' },
  { name: 'Bergen', region: 'Norway', lat: 60.39, lon: 5.32, kind: 'been' },
  { name: 'Gjøvik', region: 'Norway', lat: 60.8, lon: 10.69, kind: 'been' },
  { name: 'Kraków', region: 'Poland', lat: 50.06, lon: 19.94, kind: 'been' },
  { name: 'Prague', region: 'Czech Republic', lat: 50.08, lon: 14.44, kind: 'been' },
  { name: 'Vienna', region: 'Austria', lat: 48.21, lon: 16.37, kind: 'been' },
  { name: 'Budapest', region: 'Hungary', lat: 47.5, lon: 19.04, kind: 'been' },
  { name: 'London', region: 'England, UK', lat: 51.51, lon: -0.13, kind: 'been' },
  { name: 'Edinburgh', region: 'Scotland, UK', lat: 55.95, lon: -3.19, kind: 'been' },
  { name: 'Houston', region: 'Texas, USA', lat: 29.76, lon: -95.37, kind: 'been' },
  { name: 'Austin', region: 'Texas, USA', lat: 30.27, lon: -97.74, kind: 'been' },
  { name: 'Chicago', region: 'Illinois, USA', lat: 41.88, lon: -87.63, kind: 'been' },
  { name: 'New York City', region: 'New York, USA', lat: 40.71, lon: -74.01, kind: 'been' },
  { name: 'San Francisco', region: 'California, USA', lat: 37.77, lon: -122.42, kind: 'been' },
  { name: 'Sacramento', region: 'California, USA', lat: 38.58, lon: -121.49, kind: 'been' },
  { name: 'Portland', region: 'Oregon, USA', lat: 45.52, lon: -122.68, kind: 'been' },
  { name: 'Seattle', region: 'Washington, USA', lat: 47.61, lon: -122.33, kind: 'been' },
  { name: 'Pittsburgh', region: 'Pennsylvania, USA', lat: 40.44, lon: -80, kind: 'been' },
  { name: 'Atlanta', region: 'Georgia, USA', lat: 33.75, lon: -84.39, kind: 'been' },
  { name: 'Charlotte', region: 'North Carolina, USA', lat: 35.23, lon: -80.84, kind: 'been' },
  { name: 'Anchorage', region: 'Alaska, USA', lat: 61.22, lon: -149.9, kind: 'been' },
  { name: 'Fairbanks', region: 'Alaska, USA', lat: 64.84, lon: -147.72, kind: 'been' },
  { name: 'Honolulu', region: 'Hawaii, USA', lat: 21.31, lon: -157.86, kind: 'been' },
  { name: 'Tokyo', region: 'Japan', lat: 35.68, lon: 139.69, kind: 'been' },
  { name: 'Seoul', region: 'South Korea', lat: 37.57, lon: 126.98, kind: 'been' },
  { name: 'Hong Kong', region: 'Hong Kong', lat: 22.32, lon: 114.17, kind: 'been' },
  { name: 'Zhangjiajie National Forest Park', region: 'Hunan, China', lat: 29.32, lon: 110.43, kind: 'been' },
  { name: 'Ho Chi Minh City', region: 'Vietnam', lat: 10.78, lon: 106.7, kind: 'been' },
  { name: 'Bà Rịa–Vũng Tàu', region: 'Vietnam', lat: 10.41, lon: 107.14, kind: 'been' },
  { name: 'Hà Nội', region: 'Vietnam', lat: 21.03, lon: 105.85, kind: 'been' },
  { name: 'Singapore', region: 'Singapore', lat: 1.35, lon: 103.82, kind: 'been' },
  { name: 'Melbourne', region: 'Australia', lat: -37.81, lon: 144.96, kind: 'been' },
  { name: 'Sydney', region: 'Australia', lat: -33.87, lon: 151.21, kind: 'been' },
  { name: 'Cairns', region: 'Australia', lat: -16.92, lon: 145.77, kind: 'been' },
  { name: 'Auckland', region: 'New Zealand', lat: -36.85, lon: 174.76, kind: 'been' },
  // TODO(Chris): add a few places you want to go (kind: 'next').
];
