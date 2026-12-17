import { geoOrthographic, geoPath, geoGraticule10, geoDistance } from 'd3-geo';
import { feature } from 'topojson-client';
import land110 from 'world-atlas/land-110m.json';

type Place = { name: string; lat: number; lon: number; kind: 'home' | 'been' | 'next' };

export function initGlobe() {
  const canvas = document.getElementById('globe') as HTMLCanvasElement | null;
  if (!canvas) return;
  const ctx = canvas.getContext('2d')!;
  const places: Place[] = JSON.parse(document.getElementById('places-data')?.textContent || '[]');
  const tip = document.getElementById('globe-tip')!;
  const pauseBtn = document.getElementById('globe-pause') as HTMLButtonElement;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const land = feature(land110 as any, (land110 as any).objects.land);
  const graticule = geoGraticule10();
  const projection = geoOrthographic().clipAngle(90);
  const path = geoPath(projection, ctx);
  let rotation: [number, number] = [81, -25];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let spinning = !reduced;
  let dragging = false;
  let target: [number, number] | null = null;
  let size = 0;

  const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const colors = () => {
    const dark = document.documentElement.classList.contains('dark');
    return {
      ocean: dark ? css('--color-panel-2-d') : css('--color-panel-2'),
      land: dark ? '#2b3645' : '#cfd3c8',
      line: dark ? 'rgba(255,255,255,.07)' : 'rgba(0,0,0,.07)',
      edge: dark ? css('--color-line-d') : css('--color-line'),
      pass: dark ? css('--color-accent-d') : css('--color-accent'),
      warn: '#c2410c',
      ink: dark ? css('--color-ink-d') : css('--color-ink'),
    };
  };

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    size = canvas!.clientWidth;
    canvas!.width = size * dpr;
    canvas!.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    projection.translate([size / 2, size / 2]).scale(size / 2 - 4);
  }

  function draw() {
    const c = colors();
    projection.rotate([rotation[0], rotation[1]]);
    ctx.clearRect(0, 0, size, size);
    ctx.beginPath(); path({ type: 'Sphere' }); ctx.fillStyle = c.ocean; ctx.fill();
    ctx.lineWidth = 1; ctx.strokeStyle = c.edge; ctx.stroke();
    ctx.beginPath(); path(graticule); ctx.strokeStyle = c.line; ctx.stroke();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ctx.beginPath(); path(land as any); ctx.fillStyle = c.land; ctx.fill();
    const center: [number, number] = [-rotation[0], -rotation[1]];
    for (const p of places) {
      if (geoDistance([p.lon, p.lat], center) > Math.PI / 2) continue;
      const xy = projection([p.lon, p.lat]);
      if (!xy) continue;
      ctx.beginPath();
      ctx.arc(xy[0], xy[1], p.kind === 'home' ? 5 : 4.5, 0, Math.PI * 2);
      if (p.kind === 'next') { ctx.lineWidth = 2; ctx.strokeStyle = c.warn; ctx.stroke(); }
      else { ctx.fillStyle = p.kind === 'home' ? c.ink : c.pass; ctx.fill(); }
    }
  }

  function tick() {
    if (target) {
      rotation = [rotation[0] + (target[0] - rotation[0]) * 0.12, rotation[1] + (target[1] - rotation[1]) * 0.12];
      if (Math.abs(target[0] - rotation[0]) < 0.1 && Math.abs(target[1] - rotation[1]) < 0.1) target = null;
    } else if (spinning && !dragging) {
      rotation = [rotation[0] + 0.15, rotation[1]];
    }
    draw();
    requestAnimationFrame(tick);
  }

  // Drag to rotate. Only horizontal-ish drags are captured, so vertical swipes still scroll the page.
  let last: [number, number] | null = null;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true; target = null; last = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging && last) {
      const k = 0.35;
      rotation = [rotation[0] + (e.clientX - last[0]) * k, Math.max(-80, Math.min(80, rotation[1] - (e.clientY - last[1]) * k))];
      last = [e.clientX, e.clientY];
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const center: [number, number] = [-rotation[0], -rotation[1]];
    const hit = places.find((p) => {
      if (geoDistance([p.lon, p.lat], center) > Math.PI / 2) return false;
      const xy = projection([p.lon, p.lat]);
      return xy && Math.hypot(xy[0] - mx, xy[1] - my) < 9;
    });
    tip.textContent = hit ? hit.name : '';
    tip.style.opacity = hit ? '1' : '0';
  });
  const end = () => { dragging = false; last = null; };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
  canvas.addEventListener('pointerleave', () => { tip.style.opacity = '0'; });

  pauseBtn.textContent = spinning ? 'Pause' : 'Spin';
  pauseBtn.addEventListener('click', () => {
    spinning = !spinning;
    pauseBtn.textContent = spinning ? 'Pause' : 'Spin';
  });

  document.querySelectorAll<HTMLButtonElement>('.place-btn').forEach((b) => {
    b.addEventListener('click', () => {
      const lat = Number(b.dataset.lat), lon = Number(b.dataset.lon);
      spinning = false; pauseBtn.textContent = 'Spin';
      let tx = -lon; while (tx - rotation[0] > 180) tx -= 360; while (tx - rotation[0] < -180) tx += 360;
      target = [tx, -lat];
      tip.textContent = b.dataset.name || ''; tip.style.opacity = '1';
      // On small screens the list sits below the globe, so bring the globe back into view.
      const r = canvas.getBoundingClientRect();
      if (r.top < 0 || r.bottom > innerHeight) canvas.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' });
    });
  });

  new ResizeObserver(() => { resize(); draw(); }).observe(canvas);
  resize();
  requestAnimationFrame(tick);
}
