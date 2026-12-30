/* global L */
let map, layers = [], tap, fallback = false;

export function initMap([w, s, e, n]) {
  map = L.map('map', { preferCanvas: true, zoomControl: false });
  L.control.zoom({ position: 'topright' }).addTo(map);
  const bounds = L.latLngBounds([s, w], [n, e]);
  map.fitBounds(bounds); map.setMaxBounds(bounds.pad(0.3));
  map.attributionControl.setPrefix(false);
  const credit = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, Overture Maps Foundation';
  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: credit }).addTo(map);
  tiles.on('tileerror', async () => {          // no internet: draw our own road map
    if (fallback) return;
    fallback = true;
    const style = [['#8fa79a', 4], ['#8fa79a', 4], ['#b9c8bf', 3], ['#ccd7d0', 1.5]];
    const canvas = L.canvas({ padding: .3 });
    for (const [c, f] of await (await fetch('api/roads')).json()) {
      const pts = []; for (let i = 0; i < f.length; i += 2) pts.push([f[i], f[i + 1]]);
      L.polyline(pts, { color: style[c][0], weight: style[c][1], interactive: false, renderer: canvas }).addTo(map).bringToBack();
    }
  });
  map.on('click', ev => tap?.([ev.latlng.lat, ev.latlng.lng]));
}
export const onTap = fn => { tap = fn; document.getElementById('map').style.cursor = fn ? 'crosshair' : ''; };
export function clear() { layers.forEach(l => l.remove()); layers = []; }
const add = l => { layers.push(l.addTo(map)); return l; };

export function pin(p, text, cls = '') {
  const size = ['car', 'num'].includes(cls) ? 22 : 28;
  return add(L.marker(p, { keyboard: false, icon: L.divIcon({ className: '', html: `<div class="pin ${cls}">${text}</div>`, iconSize: [size, size], iconAnchor: [size / 2, size / 2] }) }));
}
export function line(pts, chosen, onclick) {
  add(L.polyline(pts, { color: '#fff', weight: chosen ? 9 : 7, opacity: .9, interactive: false }));
  const l = add(L.polyline(pts, { color: chosen ? '#0a5c3b' : '#7d8a83', weight: chosen ? 6 : 4 }));
  if (onclick) l.on('click', onclick);
  return l;
}
export const fit = pts => map.fitBounds(L.latLngBounds(pts), { padding: [36, 36] });
export const center = () => map.getCenter();
export const follow = p => { if (!map.getBounds().pad(-.2).contains(p)) map.panTo(p); };
