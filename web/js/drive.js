import { api, toast } from './util.js';
import * as M from './map.js';

const R = Math.PI / 180;
export const metres = (a, b) => Math.hypot((b[1] - a[1]) * Math.cos(a[0] * R) * 111320, (b[0] - a[0]) * 110540);

/** Polyline with distances: position at a distance, and nearest point on it. */
class Path {
  constructor(pts) {
    this.pts = pts; this.at = [0];
    for (let i = 1; i < pts.length; i++) this.at.push(this.at[i - 1] + metres(pts[i - 1], pts[i]));
    this.length = this.at.at(-1);
  }
  point(d) {
    let i = this.at.findIndex(x => x >= d);
    if (i <= 0) return i ? this.pts.at(-1) : this.pts[0];
    const k = (d - this.at[i - 1]) / (this.at[i] - this.at[i - 1] || 1), a = this.pts[i - 1], b = this.pts[i];
    return [a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])];
  }
  /** from: only look ahead of this distance, so loops do not jump backwards */
  nearest(p, from = 0) {
    let best = { gap: Infinity, along: 0 };
    const kx = Math.cos(p[0] * R) * 111320, ky = 110540;
    for (let i = 1; i < this.pts.length; i++) {
      if (this.at[i] < from) continue;
      const [a, b] = [this.pts[i - 1], this.pts[i]];
      const ax = (a[1] - p[1]) * kx, ay = (a[0] - p[0]) * ky, dx = (b[1] - a[1]) * kx, dy = (b[0] - a[0]) * ky;
      const t = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / (dx * dx + dy * dy || 1)));
      const gap = Math.hypot(ax + t * dx, ay + t * dy);
      if (gap < best.gap) best = { gap, along: this.at[i - 1] + t * (this.at[i] - this.at[i - 1]) };
    }
    return best;
  }
  overlap(other, from) {
    let same = 0, n = 0;
    for (let d = 0; d < this.length; d += 150) { n++; if (other.nearest(this.point(d), from).gap < 30) same++; }
    return same / n;
  }
}

/** One drive. onUpdate({left, minutes, share, stress}), onArrive(). GPS fixes never leave the browser. */
export class Drive {
  constructor(trip, route, dest, live, onUpdate, onArrive) {
    Object.assign(this, { trip, dest, live, onUpdate, onArrive });
    this.first = this.path = new Path(route.line);
    this.minutes = route.minutes; this.d = 0; this.followed = null; this.off = 0; this.busy = false; this.done = false;
    this.draw();
    if (live) this.watch(); else { this.last = performance.now(); this.tick = this.tick.bind(this); requestAnimationFrame(this.tick); }
  }
  draw() {
    M.clear(); M.line(this.path.pts, true); M.pin(this.dest, 'B', 'b');
    this.car = M.pin(this.path.point(this.d), '', 'car');
  }
  get share() { return this.followed ?? Math.min(1, this.d / this.first.length); }
  update(stress) {
    const left = Math.max(0, this.path.length - this.d);
    this.onUpdate({ left, share: this.d / this.path.length, minutes: this.minutes * left / this.path.length, stress });
  }
  tick(now) {
    if (this.done) return;
    const dt = Math.min(now - this.last, 1000); this.last = now;   // simulated: a full route takes 30 s
    if (!this.busy) {
      this.d = Math.min(this.path.length, this.d + this.first.length * dt / 30000);
      this.car.setLatLng(this.path.point(this.d)); M.follow(this.path.point(this.d)); this.update();
      if (this.d >= this.path.length) return this.finish();
    }
    requestAnimationFrame(this.tick);
  }
  watch() {
    this.gps = navigator.geolocation.watchPosition(({ coords: c, timestamp: t }) => {
      if (this.done || this.busy) return;
      const p = [c.latitude, c.longitude], near = this.path.nearest(p, Math.max(0, this.d - 200));
      this.position = p; this.car.setLatLng(p); M.follow(p);
      if (c.speed != null && this.prev) {
        const dt = (t - this.prev.t) / 1000;
        if (dt >= .8 && dt < 4 && Math.abs(c.speed - this.prev.v) / dt > 3.5) this.event('harsh_speed');
      }
      this.prev = c.speed == null ? null : { v: c.speed, t };
      if (near.gap > Math.max(60, c.accuracy)) { if (++this.off >= 3) { this.off = 0; this.reroute('off_route'); } }
      else { this.off = 0; this.d = Math.max(this.d, near.along); this.update(); }
      if (metres(p, this.dest) < 80 || (this.path.length - this.d < 60 && near.gap < 60)) this.finish();
    }, () => toast('Waiting for a GPS signal.'), { enableHighAccuracy: true, maximumAge: 1000 });
  }
  async event(kind) { try { this.update(await api(`trips/${this.trip}/event`, { kind })); } catch (e) { toast(e.message); } }

  /** Ask for another way from here. Leaving the first route fixes how much of it was followed. */
  async reroute(kind) {
    if (this.busy || this.done) return;
    this.busy = true;
    try {
      const here = this.live && this.position ? this.position : this.path.point(this.d);
      const { routes, stress } = await api(`trips/${this.trip}/reroute`, { position: here, dest: this.dest, kind });
      if (this.done) return;
      const options = routes.map(r => ({ ...r, path: new Path(r.line) }));
      for (const o of options) o.same = o.path.overlap(this.path, this.d);
      const next = kind === 'off_route' && this.live ? options[0]
        : options.find(o => o.same < .8);
      if (next) {
        this.followed ??= Math.min(1, this.d / this.first.length);
        this.path = next.path; this.minutes = next.minutes; this.d = 0; this.draw();
      } else toast('There is no better way from here. Staying on this route.');
      this.update(stress);
    } catch (e) { toast(e.message); } finally { this.busy = false; }
  }
  stop() { this.done = true; if (this.gps != null) navigator.geolocation.clearWatch(this.gps); }
  finish() { if (this.done) return; this.stop(); if (this.followed == null) this.followed = 1; this.onArrive(); }
}
