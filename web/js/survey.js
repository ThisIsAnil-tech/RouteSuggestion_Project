import { $, api, h, likert, mins, picked, radios, toast } from './util.js';
import * as M from './map.js';

const VEHICLES = [['two_wheeler', 'Bike or scooter'], ['car', 'Car'], ['auto', 'Auto'], ['cab', 'Cab'], ['large', 'SUV or van'], ['other', 'Other']];
const FREQUENCY = [['most_days', 'Most days'], ['few_a_week', 'A few times a week'], ['weekly', 'About once a week'], ['less', 'Less often']];
const TIMES = [['early', 'Before 8 am'], ['morning', '8 to 11 am'], ['day', '11 am to 4 pm'], ['evening', '4 to 8 pm'], ['night', 'After 8 pm']];
const REASONS = [['faster', 'Faster'], ['shorter', 'Shorter'], ['less_traffic', 'Less traffic'], ['better_road', 'Better road'], ['safer', 'Safer'],
  ['fewer_signals', 'Fewer signals'], ['no_toll', 'No toll'], ['familiar', 'Familiar'], ['other', 'Other']];
const OTHER = 'other';

/** The point of each route that lies furthest from the other routes, so number labels do not pile up. */
function labelPoints(routes) {
  const thin = routes.map(r => r.line.filter((_, i) => i % Math.ceil(r.line.length / 60) === 0));
  const gap = (p, line) => Math.min(...line.map(q => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2));
  return thin.map((line, i) => {
    let best = line[0], far = -1;
    for (const p of line) {
      const d = Math.min(...thin.filter((_, j) => j !== i).map(o => gap(p, o)));
      if (d > far) { far = d; best = p; }
    }
    return best;
  });
}

/** Questions 1-3 and 4-5 are about the real trip; 6-8 are what-ifs on the same routes, in the same order. */
export function survey({ show, busy, tripEnds, vehicle, lazy, started, skip, done }) {
  const a = {};
  let ends, routes, spots;
  const head = (n, part) => h('p.muted.small', `Question${typeof n === 'string' ? 's' : ''} ${n} of 8. ${part}`);
  const real = 'Your real trip', whatIf = 'Imagine the same trip';

  /** Route cards tied to the map. Nothing is pre-selected or recommended: either would bias the answer. */
  function picker(otherText) {
    const box = { value: null };
    const draw = () => {
      M.clear();
      for (const r of [...routes].sort((x, y) => (x.id === box.value) - (y.id === box.value))) M.line(r.line, r.id === box.value, () => pick(r.id));
      routes.forEach(r => M.pin(spots[r.id], r.id + 1, 'num' + (r.id === box.value ? ' on' : '')).on('click', () => pick(r.id)));
      M.pin(ends[0], 'A'); M.pin(ends[1], 'B', 'b');
      cards.forEach(([id, el]) => el.setAttribute('aria-pressed', String(id === box.value)));
    };
    const pick = id => { box.value = id; draw(); };
    const cards = routes.map(r => [r.id, h('button.route', { type: 'button', onclick: () => pick(r.id) },
      h('div.top', h('span.no', String(r.id + 1)), a.time && h('span.time', mins(r.minutes[a.time])), h('span', r.km.toFixed(1) + ' km')),
      h('div', 'via ' + (r.via.join(', ') || 'local roads')),
      h('div.muted.small', `${r.turns} turns, ${Math.round(r.highway * 100)}% highway, ${Math.round(r.arterial * 100)}% main roads`))]);
    cards.push([OTHER, h('button.route', { type: 'button', onclick: () => pick(OTHER) }, otherText)]);
    cards.forEach(([, el]) => el.setAttribute('aria-pressed', 'false'));
    box.el = h('div', cards.map(c => c[1])); box.draw = draw;
    return box;
  }
  const otherLater = () => a.usual === OTHER ? 'My usual route, which is not shown here' : 'A different route, not shown here';
  const next = (text = 'Next') => h('button.btn.main.wide', { type: 'submit' }, text);

  /** One screen: check() returns a message if something is missing, save() stores the answers and moves on. */
  function step(kids, check, save) {
    const form = h('form', { onsubmit: e => {
      e.preventDefault();
      const problem = check(form);
      if (problem) return toast(problem);
      busy($('.main', form), () => save(form));
    } }, kids);
    show(form);
  }
  const needRoute = p => () => p.value == null && 'Tap a route first.';

  function trip() {
    M.clear();
    const [from, to] = tripEnds();
    step([head('1 and 2', real), h('h1', 'Think of a trip you make often'), h('p.muted', 'To work, college, a friend. A landmark near your home is fine.'),
      from.el, to.el, h('label.f', 'What do you travel in?'), radios('vehicle', VEHICLES, vehicle, '.two'),
      h('div.stack', next('Show routes'), h('button.btn.wide', { type: 'button', onclick: skip }, 'I have no such trip in Bengaluru'))],
    () => (!from.point || !to.point) && 'Choose both places from the list or the map.',
    async form => {
      a.vehicle = picked(form, 'vehicle'); ends = [from.point, to.point];
      if (lazy) toast('Finding routes. The first trip in a new area can take up to a minute.');
      ({ routes } = await api('survey/routes', { origin: ends[0], dest: ends[1] }));
      spots = labelPoints(routes); started(); usual();
    });
  }
  function usual() {
    const p = picker('My route is not here');
    step([head(3, real), h('h1', 'Which one do you usually take?'), p.el, next()], needRoute(p), () => { a.usual = p.value; habit(); });
    p.draw(); M.fit(routes.flatMap(r => r.line));
  }
  function habit() {
    const why = h('div.pick.two', REASONS.map(([v, label]) => h('label', h('input', { type: 'checkbox', name: 'reasons', value: v }), h('span', label))));
    const chosen = () => [...why.querySelectorAll(':checked')].map(i => i.value);
    why.onchange = () => { const full = chosen().length >= 3; why.querySelectorAll('input').forEach(i => { i.disabled = full && !i.checked; }); };
    step([head('4 and 5', real), h('h1', 'About this trip'),
      h('label.f', 'How often do you make it?'), radios('frequency', FREQUENCY, null, '.two'),
      h('label.f', 'At what time, usually?'), radios('time', TIMES, null, '.two'),
      h('label.f', 'Why that route? Pick up to 3.'), why, h('div.stack', next())],
    () => !chosen().length && 'Pick at least one reason.',
    form => { Object.assign(a, { frequency: picked(form, 'frequency'), time: picked(form, 'time'), reasons: chosen() }); late(); });
  }
  const note = () => h('p.small.muted', 'Times are estimates from road type and the time of day you gave, not live traffic.');
  function late() {
    const p = picker(otherLater());
    step([head(6, whatIf), h('h1', 'You are 15 minutes late. Which route now?'), p.el, note(),
      likert('stress', 'How stressed would you feel?', 'Not at all', 'Extremely'), next()],
    needRoute(p), form => { a.late = p.value; a.stress = +picked(form, 'stress'); nextDay(); });
    p.draw();
  }
  function nextDay() {
    const p = picker(otherLater());
    step([head(7, whatIf), h('h1', 'Next day, a normal day. Which route?'), p.el, note(), next()], needRoute(p), () => { a.next_day = p.value; change(); });
    p.draw();
  }
  function change() {
    const p = picker(otherLater());
    const options = [['family', 'With family'], ...VEHICLES.filter(([v]) => v !== a.vehicle && v !== 'other').map(([v, label]) => [v, 'By ' + (v === 'large' ? label : label.toLowerCase())]),
      ['other', 'By another vehicle']];
    step([head(8, whatIf), h('h1', 'From now on, you travel with family or in a different vehicle. Which route?'),
      h('label.f', 'Which change is most likely for you?'), radios('change', options, null, '.two'),
      h('label.f', 'And the route you would take from then on'), p.el, note(), next('Go to the guided trips')],
    needRoute(p), async form => { a.change = picked(form, 'change'); a.changed = p.value; await api('survey', a); await done(); });
    p.draw();
  }
  trip();
}
