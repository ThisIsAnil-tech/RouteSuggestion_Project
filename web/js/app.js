import { $, api, bars, h, likert, mins, picked, radios, saved, toast } from './util.js';
import * as M from './map.js';
import { Drive } from './drive.js';
import { survey } from './survey.js';

const VEHICLES = [['car', 'Car'], ['two_wheeler', 'Two-wheeler'], ['large', 'SUV or van']];
const STYLES = [['fastest', 'Quickest'], ['highway', 'Highways'], ['main_roads', 'Main roads'],
  ['calm', 'Calm and simple'], ['shortest', 'Shortest']];
const ATTRS = ['Travel time', 'Distance', 'Highway use', 'Main-road use', 'Few turns', 'Smooth traffic'];
const SUS = ['I think that I would like to use this system frequently.', 'I found the system unnecessarily complex.',
  'I thought the system was easy to use.', 'I think that I would need the support of a technical person to be able to use this system.',
  'I found the various functions in this system were well integrated.', 'I thought there was too much inconsistency in this system.',
  'I would imagine that most people would learn to use this system very quickly.', 'I found the system very cumbersome to use.',
  'I felt very confident using the system.', 'I needed to learn a lot of things before I could get going with this system.'];
const ACTIONS = {
  suppressed_stress: 'You seemed stressed on this trip, so it did not change your long-term preferences.',
  recalibrated: 'Your choices differ from what was predicted, so your preferences were adjusted.',
  validated: 'Your choices match what was predicted. No change needed.',
  warming_up: 'Still getting to know you. Learning starts after 5 trips.',
  rolled_back: 'Recent adjustments made suggestions worse, so they were undone.',
  rate_limited: 'Many trips in the last hour, so learning is paused for now.' };

let conf, me, drive = null;
const study = () => me?.mode === 'study', surveying = () => me?.mode === 'survey';
const nextTask = () => conf.scenarios.find(s => !me.tasks_done.includes(s.id));

function show(...kids) {
  M.onTap(null); $('#view').replaceChildren(...kids.flat(9).filter(Boolean));
  $('#panel').scrollTop = 0; scrollTo(0, 0);
}
function nav(current) {
  const items = me && !drive && current !== null ? [[surveying() ? 'Survey' : 'Trip', home], [surveying() || study() && nextTask() ? 'My data' : 'What it learned', profile]] : [];
  $('#nav').replaceChildren(...items.map(([t, fn], i) => h('button', { type: 'button', onclick: fn, 'aria-current': String(i === current) }, t)));
}
/** Run an async action with its button disabled; show errors instead of failing silently. */
async function busy(btn, fn) {
  if (btn) btn.disabled = true;
  try { await fn(); } catch (e) {
    if (e.status === 401) { saved.token = null; me = null; join(); }
    toast(e.message);
  } finally { if (btn) btn.disabled = false; }
}

function join() {
  nav(); M.clear();
  const terms = {
    survey: [
      h('li', 'You will answer 8 short questions about one trip you really make.'),
      h('li', 'We save your answers, plus the length, estimated time and road types of the routes shown, under a random code. We do not ask for your name.'),
      h('li', 'Start and end points are used to find routes and are not saved. Neither are road names. A landmark near your home is fine.')],
    study: [
      h('li', 'You will do 12 short pretend trips on this map, about 20 to 30 minutes in total. No real driving.'),
      h('li', 'We save your answers above, the routes you pick, how you follow them, and your ratings, under a random code. We do not ask for your name.'),
      h('li', 'Start and end points are used to find routes and are not saved.')] };
  const list = h('ul'), consent = h('div.note', h('strong', 'Before you take part'), list,
    h('ul',
      h('li', 'Taking part is voluntary. You can stop at any time and delete everything under "My data".'),
      h('li', 'Anonymous results may be published in a research paper.')),
    h('label.check', h('input', { type: 'checkbox', name: 'consent' }), h('span', 'I am 18 or older, I have read this, and I agree to take part.')));
  const about = h('div', h('label.f', 'What do you usually drive?'), radios('vehicle', VEHICLES, null, '.three'),
    h('label.f', 'Which routes do you usually prefer?'), radios('style', STYLES, null, '.two'));
  const sync = () => {
    const mode = picked(form, 'mode');
    consent.hidden = mode === 'explore'; list.replaceChildren(...terms[mode] || []);
    about.hidden = mode === 'survey'; about.querySelectorAll('input').forEach(i => { i.disabled = about.hidden; });
  };
  const form = h('form', { onsubmit: e => {
    e.preventDefault();
    const mode = picked(form, 'mode');
    if (mode !== 'explore' && !form.consent.checked) return toast('Tick the consent box to take part, or choose "Just try it".');
    busy($('.main', form), async () => {
      const r = await api('join', { mode, consent: form.consent.checked, vehicle: picked(form, 'vehicle'), style: picked(form, 'style') });
      saved.token = r.token; me = await api('me'); home();
    });
  }, onchange: sync },
    h('h1', 'Navigation that learns how you like to drive'),
    h('p.muted', 'Compare real Bengaluru routes, pick the one you would take, and see how the suggestions adapt.'),
    h('label.f', 'What would you like to do?'),
    radios('mode', [['survey', 'Answer the survey', '8 questions about a trip you really make'], ['study', 'Join the study', '12 guided trips'],
      ['explore', 'Just try it', 'Any trip you like']], location.hash === '#survey' ? 'survey' : 'study'),
    about, consent, h('button.btn.main.wide', { type: 'submit' }, 'Start'));
  sync(); show(form);
}

function home() {
  if (drive) return;
  nav(0); M.clear();
  if (surveying()) return me.survey_done ? thanks() : survey({ show, busy, tripEnds, started: () => nav(null), done: async () => { me = await api('me'); home(); } });
  if (!study()) return ownTrip();
  const t = nextTask(), n = me.tasks_done.length;
  if (!t) return me.sus_done ? finished() : susForm();
  M.pin(t.from.slice(1), 'A'); M.pin(t.to.slice(1), 'B', 'b'); M.fit([t.from.slice(1), t.to.slice(1)]);
  const bar = h('b'); bar.style.width = n / conf.scenarios.length * 100 + '%';
  show(h('p.muted.small', `Trip ${n + 1} of ${conf.scenarios.length}`), h('div.progress', bar),
    h('h1', t.title), h('p', t.text),
    h('div.note', h('strong', `${t.from[0]} to ${t.to[0]}`),
      h('div', `${t.weekend ? 'Weekend' : 'Weekday'}, ${String(t.hour).padStart(2, '0')}:00. ${{ clear: 'Clear', rain: 'Raining', fog: 'Foggy' }[t.weather]}.`)),
    h('p.muted', 'Pick the route you would really take, not the one you think we want.'),
    h('button.btn.main.wide', { onclick: e => busy(e.target, () => plan({ origin: t.from.slice(1), dest: t.to.slice(1),
      hour: t.hour, weekend: t.weekend, urgency: t.urgency, weather: t.weather, task: t.id })) }, 'Show routes'));
}

function placeBox(label, pinText, onset) {
  const list = h('ul', { hidden: true }), input = h('input', { type: 'text', placeholder: 'Search an area, college, hospital...', autocomplete: 'off' });
  let timer, seq = 0;
  const box = { point: null, set(p, name, here) { box.point = p; box.here = !!here; input.value = name; list.hidden = true; onset(); } };
  input.id = 'place' + pinText;
  input.oninput = () => {
    box.point = null; clearTimeout(timer);
    timer = setTimeout(async () => {
      const mine = ++seq, hits = await api('places?q=' + encodeURIComponent(input.value)).catch(() => []);
      if (mine !== seq) return;
      list.replaceChildren(...hits.map(x => h('li', h('button', { type: 'button', onclick: () => box.set([x.lat, x.lon], x.name) },
        x.name, h('span.muted.small', '  ' + x.kind)))));
      list.hidden = !hits.length;
    }, 180);
  };
  box.el = h('div', h('label.f', { htmlFor: input.id }, label), h('div.suggest', input, list),
    h('div.links', h('button.link', { type: 'button', onclick: () => { toast('Tap the map to set this point.');
      M.onTap(p => { M.onTap(null); box.set(p, 'Point on map'); }); } }, 'Pick on map'),
      pinText === 'A' && navigator.geolocation && window.isSecureContext && h('button.link', { type: 'button', onclick: () =>
        navigator.geolocation.getCurrentPosition(g => box.set([g.coords.latitude, g.coords.longitude], 'My location', true),
          () => toast('Location is not available. Search or pick on the map instead.'), { enableHighAccuracy: true, timeout: 10000 }) }, 'Use my location')));
  return box;
}

/** Linked From and To boxes that keep the map in step. */
function tripEnds() {
  const redraw = () => {
    M.clear(); const p = [from.point, to.point];
    if (p[0]) M.pin(p[0], 'A'); if (p[1]) M.pin(p[1], 'B', 'b');
    if (p.some(Boolean)) M.fit(p.filter(Boolean).length === 2 ? p : [p.find(Boolean), p.find(Boolean)].map((q, i) => [q[0] + (i ? .01 : -.01), q[1] + (i ? .01 : -.01)]));
  };
  const from = placeBox('From', 'A', redraw), to = placeBox('To', 'B', redraw);
  return [from, to];
}

function ownTrip() {
  const [from, to] = tripEnds(), now = new Date();
  const hour = h('select', { id: 'hour' }, [...Array(24).keys()].map(i => h('option', { value: i, selected: i === now.getHours() }, `${String(i).padStart(2, '0')}:00`)));
  const day = h('select', { id: 'day' }, h('option', { value: '' }, 'Weekday'), h('option', { value: '1', selected: [0, 6].includes(now.getDay()) }, 'Weekend'));
  const form = h('form', { onsubmit: e => {
    e.preventDefault();
    if (!from.point || !to.point) return toast('Choose both places from the list or the map.');
    busy($('.main', form), () => plan({ origin: from.point, dest: to.point, hour: +hour.value, weekend: !!day.value,
      urgency: picked(form, 'urgency'), weather: picked(form, 'weather') }, from.here));
  } },
    h('h1', 'Where to?'), from.el, to.el,
    h('div.row', h('div', h('label.f', { htmlFor: 'hour' }, 'Leaving at'), hour), h('div', h('label.f', { htmlFor: 'day' }, 'Day'), day)),
    h('label.f', 'Are you in a hurry?'), radios('urgency', [['relaxed', 'No'], ['normal', 'A bit'], ['urgent', 'Yes']], 'normal', '.three'),
    h('label.f', 'Weather'), radios('weather', [['clear', 'Clear'], ['rain', 'Rain'], ['fog', 'Fog']], 'clear', '.three'),
    h('div.stack', h('button.btn.main.wide', { type: 'submit' }, 'Show routes')));
  show(form);
}

async function plan(req, here) {
  const res = await api('plan', req), routes = res.routes;
  let sel = study() ? null : routes[0].id;     // no pre-selected route in the study: it would bias choices
  const draw = () => {
    M.clear();
    for (const r of [...routes].sort((a, b) => (a.id === sel) - (b.id === sel))) M.line(r.line, r.id === sel, () => { sel = r.id; draw(); });
    M.pin(req.origin, 'A'); M.pin(req.dest, 'B', 'b');
    document.querySelectorAll('.route').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.id === sel)));
  };
  const card = (r, i) => {
    const x = r.explanation;
    const el = h('button.route', { type: 'button', onclick: () => { sel = r.id; draw(); } },
      h('div.top', h('span.time', mins(r.minutes)), h('span', r.km.toFixed(1) + ' km'), i === 0 && h('span.tag', 'Recommended'),
        x?.score && h('span.conf', `Confidence ${Math.round(x.score.C * 100)}%`)),
      h('div', 'via ' + (r.via.join(', ') || 'local roads')),
      h('div.muted.small', `${r.turns} turns, ${Math.round(r.highway * 100)}% highway, ${Math.round(r.arterial * 100)}% main roads`),
      x && h('p.why', x.text));
    el.dataset.id = r.id;
    return [el, x?.factors && h('details', h('summary', 'Why this score?'),
      h('p.small.muted', 'How each thing raised or lowered this route compared with the average option.'),
      bars(x.factors, { signed: true, format: v => (v * 100).toFixed(1) }),
      h('p.small.muted', `Fit ${x.score.S.toFixed(2)}, your past acceptance ${x.score.A.toFixed(2)}, model certainty ${x.score.M.toFixed(2)}. Weights: `
        + x.layers.map(l => `${{ static: 'you', temporal: 'timing', environment: 'conditions', cognitive: 'stress' }[l.name]} ${Math.round(l.weight * 100)}%`).join(', ') + '.'))];
  };
  const go = live => e => sel == null ? toast('Tap the route you would take first.') : busy(e.target, async () => {
    await api(`trips/${res.trip}/start`, { route: sel, drive_mode: live ? 'live' : 'virtual' });
    startDrive(res.trip, routes.find(r => r.id === sel), req.dest, live);
  });
  show(h('h1', 'Which one would you take?'),
    res.stress?.stressed && h('div.state.hot', 'Signs of driving stress. Simpler routes count for more right now.'),
    routes.map(card),
    h('div.stack', h('button.btn.main.wide', { onclick: go(false) }, 'Take this route (simulated drive)'),
      here && h('button.btn.wide', { onclick: go(true) }, 'Drive it with GPS'),
      here && h('p.small.muted', 'Real driving: start it before you move and let a passenger handle the phone. Always follow road signs over this app.')),
    h('p.small.muted', 'Times are estimates from road type and time of day, not live traffic.'));
  draw(); M.fit(routes.flatMap(r => r.line));
}

function startDrive(trip, route, dest, live) {
  const left = h('div.big', mins(route.minutes)), km = h('div.muted'), bar = h('b'), state = h('div.state', { hidden: study() }, 'Driving calmly');
  const btns = h('div.stack',
    h('button.btn.wide', { onclick: e => busy(e.target, () => drive.reroute('reroute')) }, 'Recalculate'),
    !live && h('button.btn.wide', { onclick: e => busy(e.target, () => drive.reroute('off_route')) }, 'Turn off this route'),
    h('button.btn.danger.wide', { onclick: e => busy(e.target, () => end(false)) }, 'Give up this trip'));
  let ended = false;
  const end = async completed => {
    if (ended) return; ended = true;
    drive.stop();
    try {
      const r = await api(`trips/${trip}/finish`, { completed, followed_share: Math.max(0, Math.min(1, drive.share)) });
      drive = null; me = r.profile; after(trip, r, completed);
    } catch (e) {
      ended = false; toast(e.message);
      btns.replaceChildren(h('button.btn.main.wide', { onclick: ev => busy(ev.target, () => end(completed)) }, 'Save trip again'));
    }
  };
  show(h('h1', live ? 'Driving' : 'Simulated drive'), left, km, h('div.progress', bar), state,
    h('p.muted', 'Do what you would do on the road. Stay on the route, or change it if it annoys you.'), btns);
  drive = new Drive(trip, route, dest, live, u => {
    left.textContent = mins(u.minutes); km.textContent = `${(u.left / 1000).toFixed(1)} km left`;
    bar.style.width = u.share * 100 + '%';
    if (u.stress) {
      state.className = 'state' + (u.stress.stressed ? ' hot' : '');
      state.textContent = u.stress.stressed ? 'Signs of driving stress noticed' : `Route changes in the last 5 minutes: ${u.stress.counts.reroute + u.stress.counts.off_route}`;
    }
  }, () => busy(null, () => end(true)));
  nav();
}

function after(trip, r, completed) {
  nav(0); M.clear();
  const form = h('form', { onsubmit: e => {
    e.preventDefault();
    busy($('.main', form), async () => {
      await api(`trips/${trip}/survey`, Object.fromEntries(['trust', 'understood', 'fit'].map(k => [k, +picked(form, k)]))); home();
    });
  } },
    h('p', 'Think about the route marked "Recommended" for this trip.'),
    likert('trust', 'I trusted the recommendation.', 'Strongly disagree', 'Strongly agree'),
    likert('understood', 'I understood why it was recommended.', 'Strongly disagree', 'Strongly agree'),
    likert('fit', 'It fitted how I like to drive.', 'Strongly disagree', 'Strongly agree'),
    h('button.btn.main.wide', { type: 'submit' }, 'Next'));
  show(h('h1', completed ? 'You have arrived' : 'Trip ended'),
    study() ? form : [h('div.note', ACTIONS[r.action]),
      h('div.stack', h('button.btn.main.wide', { onclick: home }, 'Plan another trip'), h('button.btn.wide', { onclick: profile }, 'See what it learned'))]);
}

function susForm() {
  const form = h('form', { onsubmit: e => {
    e.preventDefault();
    busy($('.main', form), async () => { await api('sus', { answers: SUS.map((_, i) => +picked(form, 's' + i)) }); me = await api('me'); home(); });
  } }, h('h1', 'Last step: 10 quick questions'), h('p.muted', 'About the whole system. Go with your first reaction.'),
    SUS.map((q, i) => likert('s' + i, `${i + 1}. ${q}`, 'Strongly disagree', 'Strongly agree')),
    h('button.btn.main.wide', { type: 'submit' }, 'Finish'));
  show(form);
}
function thanks() {
  show(h('h1', 'All done. Thank you!'), h('p', `Your answers are saved under code ${me.code}. Keep it if you may want your data removed later.`));
}
function finished() {
  show(h('h1', 'All done. Thank you!'), h('p', `Your answers are saved under code ${me.code}. Keep it if you may want your data removed later.`),
    h('button.btn.main.wide', { onclick: profile }, 'See what it learned about you'));
}

async function profile() {
  if (drive) return;
  await busy(null, async () => {
    me = await api('me'); nav(1); M.clear();
    const blind = study() && nextTask(), t = me.theta, d = me.drift;
    show(h('h1', blind || surveying() ? 'My data' : 'What it learned about you'), h('p.muted', `Your code: ${me.code}`),
      surveying() ? h('p', me.survey_done ? 'Your survey answers are saved.' : 'Nothing is saved until you finish the survey, apart from the figures for the routes you were shown.')
        : blind ? h('p', 'You can see what the system learned once you finish the study trips.') : [
        h('p', !d.trips_seen ? 'Nothing yet. Take a few trips first.' : d.active ? 'Your choices have been drifting from the predictions, so it is adjusting.'
          : 'Your recent choices are in line with the predictions.'),
        h('h2', 'What counts in your suggestions'),
        bars(['You', 'Timing', 'Conditions'].map((name, i) => ({ name, value: me.weights[i] })), { full: 1, format: v => Math.round(v * 100) + '%' }),
        h('h2', 'How your taste has shifted'),
        t.some(v => Math.abs(v) > .01) ? bars(ATTRS.map((name, i) => ({ name, value: t[i] })), { signed: true, format: v => (v > 0 ? '+' : '') + v.toFixed(1) })
          : h('p.muted', 'No shift from your starting preferences.'),
        h('p.small.muted', `${me.trips} trips, ${d.updates} adjustments, ${d.suppressed} trips ignored because of stress, ${d.rollbacks} undone.`),
        me.history.length > 0 && h('details', h('summary', 'Recent trips'), h('ol', me.history.map(x => h('li.small', ACTIONS[x.action]))))],
      h('h2', 'Your data'),
      h('div.stack', h('button.btn.wide', { onclick: e => busy(e.target, async () => {
        const a = h('a', { href: URL.createObjectURL(new Blob([JSON.stringify(await api('me/export'), null, 1)], { type: 'application/json' })), download: `cogninav-${me.code}.json` });
        a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); }) }, 'Download my data'),
        h('button.btn.danger.wide', { onclick: e => { if (confirm('Delete everything saved about you? This cannot be undone.'))
          busy(e.target, async () => { await api('me', null, 'DELETE'); saved.token = null; me = null; join(); toast('Your data was deleted.'); }); } }, 'Delete my data')));
  });
}

busy(null, async () => {
  conf = await api('config'); M.initMap(conf.bbox);
  if (saved.token) me = await api('me');
  me ? home() : join();
});
