import { $, bars, h, toast } from './util.js';

let key = sessionStorage.getItem('adminKey') || '';
const get = async path => {
  const r = await fetch('api/admin/' + path, { headers: { 'X-Admin-Key': encodeURIComponent(key) === key ? key : '' } });
  if (!r.ok) throw new Error(r.status === 401 ? 'That key is not right.' : 'Could not load results.');
  return r;
};
const pct = v => v == null ? 'n/a' : Math.round(v * 100) + '%', num = v => v == null ? 'n/a' : v.toFixed(2);
const REASONS = { faster: 'Faster', shorter: 'Shorter', less_traffic: 'Less traffic', better_road: 'Better road', safer: 'Safer',
  fewer_signals: 'Fewer signals', no_toll: 'No toll', familiar: 'Familiar', other: 'Other' };
const tile = (label, value) => h('div.tile', h('div.muted.small', label), h('div.big', String(value)));

function login() {
  const f = h('form', { onsubmit: e => { e.preventDefault(); key = f.key.value.trim(); load(); } },
    h('label.f', { htmlFor: 'key' }, 'Researcher key'), h('input', { type: 'password', id: 'key', name: 'key', required: true }),
    h('p.muted.small', 'It was printed when the server started, and is in data/admin_key.txt.'),
    h('button.btn.main', 'Open results'));
  $('#out').replaceChildren(f);
}
async function save(name) {
  try {
    const a = h('a', { href: URL.createObjectURL(await (await get(name)).blob()), download: name });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) { toast(e.message); }
}
async function load() {
  try {
    const s = await (await get('summary')).json();
    sessionStorage.setItem('adminKey', key);
    const label = c => `${c.ranking === 'fastest' ? 'Fastest first' : 'Adaptive'}, ${c.explained ? 'explained' : 'no explanation'}`;
    const v = s.survey, dev = s.devices;
    $('#out').replaceChildren(
      h('div.tiles', tile('Joined', s.participants), tile('Took a trip', s.active), tile('Finished trips', s.trips),
        tile('Trips with stress', s.stressed_trips), tile(`Usability (SUS, n=${s.sus_n})`, s.sus_mean == null ? 'n/a' : s.sus_mean.toFixed(1))),
      s.trips ? [h('h2', 'How often people took the recommended route'),
        bars(s.cells.map(c => ({ name: label(c), value: c.accepted_top ?? 0 })), { full: 1, format: pct }),
        h('h2', 'By condition'),
        h('div.scroll', h('table', h('thead', h('tr', ['Condition', 'Trips', 'People', 'Took top route', 'Followed fully', 'Trust', 'Understood', 'Fit'].map(t => h('th', t)))),
          h('tbody', s.cells.map(c => h('tr', [label(c), c.trips, c.participants, pct(c.accepted_top), pct(c.full_adherence), num(c.trust), num(c.understood), num(c.fit)].map(v => h('td', String(v)))))))),
        h('h2', 'Would each method have picked the route the person took?'),
        bars([['Fastest route', 'fastest'], ['No learning', 'no_learning'], ['Adaptive', 'adaptive']].map(([name, k]) => ({ name, value: s.agreement[k] ?? 0 })), { full: 1, format: pct }),
        h('p.muted.small', 'These are running averages. For significance tests and paper tables, run the study analysis script.')].flat()
        .reduce((a, b) => (a.append(b), a), h('div')) : h('p', 'No finished study trips yet. Share the link to get started.'),
      h('h2', 'Real-trip survey'),
      v.n ? h('div', h('div.tiles', tile('Completed', v.n), tile('Switched when late', pct(v.switched_when_late)), tile('Stress when late (1 to 5)', num(v.late_stress)),
        tile(`Back to usual next day (of ${v.switched_n} who switched)`, pct(v.returned_after_switch)), tile('Switched for good', pct(v.switched_for_good)),
        tile('Usual route not listed', v.not_listed)),
      h('h2', 'Why they take their usual route'), bars(Object.entries(REASONS).map(([k, name]) => ({ name, value: v.reasons[k] })), { full: 1, format: pct }))
        : h('p', 'No completed surveys yet. It is the first step of the study.'),
      dev.n ? h('div', h('h2', 'Devices'), h('p.muted.small', `Phone or computer model, from the browser. Known for ${dev.n} of ${s.participants + s.explorers} people.`),
        bars(dev.models.map(([name, c]) => ({ name, value: c })), { format: String }),
        h('p.muted.small', dev.types.map(([t, c]) => `${c} ${t}`).join(', '))) : null,
      h('h2', 'Download'), h('div.links', h('button.btn', { onclick: () => save('trips.csv') }, 'Trips (CSV)'),
        h('button.btn', { onclick: () => save('participants.csv') }, 'Participants (CSV)'), h('button.btn', { onclick: () => save('survey.csv') }, 'Survey (CSV)'), h('button.btn', { onclick: load }, 'Refresh')));
  } catch (e) { sessionStorage.removeItem('adminKey'); login(); toast(e.message); }
}
key ? load() : login();
