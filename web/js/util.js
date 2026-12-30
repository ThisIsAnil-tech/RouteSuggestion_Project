export const $ = (s, el = document) => el.querySelector(s);

/** h('p.muted', {onclick}, children...) - text is always escaped. */
export function h(spec, props, ...kids) {
  const [tag, ...cls] = spec.split('.');
  const el = document.createElement(tag || 'div');
  if (cls.length) el.className = cls.join(' ');
  if (props == null || typeof props !== 'object' || props instanceof Node || Array.isArray(props)) {
    if (props != null) kids.unshift(props);
  } else {
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k in el && k !== 'list') el[k] = v; else el.setAttribute(k, v === true ? '' : v);
    }
  }
  el.append(...kids.flat(9).filter(k => k != null && k !== false));
  return el;
}

let timer;
export function toast(msg) {
  const t = $('#toast');
  t.textContent = msg; t.classList.add('on');
  clearTimeout(timer); timer = setTimeout(() => t.classList.remove('on'), 4000);
}

export const saved = {
  get token() { return localStorage.getItem('cogninav'); },
  set token(v) { v ? localStorage.setItem('cogninav', v) : localStorage.removeItem('cogninav'); },
};

export async function api(path, body, method) {
  let res;
  try {
    res = await fetch('api/' + path, {
      method: method || (body ? 'POST' : 'GET'),
      headers: { 'Content-Type': 'application/json', ...(saved.token && { 'X-Token': saved.token }) },
      body: body && JSON.stringify(body),
    });
  } catch { throw new Error('Cannot reach the server. Check your connection and try again.'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const e = new Error(typeof data.detail === 'string' ? data.detail : 'Something was not filled in correctly.');
    e.status = res.status; throw e;
  }
  return data;
}

export function radios(name, options, value, cls = '') {
  return h('div.pick' + cls, options.map(([v, label, hint]) => h('label',
    h('input', { type: 'radio', name, value: v, checked: v === value, required: true }),
    h('span', label, hint && h('small', hint)))));
}
export const picked = (form, name) => form.querySelector(`[name=${name}]:checked`)?.value;

export function likert(name, text, low, high) {
  return h('fieldset', h('legend', text),
    h('div.scale', [1, 2, 3, 4, 5].map(n => h('label',
      h('input', { type: 'radio', name, value: n, required: true }), h('span', String(n))))),
    h('div.ends', h('span', low), h('span', high)));
}

/** Horizontal bars; signed bars grow from the middle. */
export function bars(rows, { signed = false, full, format = v => v.toFixed(2) } = {}) {
  const max = full || Math.max(...rows.map(r => Math.abs(r.value)), 1e-9);
  return h('div.bars', rows.map(({ name, value }) => {
    const b = h('b' + (value < 0 ? '.neg' : '')), w = Math.abs(value) / max * (signed ? 50 : 100);
    b.style.width = w + '%'; b.style.left = signed ? (value < 0 ? 50 - w : 50) + '%' : 0;
    return h('div.bar' + (signed ? '' : '.pos'), h('span', name), h('i', b), h('em', format(value)));
  }));
}
export const mins = m => m >= 60 ? `${Math.floor(m / 60)} h ${Math.round(m % 60)} min` : `${Math.round(m)} min`;
