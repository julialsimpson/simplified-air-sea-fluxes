/*
  charts.js — tiny SVG helpers shared by the interactive figures (no external libraries).
  Created 2026-12-11.
*/
const NS = 'http://www.w3.org/2000/svg';

export function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export function scale(d0, d1, r0, r1) {
  const f = (x) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
  f.domain = [d0, d1]; f.range = [r0, r1];
  f.invert = (y) => d0 + ((y - r0) / (r1 - r0)) * (d1 - d0);
  return f;
}

export function ticks(lo, hi, n = 5) {
  const step0 = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

export function axes(svg, x, y, { xlabel = '', ylabel = '', xt = null, yt = null, fmt = (v) => v } = {}) {
  const g = el('g', { class: 'axis' }, svg);
  const [x0, x1] = x.range, [y0, y1] = y.range;
  for (const t of yt || ticks(...y.domain)) {
    el('line', { x1: x0, x2: x1, y1: y(t), y2: y(t), 'stroke-width': 1 }, g);
    const tx = el('text', { x: x0 - 6, y: y(t) + 4, 'text-anchor': 'end', class: 'tick' }, g);
    tx.textContent = fmt(t);
  }
  for (const t of xt || ticks(...x.domain)) {
    el('line', { x1: x(t), x2: x(t), y1: y0, y2: y0 + 4, 'stroke-width': 1 }, g);
    const tx = el('text', { x: x(t), y: y0 + 17, 'text-anchor': 'middle', class: 'tick' }, g);
    tx.textContent = fmt(t);
  }
  el('line', { x1: x0, x2: x1, y1: y0, y2: y0, 'stroke-width': 1 }, g);
  if (xlabel) {
    const t = el('text', { x: (x0 + x1) / 2, y: y0 + 36, 'text-anchor': 'middle', 'font-size': 12 }, g);
    t.textContent = xlabel;
  }
  if (ylabel) {
    const t = el('text', { transform: `translate(16,${(y0 + y1) / 2}) rotate(-90)`, 'text-anchor': 'middle', 'font-size': 12 }, g);
    t.textContent = ylabel;
  }
  return g;
}

let tipEl;
export function tip(html, evt) {
  if (!tipEl) { tipEl = document.createElement('div'); tipEl.className = 'tooltip'; document.body.appendChild(tipEl); }
  if (!html) { tipEl.style.opacity = 0; return; }
  tipEl.innerHTML = html;
  const pad = 14, w = tipEl.offsetWidth;
  const x = evt.clientX + pad + w > window.innerWidth ? evt.clientX - pad - w : evt.clientX + pad;
  tipEl.style.left = `${x}px`; tipEl.style.top = `${evt.clientY + pad}px`; tipEl.style.opacity = 1;
}

export function segmented(container, options, onChange, initial) {
  container.innerHTML = '';
  container.className = 'seg';
  const btns = options.map(([value, label]) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = label; b.dataset.value = value;
    b.setAttribute('aria-pressed', value === initial);
    b.onclick = () => { btns.forEach((x) => x.setAttribute('aria-pressed', x === b)); onChange(value); };
    container.appendChild(b);
    return b;
  });
}

export function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
