/*
  airsea.js — interactive figures for the simplified air-sea flux page.
  Created 2026-12-11. Data come from docs/data/*.json, written by web/export_web_data.py.
  The bulk formula below mirrors airsea_example/bulk.py; keep the two in step.
*/
import { el, scale, ticks, axes, tip, segmented, clear } from './charts.js';

const C = { s1: '#1E73A8', s2: '#C8553D', s3: '#8E5BB0', moss: '#ABA66F', ink: '#3A3C22', grid: '#E6DCCB', paper: '#FAF3EA', tint: '#DCD8B4' };
const fmt = (v, d = 2) => Number(v).toFixed(d);

/* ---------- bulk formula (mirror of bulk.py) ---------- */
const KAPPA = 0.4, G = 9.81, NU = 1.5e-5, RHO = 1.2, CP = 1004, LV = 2.5e6, CHARNOCK = 0.011;
const qsat = (TK, p = 1013) => { const t = TK - 273.15; const e = 6.112 * Math.exp((17.67 * t) / (t + 243.5)); return (0.622 * e) / (p - 0.378 * e); };
function bulk(W, tseaK, dT, RH, z) {
  W = Math.max(W, 0.3);
  let us = 0.035 * W, z0 = 1e-4;
  for (let i = 0; i < 6; i++) { z0 = (CHARNOCK * us * us) / G + (0.11 * NU) / us; us = (KAPPA * W) / Math.log(z / z0); }
  const cd = (KAPPA / Math.log(z / z0)) ** 2;
  const z0t = Math.min(1.15e-4, 5.5e-5 * ((z0 * us) / NU) ** -0.6);
  const ch = KAPPA ** 2 / (Math.log(z / z0) * Math.log(z / z0t));
  const dq = 0.98 * qsat(tseaK) - RH * qsat(tseaK - dT);
  return { cd, ch, tau: RHO * cd * W * W, qsen: RHO * CP * ch * W * dT, qlat: RHO * LV * ch * W * dq /* C_E = C_H when z_t = z_q */, dq };
}

async function load(name) { const r = await fetch(new URL(`../data/${name}`, import.meta.url)); return r.json(); }

/* ---------- 1. instrument heights ---------- */
async function heights() {
  const h = await load('heights.json');
  const svg = document.getElementById('heights');
  const x = scale(0, 26, 170, 740);
  axes(svg, x, scale(0, 1, 210, 20), { xlabel: 'Height above the sea surface (m)', yt: [], xt: [0, 5, 10, 15, 20, 25] });
  const rows = [['Synthetic pretraining data', 50], ['Ship record (training)', 105], ['Moorings (held out)', 165]];
  rows.forEach(([label, y]) => { const t = el('text', { x: 160, y: y + 4, 'text-anchor': 'end', 'font-size': 13 }, svg); t.textContent = label; });
  const band = el('rect', { x: x(2), y: 38, width: x(25) - x(2), height: 24, rx: 4, fill: C.moss, opacity: 0.55 }, svg);
  band.addEventListener('mousemove', (e) => tip('Synthetic heights: uniform from 2 to 25 m, drawn independently of the weather, for all three sensors.', e));
  band.addEventListener('mouseleave', () => tip());
  const maxRows = Math.max(...h.wind.map((d) => d.rows), ...h.temperature.map((d) => d.rows));
  const dot = (z, rows, y, color, label) => {
    const r = rows ? 3 + 11 * Math.sqrt(rows / maxRows) : 6;
    const c = el('circle', { cx: x(z), cy: y, r, fill: color, 'fill-opacity': 0.75, stroke: C.paper, 'stroke-width': 1.5 }, svg);
    c.addEventListener('mousemove', (e) => tip(`${label} at <b>${z} m</b>${rows ? `<br>${rows.toLocaleString()} hours` : ''}`, e));
    c.addEventListener('mouseleave', () => tip());
  };
  h.wind.forEach((d) => dot(d.z_m, d.rows, 97, C.s1, 'Ship wind sensor'));
  h.temperature.forEach((d) => dot(d.z_m, d.rows, 116, C.s2, 'Ship temperature/humidity sensor'));
  const moor = [[4.85, 'OOI wind', C.s1, 157], [5.85, 'OOI wind', C.s1, 157], [3.95, 'CLIMODE wind', C.s1, 157],
    [4.25, 'OOI temperature/humidity', C.s2, 176], [5.25, 'OOI temperature/humidity', C.s2, 176], [3.05, 'CLIMODE temperature/humidity', C.s2, 176]];
  moor.forEach(([z, label, col, y]) => dot(z, 0, y, col, label));
  const note = el('text', { x: x(4.6), y: 200, 'text-anchor': 'middle', 'font-size': 11, fill: '#5A5C36' }, svg);
  note.textContent = 'a factor of three below any ship';
}

/* ---------- 2. bulk explorer ---------- */
function bulkExplorer() {
  const ids = ['bw', 'bdt', 'brh', 'bts', 'bz'];
  const units = { bw: ' m/s', bdt: ' K', brh: '%', bts: ' °C', bz: ' m' };
  const svg = document.getElementById('bulk');
  const x = scale(2, 25, 70, 740), y = scale(0.6, 2.2, 250, 20);
  function draw() {
    const v = Object.fromEntries(ids.map((i) => [i, +document.getElementById(i).value]));
    ids.forEach((i) => { document.getElementById(`${i}-o`).textContent = v[i] + units[i]; });
    const W = v.bw, dT = v.bdt, RH = v.brh / 100, TK = v.bts + 273.15, z = v.bz;
    clear(svg);
    const ymax = Math.max(2.2, Math.ceil(bulk(W, TK, dT, RH, 2).cd * 1e3 * 5) / 5 + 0.2);
    const yy = scale(0.6, ymax, 250, 20);
    [[12, 21, 'ship record'], [3, 6, 'moorings']].forEach(([a, b, lab]) => {
      el('rect', { x: x(a), y: 20, width: x(b) - x(a), height: 230, fill: C.tint, opacity: 0.6 }, svg);
      const t = el('text', { x: (x(a) + x(b)) / 2, y: 34, 'text-anchor': 'middle', 'font-size': 11, fill: '#5A5C36' }, svg); t.textContent = lab;
    });
    axes(svg, x, yy, { xlabel: 'Measurement height (m)', ylabel: 'Drag coefficient × 10³', xt: [2, 5, 10, 15, 20, 25], fmt: (t) => (Number.isInteger(t) ? t : t.toFixed(1)) });
    let d = '';
    for (let zz = 2; zz <= 25.001; zz += 0.25) d += `${d ? 'L' : 'M'}${x(zz).toFixed(1)},${yy(bulk(W, TK, dT, RH, zz).cd * 1e3).toFixed(1)}`;
    el('path', { d, fill: 'none', stroke: C.s1, 'stroke-width': 2 }, svg);
    const b = bulk(W, TK, dT, RH, z);
    el('circle', { cx: x(z), cy: yy(b.cd * 1e3), r: 6, fill: C.s1, stroke: C.paper, 'stroke-width': 2 }, svg);
    const hit = el('rect', { x: 70, y: 20, width: 670, height: 230, fill: 'transparent' }, svg);
    hit.addEventListener('mousemove', (e) => {
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const zz = Math.min(25, Math.max(2, x.invert(pt.matrixTransform(svg.getScreenCTM().inverse()).x)));
      tip(`At ${zz.toFixed(1)} m: C<sub>D</sub> = ${(bulk(W, TK, dT, RH, zz).cd * 1e3).toFixed(3)} × 10⁻³`, e);
    });
    hit.addEventListener('mouseleave', () => tip());
    hit.addEventListener('click', (e) => {
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      document.getElementById('bz').value = Math.min(25, Math.max(2, x.invert(pt.matrixTransform(svg.getScreenCTM().inverse()).x))).toFixed(1); draw();
    });
    document.getElementById('bulk-readout').innerHTML = `
      <div><b>${(b.cd * 1e3).toFixed(3)}</b><span>drag coefficient × 10³ at ${z} m</span></div>
      <div><b>${b.tau.toFixed(3)}</b><span>momentum flux τ (N/m²)</span></div>
      <div><b>${b.qsen.toFixed(1)}</b><span>sensible heat flux (W/m²)</span></div>
      <div><b>${b.qlat.toFixed(1)}</b><span>latent heat flux (W/m²)</span></div>`;
  }
  ids.forEach((i) => document.getElementById(i).addEventListener('input', draw));
  draw();
}

/* ---------- 3. Sklar scatter ---------- */
async function sklar() {
  const s = await load('sklar.json');
  const svg = document.getElementById('sk');
  let arm = 'copula', xv = 'tsea', yv = 'W';
  const sx = document.getElementById('sk-x'), sy = document.getElementById('sk-y');
  for (const sel of [sx, sy]) s.variables.forEach((v) => { const o = document.createElement('option'); o.value = v; o.textContent = s.labels[v]; sel.appendChild(o); });
  sx.value = xv; sy.value = yv;
  const allVals = (v) => [...s.arms.copula[v], ...s.arms.independence[v]];
  const ext = (v) => { const a = allVals(v).slice().sort((p, q) => p - q); return [a[Math.floor(a.length * 0.002)], a[Math.ceil(a.length * 0.998) - 1]]; };
  function hist(vals, lo, hi, n = 30) {
    const h = new Array(n).fill(0);
    vals.forEach((v) => { const i = Math.floor(((v - lo) / (hi - lo)) * n); if (i >= 0 && i < n) h[i]++; });
    return h;
  }
  function draw() {
    clear(svg);
    const [x0, x1] = ext(xv), [y0, y1] = ext(yv);
    const x = scale(x0, x1, 80, 600), y = scale(y0, y1, 420, 110);
    axes(svg, x, y, { xlabel: s.labels[xv], ylabel: s.labels[yv], fmt: (t) => +t.toFixed(2) });
    const A = s.arms[arm], other = s.arms[arm === 'copula' ? 'independence' : 'copula'];
    const col = arm === 'copula' ? C.s1 : C.s2, ocol = arm === 'copula' ? C.s2 : C.s1;
    const g = el('g', {}, svg);
    A[xv].forEach((xx, i) => {
      if (xx < x0 || xx > x1 || A[yv][i] < y0 || A[yv][i] > y1) return;
      el('circle', { cx: x(xx).toFixed(1), cy: y(A[yv][i]).toFixed(1), r: 2.6, fill: col, 'fill-opacity': 0.35 }, g);
    });
    // marginal histograms: x along the top, y along the right
    const n = 30;
    const hx = hist(A[xv], x0, x1, n), hxo = hist(other[xv], x0, x1, n);
    const hy = hist(A[yv], y0, y1, n), hyo = hist(other[yv], y0, y1, n);
    const mx = Math.max(...hx, ...hxo), my = Math.max(...hy, ...hyo);
    const bw = (600 - 80) / n, bh = (420 - 110) / n;
    let po = '', pyo = '';
    hx.forEach((c, i) => el('rect', { x: 80 + i * bw + 1, y: 95 - (c / mx) * 75, width: bw - 2, height: (c / mx) * 75, fill: col, opacity: 0.55, rx: 1 }, svg));
    hxo.forEach((c, i) => { po += `${i ? 'L' : 'M'}${80 + i * bw},${95 - (c / mx) * 75}L${80 + (i + 1) * bw},${95 - (c / mx) * 75}`; });
    el('path', { d: po, fill: 'none', stroke: ocol, 'stroke-width': 1.5 }, svg);
    hy.forEach((c, i) => el('rect', { x: 615, y: 420 - (i + 1) * bh + 1, width: (c / my) * 120, height: bh - 2, fill: col, opacity: 0.55, rx: 1 }, svg));
    hyo.forEach((c, i) => { pyo += `${i ? 'L' : 'M'}${615 + (c / my) * 120},${420 - i * bh}L${615 + (c / my) * 120},${420 - (i + 1) * bh}`; });
    el('path', { d: pyo, fill: 'none', stroke: ocol, 'stroke-width': 1.5 }, svg);
    const hdr = el('text', { x: 80, y: 14, 'font-size': 12, fill: '#5A5C36' }, svg);
    hdr.textContent = `Showing the ${arm} dataset (filled); outline = ${arm === 'copula' ? 'independence' : 'copula'} dataset`;
    const i = s.variables.indexOf(xv), j = s.variables.indexOf(yv);
    const tau = (a) => (i === j ? 1 : s.arms[a].kendall_tau[i][j]);
    const obs = i < 4 && j < 4 ? (i === j ? 1 : s.observed_kendall_tau_drivers[i][j]) : null;
    document.getElementById('sk-readout').innerHTML = `
      <div><b>${fmt(tau('copula'))}</b><span>Kendall's τ, copula dataset</span></div>
      <div><b>${fmt(tau('independence'))}</b><span>Kendall's τ, independence dataset</span></div>
      <div><b>${obs === null ? 'derived' : fmt(obs)}</b><span>${obs === null ? 'humidity difference is computed, not fitted' : `Kendall's τ, ship record (${s.n_fit_rows.toLocaleString()} h)`}</span></div>`;
  }
  segmented(document.getElementById('sk-arm'), [['copula', 'Fitted copula'], ['independence', 'Independent']], (v) => { arm = v; draw(); }, arm);
  sx.onchange = () => { xv = sx.value; draw(); };
  sy.onchange = () => { yv = sy.value; draw(); };
  draw();
}

/* ---------- 4. pipeline ---------- */
function pipeline() {
  const steps = [
    ['Record', 'Ship observations', 'Quality-controlled hourly eddy-covariance fluxes from the NOAA PSL ship synthesis. Split by year so that training, validation, and test differ in campaign. In the example: only fitted summaries, in <code>data/driver_fit.json</code>.'],
    ['Fit', 'Marginals and copula', 'Fit a distribution to each driver (sea temperature, air-sea temperature difference, humidity, wind) and a copula for how they occur together, on the training years only. <code>scripts/fit_drivers.py</code>.'],
    ['Synthesize', 'Two datasets', 'Draw the same marginals twice: once through the fitted Student-t copula, once independently. Heights are drawn uniformly over 2–25 m. <code>airsea_example/synthetic.py</code>.'],
    ['Label', 'Bulk formula', 'Compute momentum, sensible, and latent heat fluxes for every synthetic state. The research version uses COARE 3.6; the example uses a neutral formula. <code>airsea_example/bulk.py</code>.'],
    ['Pretrain', '163-parameter network', 'A 6–16–3 tanh network learns the bulk formula from synthetic data alone, without seeing an observation. <code>airsea_example/network.py</code>.'],
    ['Fine-tune', 'First layer frozen or free', 'Continue training on observations. Freezing the first layer leaves only the output head trainable, which blocks the height shortcut.'],
    ['Test', 'Ship and mooring heights', 'Score on later ship campaigns at 16.6–21 m, and on moorings at 3–6 m that no training run sees. <code>python -m airsea_example.demo</code> does every step on toy data.'],
  ];
  const box = document.getElementById('steps'), detail = document.getElementById('step-detail');
  const btns = steps.map(([k, t, d], i) => {
    const b = document.createElement('button'); b.type = 'button';
    b.innerHTML = `<b>${i + 1}. ${k}</b>${t}`;
    b.onclick = () => { btns.forEach((x) => x.setAttribute('aria-pressed', x === b)); detail.innerHTML = `<h3>${i + 1}. ${t}</h3><p>${d}</p>`; };
    box.appendChild(b); return b;
  });
  btns[0].click();
}

/* ---------- 5. shortcut (toy) ---------- */
async function shortcut() {
  let s;
  try { s = await load('toy_sensitivity.json'); } catch { return; }
  const svg = document.getElementById('sc');
  let arm = 'copula';
  function draw() {
    clear(svg);
    const all = Object.values(s).flat().map((p) => p[1]);
    const nEp = Math.max(...Object.values(s).flat().map((p) => p[0]));
    const x = scale(0, nEp, 80, 740), y = scale(Math.floor(Math.min(...all) / 5) * 5, Math.ceil(Math.max(...all) / 5) * 5, 250, 20);
    axes(svg, x, y, { xlabel: 'Fine-tuning epoch', ylabel: 'Height share of first layer (%)' });
    const col = arm === 'copula' ? C.s1 : C.s2;
    [['trainable', null], ['frozen', '6 5']].forEach(([fc1, dash]) => {
      const pts = s[`${arm}|${fc1}`];
      const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
      el('path', { d, fill: 'none', stroke: col, 'stroke-width': 2, ...(dash ? { 'stroke-dasharray': dash } : {}) }, svg);
      const last = pts[pts.length - 1];
      const t = el('text', { x: x(last[0]) - 4, y: y(last[1]) - 8, 'text-anchor': 'end', 'font-size': 12 }, svg);
      t.textContent = `first layer ${fc1}`;
    });
    const hit = el('rect', { x: 80, y: 20, width: 660, height: 230, fill: 'transparent' }, svg);
    hit.addEventListener('mousemove', (e) => {
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const ep = Math.round(x.invert(pt.matrixTransform(svg.getScreenCTM().inverse()).x));
      const f = (k) => (s[`${arm}|${k}`].find((p) => p[0] === ep) || s[`${arm}|${k}`].at(-1))[1];
      tip(`Epoch ${ep}<br>trainable: ${f('trainable').toFixed(1)}%<br>frozen: ${f('frozen').toFixed(1)}%`, e);
    });
    hit.addEventListener('mouseleave', () => tip());
  }
  segmented(document.getElementById('sc-arm'), [['copula', 'Pretrained on copula data'], ['independence', 'Pretrained on independent data']], (v) => { arm = v; draw(); }, arm);
  draw();
}

heights(); bulkExplorer(); sklar(); pipeline(); shortcut();
