/**
 * Activity — where a subject spends its time on one camera (heatmap) and the routes it
 * takes (paths), drawn over that camera's own reference frame.
 *
 * One camera at a time, because positions are normalised to that camera's frame.
 * One camera *position* at a time as well: a camera that was moved during the range has
 * two incompatible coordinate systems, so the view warns and lets the reader pick which
 * position to look at rather than overlaying them.
 */
import { fetchLabels } from '/app-static/js/shared/api/labels.js';
import { fetchSourceList } from '/app-static/js/shared/api/sources.js';
import { fetchWatchProfiles, updateWatchProfile } from '/app-static/js/shared/api/watchProfiles.js';
import {
  cameraPoseRefUrl,
  dismissCameraPose,
  fetchPresenceHeatmap,
  fetchPresencePaths,
  fetchPresenceSummary,
} from '/app-static/js/shared/api/presence.js';
import { parseApiDate } from '/app-static/js/shared/time.js';
import { flattenHierarchy } from '/app-static/js/ui/labelList.js';
import { Logger, toast } from '/app-static/js/ui/utils/index.js';

const PREF_KEY = 'nvr.activity';
const PATH_LIMIT = 1000;
const RANGES = [
  { key: '1d', text: 'Last 24 hours', days: 1 },
  { key: '7d', text: 'Last 7 days', days: 7 },
  { key: '30d', text: 'Last 30 days', days: 30 },
  { key: '90d', text: 'Last 90 days', days: 90 },
  { key: 'custom', text: 'Custom…', days: null },
];
// Heat: one warm hue, transparent → opaque. Paths: one blue ramp, older → newer.
const HEAT_RGB = [255, 140, 40];
const PATH_OLD = [27, 100, 190];
const PATH_NEW = [204, 227, 253];

/** Released on re-render: the stage it watches is replaced each time the tab is opened. */
let _resizeObserver = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function _loadPrefs() {
  try {
    return JSON.parse(localStorage.getItem(PREF_KEY) || '{}') || {};
  } catch {
    return {};
  }
}

function _savePrefs(state) {
  try {
    const { labelUuid, sourceUuid, rangeKey, customStart, customEnd, showHeat, showPaths, includeChildren } = state;
    localStorage.setItem(
      PREF_KEY,
      JSON.stringify({ labelUuid, sourceUuid, rangeKey, customStart, customEnd, showHeat, showPaths, includeChildren }),
    );
  } catch {
    // Storage disabled; the view still works for this session.
  }
}

function _localDayStart(value) {
  const [y, m, d] = String(value).split('-').map(Number);
  return new Date(y, m - 1, d);
}

function _localDayValue(date) {
  const pad = n => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function _range(state) {
  const choice = RANGES.find(r => r.key === state.rangeKey) || RANGES[1];
  if (choice.days != null) {
    const end = new Date();
    return { start: new Date(end.getTime() - choice.days * 86400000), end };
  }
  const start = state.customStart ? _localDayStart(state.customStart) : new Date(Date.now() - 7 * 86400000);
  const endDay = state.customEnd ? _localDayStart(state.customEnd) : new Date();
  const end = new Date(endDay.getFullYear(), endDay.getMonth(), endDay.getDate() + 1);
  return { start, end: end > start ? end : new Date(start.getTime() + 86400000) };
}

export function formatDuration(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(s < 36000 ? 1 : 0)} h`;
}

function _when(date) {
  return date.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

function _decodeGrid(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function _mix(a, b, t) {
  return a.map((v, i) => Math.round(v + (b[i] - v) * t));
}

/** Labels a profile records, widened to descendants the way the watcher widens them. */
function _recordedLabels(profiles, labelsMap) {
  const children = new Map();
  for (const l of labelsMap.values()) {
    const p = l.parentUuid ?? null;
    if (!children.has(p)) children.set(p, []);
    children.get(p).push(l.uuid);
  }
  const out = new Set();
  for (const p of profiles.values()) {
    if (p.enabled === false) continue;
    const stack = [...(p.heatmapLabelUuidsJson || [])];
    for (const u of stack) out.add(u);
    if (p.heatmapIncludeDescendants === false) continue;
    while (stack.length) {
      for (const c of children.get(stack.pop()) || []) {
        if (!out.has(c)) {
          out.add(c);
          stack.push(c);
        }
      }
    }
  }
  return out;
}

/**
 * Build the Activity page into a container.
 *
 * @param {{ target?: string }} [opts]
 */
export async function renderActivity({ target = 'nvr-activity-box' } = {}) {
  const container = document.getElementById(target);
  if (!container) return;
  container.innerHTML = '';
  const page = el('div', 'activity');
  page.dataset.testid = 'activity';
  container.appendChild(page);

  let labelsMap = new Map();
  let sourcesMap = new Map();
  let profiles = new Map();
  try {
    [labelsMap, sourcesMap, profiles] = await Promise.all([
      fetchLabels().catch(() => new Map()),
      fetchSourceList().catch(() => new Map()),
      fetchWatchProfiles().catch(() => new Map()),
    ]);
  } catch (err) {
    Logger.error(err);
  }

  const watchedSources = new Set();
  for (const p of profiles.values()) for (const s of p.sources || []) watchedSources.add(s.sourceUuid);
  const cameras = [...sourcesMap.values()]
    .filter(s => watchedSources.size === 0 || watchedSources.has(s.uuid))
    .sort((a, b) => (a.name || '').localeCompare(b.name || ''));

  const prefs = _loadPrefs();
  const state = {
    labelUuid: prefs.labelUuid || null,
    sourceUuid: prefs.sourceUuid || null,
    rangeKey: prefs.rangeKey || '7d',
    customStart: prefs.customStart || _localDayValue(new Date(Date.now() - 7 * 86400000)),
    customEnd: prefs.customEnd || _localDayValue(new Date()),
    showHeat: prefs.showHeat !== false,
    showPaths: prefs.showPaths !== false,
    includeChildren: prefs.includeChildren !== false,
    poseUuid: null,
  };

  // ── toolbar ──
  const toolbar = el('div', 'event-filters__row activity__toolbar');
  page.appendChild(toolbar);
  const field = (label, control) => {
    const f = el('label', 'event-filters__field');
    f.append(el('span', 'event-filters__label', label), control);
    toolbar.appendChild(f);
    return f;
  };

  const subjectSel = el('select');
  subjectSel.dataset.testid = 'activity-subject';
  field('Subject', subjectSel);
  const cameraSel = el('select');
  cameraSel.dataset.testid = 'activity-camera';
  field('Camera', cameraSel);
  const rangeSel = el('select');
  rangeSel.dataset.testid = 'activity-range';
  for (const r of RANGES) rangeSel.appendChild(new Option(r.text, r.key));
  rangeSel.value = state.rangeKey;
  field('When', rangeSel);
  const startInput = Object.assign(el('input'), { type: 'date', value: state.customStart });
  const endInput = Object.assign(el('input'), { type: 'date', value: state.customEnd });
  const startField = field('From', startInput);
  const endField = field('To', endInput);

  const toggles = el('div', 'activity__toggles');
  const toggle = (text, checked, testid) => {
    const box = Object.assign(el('input'), { type: 'checkbox', checked });
    box.dataset.testid = testid;
    const lab = el('label', 'activity__toggle');
    lab.append(box, document.createTextNode(` ${text}`));
    toggles.appendChild(lab);
    return box;
  };
  const heatBox = toggle('Heatmap', state.showHeat, 'activity-show-heat');
  const pathsBox = toggle('Paths', state.showPaths, 'activity-show-paths');
  const childBox = toggle('Include child labels', state.includeChildren, 'activity-children');
  toolbar.appendChild(toggles);

  const notices = el('div', 'activity__notices');
  notices.dataset.testid = 'activity-notices';
  page.appendChild(notices);

  const summary = el('div', 'activity__summary');
  summary.dataset.testid = 'activity-summary';
  page.appendChild(summary);

  const stage = el('div', 'activity__stage');
  stage.dataset.testid = 'activity-stage';
  const img = el('img', 'activity__frame');
  img.alt = '';
  const canvas = el('canvas', 'activity__overlay');
  const tooltip = el('div', 'activity__tooltip');
  tooltip.hidden = true;
  stage.append(img, canvas, tooltip);
  page.appendChild(stage);

  const legend = el('div', 'activity__legend');
  page.appendChild(legend);

  // ── data ──
  let summaryRows = [];
  let heat = null; // { grid, w, h, max, total }
  let paths = [];
  let hoverPath = null;
  let loadSeq = 0;

  function recordedSet() {
    return _recordedLabels(profiles, labelsMap);
  }

  function subjectSeconds(labelUuid) {
    const wanted = new Set([labelUuid]);
    if (state.includeChildren) {
      const stack = [labelUuid];
      while (stack.length) {
        const u = stack.pop();
        for (const l of labelsMap.values()) {
          if ((l.parentUuid ?? null) === u && !wanted.has(l.uuid)) {
            wanted.add(l.uuid);
            stack.push(l.uuid);
          }
        }
      }
    }
    const bySource = new Map();
    for (const r of summaryRows) {
      if (wanted.has(r.labelUuid)) bySource.set(r.sourceUuid, (bySource.get(r.sourceUuid) || 0) + r.totalS);
    }
    return bySource;
  }

  function fillSubjects() {
    const recorded = recordedSet();
    const withData = new Set(summaryRows.map(r => r.labelUuid));
    subjectSel.innerHTML = '';
    subjectSel.appendChild(new Option('Choose a subject…', ''));
    for (const l of flattenHierarchy(labelsMap)) {
      const mark = withData.has(l.uuid) || recorded.has(l.uuid) ? '● ' : '';
      subjectSel.appendChild(new Option(`${'  '.repeat(l.depth)}${mark}${l.name || l.uuid}`, l.uuid));
    }
    if (!state.labelUuid || !labelsMap.has(state.labelUuid)) {
      const best = [...summaryRows].sort((a, b) => b.totalS - a.totalS)[0];
      state.labelUuid = best?.labelUuid || null;
    }
    subjectSel.value = state.labelUuid || '';
  }

  function fillCameras() {
    const seconds = state.labelUuid ? subjectSeconds(state.labelUuid) : new Map();
    cameraSel.innerHTML = '';
    for (const c of cameras) {
      const s = seconds.get(c.uuid);
      cameraSel.appendChild(new Option(s ? `${c.name} · ${formatDuration(s)}` : c.name || c.uuid, c.uuid));
    }
    if (!state.sourceUuid || !cameras.some(c => c.uuid === state.sourceUuid) || (!seconds.get(state.sourceUuid) && seconds.size)) {
      const best = [...seconds.entries()].sort((a, b) => b[1] - a[1])[0];
      state.sourceUuid = best?.[0] || cameras[0]?.uuid || null;
    }
    cameraSel.value = state.sourceUuid || '';
  }

  async function loadSummary() {
    const { start, end } = _range(state);
    try {
      summaryRows = await fetchPresenceSummary({ start, end });
    } catch (err) {
      Logger.error(err);
      summaryRows = [];
    }
    fillSubjects();
    fillCameras();
  }

  /**
   * The positions a reader can pick between: every camera position overlapping the
   * range, plus — first — history recorded with no position at all (backfilled from
   * saved clips), which is shown on its own because nothing says which view it is.
   */
  function positionsFor(poses, withData) {
    const out = [];
    if (withData.has('')) {
      out.push({ key: '', pose: null, text: 'Earlier, from saved clips', unverified: true });
    }
    poses.forEach((p, i) => {
      const started = parseApiDate(p.startedAt);
      const ended = p.endedAt ? parseApiDate(p.endedAt) : null;
      out.push({
        key: p.uuid,
        pose: p,
        text: ended ? `${_when(started)} – ${_when(ended)}` : `Since ${_when(started)}`,
        dismissable: i > 0,
      });
    });
    return out;
  }

  function renderNotices(positions) {
    notices.innerHTML = '';
    const label = labelsMap.get(state.labelUuid);
    if (label && !recordedSet().has(state.labelUuid)) {
      const box = el('div', 'notices-bar__item--info activity__notice');
      box.dataset.testid = 'activity-not-recorded';
      box.append(el('span', null, `${label.name}’s location is not being recorded. `));
      const btn = el('button', 'outline activity__notice-btn', `Record ${label.name}’s location`);
      btn.type = 'button';
      btn.addEventListener('click', () => void optIn(label));
      box.appendChild(btn);
      notices.appendChild(box);
    }
    if (positions.length <= 1) return;
    const box = el('div', 'notices-bar__item--warning activity__notice');
    box.dataset.testid = 'activity-moved-warning';
    const moves = positions.filter(p => p.dismissable).map(p => _when(parseApiDate(p.pose.startedAt)));
    const parts = [];
    if (moves.length) parts.push(`This camera moved during this range (${moves.join(', ')}).`);
    if (positions.some(p => p.unverified)) {
      parts.push('Some of this history was recovered from saved clips, from before move detection was running.');
    }
    box.append(el('div', null, `⚠ ${parts.join(' ')} Positions don’t line up, so each is shown on its own — pick one:`));
    const chips = el('div', 'activity__poses');
    for (const position of positions) {
      const active = position.key === state.poseUuid;
      const chip = el('button', active ? 'activity__pose is-active' : 'activity__pose outline', position.text);
      chip.type = 'button';
      chip.dataset.testid = 'activity-pose';
      chip.setAttribute('aria-pressed', String(active));
      chip.addEventListener('click', () => {
        state.poseUuid = position.key;
        void load();
      });
      chips.appendChild(chip);
      if (!position.dismissable) continue;
      const undo = el('button', 'activity__pose-dismiss secondary outline', 'Not a move');
      undo.type = 'button';
      undo.title = 'The camera did not really move — merge this position into the one before it.';
      undo.dataset.testid = 'activity-pose-dismiss';
      undo.addEventListener('click', async () => {
        try {
          await dismissCameraPose(position.key);
          state.poseUuid = null;
          toast('Merged the two camera positions', 3000, 'success');
          await load();
        } catch (err) {
          toast(err.message, 5000, 'error');
        }
      });
      chips.appendChild(undo);
    }
    box.appendChild(chips);
    notices.appendChild(box);
  }

  async function optIn(label) {
    // Profiles watching this camera; if none name it, every profile.
    const all = [...profiles.values()];
    const targets = all.filter(p => (p.sources || []).some(s => s.sourceUuid === state.sourceUuid));
    try {
      for (const p of targets.length ? targets : all) {
        const current = new Set(p.heatmapLabelUuidsJson || []);
        current.add(label.uuid);
        await updateWatchProfile(p.uuid, { heatmapLabelUuidsJson: [...current] });
      }
      profiles = await fetchWatchProfiles();
      toast(`Recording ${label.name}’s location — the first data appears within about 5 minutes`, 6000, 'success');
      renderNotices([]);
      fillSubjects();
    } catch (err) {
      toast(err.message, 6000, 'error');
    }
  }

  async function load() {
    const seq = ++loadSeq;
    _savePrefs(state);
    startField.hidden = endField.hidden = state.rangeKey !== 'custom';
    heat = null;
    paths = [];
    if (!state.labelUuid || !state.sourceUuid) {
      summary.textContent = 'Choose a subject and a camera.';
      renderNotices([]);
      draw();
      return;
    }
    const { start, end } = _range(state);
    const query = {
      sourceUuid: state.sourceUuid,
      labelUuid: state.labelUuid,
      start,
      end,
      includeDescendants: state.includeChildren,
    };
    summary.textContent = 'Loading…';
    let heatRes;
    let pathRes;
    try {
      [heatRes, pathRes] = await Promise.all([
        fetchPresenceHeatmap(query),
        state.showPaths ? fetchPresencePaths({ ...query, limit: PATH_LIMIT }) : { paths: [], poses: [] },
      ]);
    } catch (err) {
      if (seq !== loadSeq) return;
      summary.textContent = `Could not load activity: ${err.message}`;
      return;
    }
    if (seq !== loadSeq) return;

    const poses = heatRes.poses;
    const withData = new Set(heatRes.segments.map(sg => sg.poseUuid));
    for (const p of pathRes.paths || []) withData.add(p.poseUuid || '');
    const positions = positionsFor(poses, withData);
    if (!positions.some(p => p.key === state.poseUuid)) {
      const latestWithData = [...positions].reverse().find(p => withData.has(p.key));
      state.poseUuid = (latestWithData || positions[positions.length - 1])?.key ?? null;
    }
    const segment = heatRes.segments.find(sg => sg.poseUuid === state.poseUuid) || null;
    // Unverified history has no reference frame of its own; the newest view is the best guess.
    const pose = poses.find(p => p.uuid === state.poseUuid) || poses[poses.length - 1] || null;

    renderNotices(positions);

    if (segment) {
      const grid = _decodeGrid(segment.gridB64);
      const nonzero = Array.from(grid).filter(v => v > 0).sort((a, b) => a - b);
      // 98th percentile, so one spot a cat slept in all week doesn't wash out the rest.
      const max = nonzero.length ? nonzero[Math.min(nonzero.length - 1, Math.floor(nonzero.length * 0.98))] : 0;
      heat = { grid, w: segment.gridW, h: segment.gridH, max, total: segment.totalS };
    }
    paths = (pathRes.paths || []).filter(p => (p.poseUuid || '') === (state.poseUuid ?? ''));

    const ref = pose?.refs?.find(r => r.regime === 'day') || pose?.refs?.[0] || null;
    if (pose && ref) {
      img.src = cameraPoseRefUrl(pose.uuid, ref.capturedAt);
      stage.style.aspectRatio = `${ref.width || 16} / ${ref.height || 9}`;
      img.hidden = false;
    } else {
      img.removeAttribute('src');
      img.hidden = true;
      stage.style.aspectRatio = '16 / 9';
    }

    const labelName = labelsMap.get(state.labelUuid)?.name || 'Subject';
    const camName = sourcesMap.get(state.sourceUuid)?.name || 'this camera';
    const rangeText = RANGES.find(r => r.key === state.rangeKey)?.text?.toLowerCase() || '';
    if (!heat && !paths.length) {
      summary.textContent = `No location history for ${labelName} on ${camName} in this range.`;
    } else {
      const bits = [`${labelName} on ${camName}: ${formatDuration(heat?.total || 0)} seen`];
      if (state.rangeKey !== 'custom') bits[0] += ` · ${rangeText}`;
      if (state.showPaths) {
        bits.push(`${paths.length} path${paths.length === 1 ? '' : 's'}`);
      }
      summary.textContent = bits.join(' · ');
      if (state.showPaths && (pathRes.paths || []).length >= PATH_LIMIT) {
        const oldest = parseApiDate(pathRes.paths[pathRes.paths.length - 1].startedAt);
        const note = el('div', 'activity__capped', `Showing only the newest ${PATH_LIMIT} paths, since ${_when(oldest)}. Narrow the range to see older ones.`);
        note.dataset.testid = 'activity-paths-capped';
        summary.appendChild(note);
      }
    }
    renderLegend();
    draw();
  }

  function renderLegend() {
    legend.innerHTML = '';
    if (state.showHeat && heat) {
      const item = el('div', 'activity__legend-item');
      const bar = el('span', 'activity__legend-bar activity__legend-bar--heat');
      item.append(el('span', null, 'Less time'), bar, el('span', null, `More (${formatDuration(heat.max)}+ in one spot)`));
      legend.appendChild(item);
    }
    if (state.showPaths && paths.length) {
      const item = el('div', 'activity__legend-item');
      const bar = el('span', 'activity__legend-bar activity__legend-bar--paths');
      item.append(el('span', null, 'Older path'), bar, el('span', null, 'Newer · click a path to open its clip'));
      legend.appendChild(item);
    }
  }

  // ── drawing ──
  function canvasGeometry() {
    const rect = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  function draw() {
    const { w, h, dpr } = canvasGeometry();
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    if (state.showHeat && heat && heat.max > 0) {
      const off = document.createElement('canvas');
      off.width = heat.w;
      off.height = heat.h;
      const octx = off.getContext('2d');
      const image = octx.createImageData(heat.w, heat.h);
      for (let i = 0; i < heat.grid.length; i++) {
        const v = Math.min(1, heat.grid[i] / heat.max);
        if (v <= 0) continue;
        // Square root: time-in-place is heavily skewed, and linear alpha hides all but the bed.
        const a = Math.sqrt(v);
        image.data[i * 4] = HEAT_RGB[0];
        image.data[i * 4 + 1] = Math.round(HEAT_RGB[1] + (230 - HEAT_RGB[1]) * a * 0.6);
        image.data[i * 4 + 2] = HEAT_RGB[2];
        image.data[i * 4 + 3] = Math.round(40 + 200 * a);
      }
      octx.putImageData(image, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.filter = `blur(${Math.round((w / heat.w) * 0.7)}px)`;
      ctx.drawImage(off, 0, 0, w, h);
      ctx.restore();
    }
    if (state.showPaths && paths.length) {
      const n = paths.length;
      // Oldest first, so newer paths are drawn on top.
      [...paths].reverse().forEach((p, i) => {
        const t = n === 1 ? 1 : i / (n - 1);
        const highlighted = hoverPath === p;
        const [r, g, b] = highlighted ? [255, 255, 255] : _mix(PATH_OLD, PATH_NEW, t);
        const pts = p.points.map(([, x, y]) => [x * w, y * h]);
        if (pts.length < 2) return;
        ctx.save();
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.strokeStyle = `rgba(${r},${g},${b},${highlighted ? 1 : 0.45 + 0.5 * t})`;
        ctx.lineWidth = (highlighted ? 4 : 2) * dpr;
        ctx.beginPath();
        pts.forEach(([x, y], k) => (k === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
        ctx.stroke();
        ctx.fillStyle = ctx.strokeStyle;
        const [sx, sy] = pts[0];
        ctx.beginPath();
        ctx.arc(sx, sy, 3 * dpr, 0, Math.PI * 2);
        ctx.fill();
        const [ex, ey] = pts[pts.length - 1];
        ctx.beginPath();
        ctx.arc(ex, ey, 4.5 * dpr, 0, Math.PI * 2);
        ctx.lineWidth = 2 * dpr;
        ctx.stroke();
        ctx.restore();
      });
    }
  }

  function nearestPath(px, py, w, h, radius) {
    let best = null;
    let bestD = radius;
    for (const p of paths) {
      const pts = p.points.map(([, x, y]) => [x * w, y * h]);
      for (let k = 1; k < pts.length; k++) {
        const [ax, ay] = pts[k - 1];
        const [bx, by] = pts[k];
        const dx = bx - ax;
        const dy = by - ay;
        const len2 = dx * dx + dy * dy || 1;
        const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
        const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
        if (d < bestD) {
          bestD = d;
          best = p;
        }
      }
    }
    return best;
  }

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const { w, h, dpr } = canvasGeometry();
    const px = (e.clientX - rect.left) * dpr;
    const py = (e.clientY - rect.top) * dpr;
    const found = state.showPaths ? nearestPath(px, py, w, h, 10 * dpr) : null;
    if (found !== hoverPath) {
      hoverPath = found;
      draw();
    }
    let text = null;
    if (found) {
      const start = parseApiDate(found.startedAt);
      const end = parseApiDate(found.endedAt);
      text = `${found.labelName || ''} · ${_when(start)} · ${formatDuration((end - start) / 1000)}`
        + (found.eventUuid ? ' · click to open the clip' : '');
    } else if (state.showHeat && heat) {
      const col = Math.min(heat.w - 1, Math.floor((px / w) * heat.w));
      const row = Math.min(heat.h - 1, Math.floor((py / h) * heat.h));
      const seconds = heat.grid[row * heat.w + col];
      if (seconds > 0) text = `About ${formatDuration(seconds)} here`;
    }
    canvas.style.cursor = found?.eventUuid ? 'pointer' : 'default';
    tooltip.hidden = !text;
    if (text) {
      tooltip.textContent = text;
      tooltip.style.left = `${e.clientX - rect.left + 12}px`;
      tooltip.style.top = `${e.clientY - rect.top + 12}px`;
    }
  });
  canvas.addEventListener('mouseleave', () => {
    tooltip.hidden = true;
    if (hoverPath) {
      hoverPath = null;
      draw();
    }
  });
  canvas.addEventListener('click', async () => {
    if (!hoverPath?.eventUuid) return;
    const { openEventClipAt } = await import('/app-static/js/app/nvr/events/main.js');
    await openEventClipAt(hoverPath.eventUuid);
  });

  _resizeObserver?.disconnect();
  _resizeObserver = new ResizeObserver(() => draw());
  _resizeObserver.observe(stage);

  // ── wiring ──
  subjectSel.addEventListener('change', () => {
    state.labelUuid = subjectSel.value || null;
    state.poseUuid = null;
    fillCameras();
    void load();
  });
  cameraSel.addEventListener('change', () => {
    state.sourceUuid = cameraSel.value || null;
    state.poseUuid = null;
    void load();
  });
  rangeSel.addEventListener('change', async () => {
    state.rangeKey = rangeSel.value;
    await loadSummary();
    await load();
  });
  for (const input of [startInput, endInput]) {
    input.addEventListener('change', async () => {
      state.customStart = startInput.value;
      state.customEnd = endInput.value;
      await loadSummary();
      await load();
    });
  }
  heatBox.addEventListener('change', () => {
    state.showHeat = heatBox.checked;
    _savePrefs(state);
    renderLegend();
    draw();
  });
  pathsBox.addEventListener('change', () => {
    state.showPaths = pathsBox.checked;
    void load();
  });
  childBox.addEventListener('change', () => {
    state.includeChildren = childBox.checked;
    fillCameras();
    void load();
  });

  await loadSummary();
  await load();
}
