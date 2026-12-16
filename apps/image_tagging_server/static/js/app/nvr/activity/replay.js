/**
 * Path replay: which paths are moving at a given moment, and how far along they are.
 *
 * Pure — no DOM, no clock. Times are epoch milliseconds. Mirrored in the Home
 * Assistant card (`purrview-heatmap-card.js`), which has no build step shared with
 * this repo; keep the two in step.
 */

/** Real seconds a finished path stays highlighted, so a 20-second walk is visible at 1440×. */
export const FADE_REAL_S = 1.5;

/**
 * @param {Array<{startedAt: string, endedAt: string, points: number[][]}>} paths
 * @param {(value: string) => number} toMs
 */
export function buildTimeline(paths, toMs) {
  const entries = paths
    .filter(p => (p.points || []).length >= 2)
    .map(p => {
      const start = toMs(p.startedAt);
      return { path: p, start, end: Math.max(start, toMs(p.endedAt)) };
    })
    .sort((a, b) => a.start - b.start);
  return {
    entries,
    start: entries.length ? entries[0].start : 0,
    end: entries.reduce((m, e) => Math.max(m, e.end), entries.length ? entries[0].start : 0),
  };
}

/**
 * Where an entry is at `t`: `upcoming`, `live`, `fading` (with `f` 0→1 over `holdMs`
 * after it ended) or `done`.
 */
export function phaseAt(entry, t, holdMs) {
  if (t < entry.start) return { phase: 'upcoming' };
  if (t <= entry.end) return { phase: 'live' };
  if (holdMs > 0 && t < entry.end + holdMs) return { phase: 'fading', f: (t - entry.end) / holdMs };
  return { phase: 'done' };
}

/** The path's points up to `t`, the last one interpolated so the head moves smoothly. */
export function pointsUntil(entry, t) {
  const pts = entry.path.points;
  const rel = (t - entry.start) / 1000;
  if (rel < 0) return [];
  const out = [];
  for (let i = 0; i < pts.length; i++) {
    const [pt, x, y] = pts[i];
    if (pt <= rel) {
      out.push([x, y]);
      continue;
    }
    const [qt, qx, qy] = pts[i - 1];
    const k = pt > qt ? (rel - qt) / (pt - qt) : 1;
    out.push([qx + (x - qx) * k, qy + (y - qy) * k]);
    break;
  }
  return out;
}

/** True while anything is live or still fading at `t`. */
export function busyAt(timeline, t, holdMs) {
  for (const e of timeline.entries) {
    if (e.start > t) break;
    if (t <= e.end + holdMs) return true;
  }
  return false;
}

/** The start of the first path beginning after `t`, or null. */
export function nextStartAfter(timeline, t) {
  for (const e of timeline.entries) if (e.start > t) return e.start;
  return null;
}

/**
 * Move the playhead on by `dtMs` of data time. With `skipQuiet`, a playhead that lands
 * where nothing is moving jumps straight to the next path's start.
 */
export function advance(timeline, t, dtMs, { skipQuiet = true, holdMs = 0 } = {}) {
  let next = t + dtMs;
  if (skipQuiet && !busyAt(timeline, next, holdMs)) {
    const upcoming = nextStartAfter(timeline, t);
    if (upcoming != null && upcoming > next) next = upcoming;
  }
  return Math.min(next, timeline.end + holdMs);
}

/** Moving now, counting only live paths (not fading ones). */
export function liveCount(timeline, t) {
  let n = 0;
  for (const e of timeline.entries) {
    if (e.start > t) break;
    if (t <= e.end) n++;
  }
  return n;
}
