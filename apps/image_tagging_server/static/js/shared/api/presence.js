import { apiFetch } from './apiUtils.js';

/**
 * Presence history: where a subject spent its time on one camera (heatmap), the routes
 * it took (paths), and the camera positions those were recorded under.
 *
 * Every read is scoped to one camera because coordinates are normalised to that
 * camera's frame; a heatmap summed across cameras would mean nothing.
 */

async function _get(path, params) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) qs.set(k, String(v));
  }
  const res = await apiFetch(`/api/presence/${path}?${qs}`);
  const data = await res.json();
  if (!res.ok || data.status !== 'success') {
    throw new Error(data.message || `Failed to fetch ${path}`);
  }
  return data;
}

/**
 * @returns {Promise<{segments: Array<object>, poses: Array<object>}>}
 *   One segment per camera position with data; `poses` lists every position that
 *   overlaps the range, with or without data.
 */
export async function fetchPresenceHeatmap({ sourceUuid, labelUuid, start, end, includeDescendants = true }) {
  const data = await _get('heatmap', {
    source_uuid: sourceUuid,
    label_uuid: labelUuid,
    start: start.toISOString(),
    end: end.toISOString(),
    include_descendants: includeDescendants,
  });
  return { segments: data.segments || [], poses: data.poses || [] };
}

/** @returns {Promise<{paths: Array<object>, poses: Array<object>}>} newest first */
export async function fetchPresencePaths({ sourceUuid, labelUuid, start, end, includeDescendants = true, limit = 300 }) {
  const data = await _get('paths', {
    source_uuid: sourceUuid,
    label_uuid: labelUuid,
    start: start.toISOString(),
    end: end.toISOString(),
    include_descendants: includeDescendants,
    limit,
  });
  return { paths: data.paths || [], poses: data.poses || [] };
}

/** Seconds recorded per (camera, label) in the range. */
export async function fetchPresenceSummary({ start, end }) {
  const data = await _get('summary', { start: start.toISOString(), end: end.toISOString() });
  return data.rows || [];
}

/** URL of a camera position's reference frame — the heatmap's background. */
export function cameraPoseRefUrl(poseUuid, capturedAt = '') {
  // `capturedAt` busts the cache when the reference is refreshed in place.
  return `/api/presence/poses/${encodeURIComponent(poseUuid)}/ref?v=${encodeURIComponent(capturedAt)}`;
}

/** Declare a detected move false, merging the position into the one before it. */
export async function dismissCameraPose(poseUuid) {
  const res = await apiFetch(`/api/presence/poses/${encodeURIComponent(poseUuid)}/dismiss`, { method: 'POST' });
  const data = await res.json();
  if (!res.ok || data.status !== 'success') {
    throw new Error(data.message || 'Could not dismiss the camera move');
  }
  return data.pose;
}
