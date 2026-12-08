/** Bounded retries for transient public Zenodo GET failures only.
 * Does not alter the original extractor, file contents, CRC validation or selection.
 */
import { pathToFileURL } from 'node:url';

export const MAX_RETRIES = 4; // One initial attempt plus at most four retries.
const RETRY_STATUS = new Set([408, 429, 500, 502, 503, 504]);
const RETRY_CODE = new Set(['ECONNRESET', 'ETIMEDOUT']);
const MAX_SERVER_WAIT_MS = 300_000;

function errorCode(error) {
  let value = error;
  for (let depth = 0; value && depth < 6; depth++, value = value.cause) {
    if (RETRY_CODE.has(value.code)) return value.code;
  }
  return null;
}

export function retryDelay(response, retryIndex, now = Date.now()) {
  const backoff = 2000 * (2 ** retryIndex);
  const raw = response?.headers?.get('retry-after');
  if (!raw) return backoff;
  const trimmed = raw.trim();
  const seconds = /^\d+(?:\.\d+)?$/.test(trimmed) ? Number(trimmed) : null;
  const when = seconds === null ? Date.parse(trimmed) : now + seconds * 1000;
  if (!Number.isFinite(when)) return backoff;
  const requested = Math.max(0, when - now);
  // Refuse rather than retry earlier than a long server-requested delay.
  if (requested > MAX_SERVER_WAIT_MS) return null;
  return Math.max(backoff, requested);
}

export function makeRetryFetch(nativeFetch, {
  sleep = ms => new Promise(resolve => setTimeout(resolve, ms)),
  now = () => Date.now(),
  log = message => console.warn(message),
} = {}) {
  return async function boundedZenodoFetch(input, init = {}) {
    const raw = typeof input === 'string' || input instanceof URL ? String(input) : input.url;
    const url = new URL(raw);
    const method = String(init.method || (typeof input === 'object' && input.method) || 'GET').toUpperCase();
    if (url.hostname !== 'zenodo.org' || method !== 'GET') return nativeFetch(input, init);
    const signal = init.signal || (typeof input === 'object' ? input.signal : undefined);
    for (let retryIndex = 0; ; retryIndex++) {
      let response;
      try {
        if (signal?.aborted) signal.throwIfAborted();
        response = await nativeFetch(input, init);
      } catch (error) {
        const code = errorCode(error);
        if (!code || retryIndex >= MAX_RETRIES || signal?.aborted) throw error;
        const delay = 2000 * (2 ** retryIndex);
        log(JSON.stringify({event:'zenodo_retry', retry:retryIndex+1, max_retries:MAX_RETRIES, code, wait_ms:delay}));
        await sleep(delay);
        continue;
      }
      if (!RETRY_STATUS.has(response.status) || retryIndex >= MAX_RETRIES || signal?.aborted) return response;
      const delay = retryDelay(response, retryIndex, now());
      if (delay === null) {
        log(JSON.stringify({event:'zenodo_retry_stopped', status:response.status, reason:'Retry-After exceeds 300 seconds; not retrying early'}));
        return response;
      }
      try { await response.body?.cancel(); } catch { /* Response discarded, no payload accepted. */ }
      log(JSON.stringify({event:'zenodo_retry', retry:retryIndex+1, max_retries:MAX_RETRIES, status:response.status, wait_ms:delay}));
      await sleep(delay);
    }
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  globalThis.fetch = makeRetryFetch(globalThis.fetch);
  // Original process.argv[2] remains the requested output directory.
  await import('../fedsynth_meta/extract_cases.mjs');
}
