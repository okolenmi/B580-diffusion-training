/* What this browser remembers for its viewer. A convenience only: a browser may refuse to store (private mode, a full quota) and a
   kept value may be broken, and then reading gives the fallback and writing does nothing. */

export function readText(key, fallback = null, storage = globalThis.localStorage) {
  try { return storage.getItem(key) ?? fallback; } catch { return fallback; }
}

/** Whether it was stored. */
export function writeText(key, value, storage = globalThis.localStorage) {
  try {
    storage.setItem(key, value);
    return true;
  } catch (err) {
    console.warn(`not remembered: ${key}`, err); // otherwise "my layout never sticks" has nothing pointing at the cause
    return false;
  }
}

export function readJson(key, fallback = null, storage = globalThis.localStorage) {
  try { return JSON.parse(storage.getItem(key)) ?? fallback; } catch { return fallback; }
}

export const writeJson = (key, value, storage = globalThis.localStorage) => writeText(key, JSON.stringify(value), storage);

/** Whether the browser let it be removed. */
export function forget(key, storage = globalThis.localStorage) {
  try {
    storage.removeItem(key);
    return true;
  } catch {
    return false;
  }
}
