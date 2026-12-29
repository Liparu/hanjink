// Handwritten Chinese and Japanese characters, read from pen strokes. In the browser and in Node.
//
//   import { load } from './js/hanjink.js';
//   const zh = await load('zh', { models: './models/' });
//   await zh.recognize(strokes);          // [{ char: '千', probability: 0.98 }, ...]
//   await zh.check(strokes, '王');        // { ok: false, reason: 'other', looksLike: '千', ... }
//
// strokes: an array of strokes, each an array of points [x, y]. y grows downwards; any unit, size and position will do.
// The order and the direction of the strokes play no part. Nothing leaves the device.

const NEAR = 0.2 / 57; // points closer than this share of the drawing's longer side add nothing to the picture

// ONNX Runtime: the one passed in, the global `ort` of its <script> file, or the installed package
async function runtime(ort) {
  if (ort) return ort;
  if (globalThis.ort) return globalThis.ort;
  return import('onnxruntime-web');
}

async function read(file) {
  if (/^file:/.test(file)) {
    const { readFile } = await import('node:fs/promises');
    return new Uint8Array(await readFile(new URL(file)));
  }
  const answer = await fetch(file);
  if (!answer.ok) throw new Error(`${file}: ${answer.status}`);
  if (/text\/html/.test(answer.headers.get('content-type'))) throw new Error(`${file}: a web page came instead of the model; give load() the address of the models folder: { models: '/models/' }`);
  return new Uint8Array(await answer.arrayBuffer());
}

export function pack(strokes) {
  const drawn = strokes.filter(s => s.length);
  if (!drawn.length) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of drawn) for (const [x, y] of s) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const near = Math.max(x1 - x0, y1 - y0) * NEAR, points = [], number = [];
  drawn.forEach((s, i) => {
    let last = null;
    s.forEach((p, j) => {
      if (last === null || j === s.length - 1 || Math.abs(p[0] - last[0]) >= near || Math.abs(p[1] - last[1]) >= near) {
        points.push(p[0] - x0, p[1] - y0);
        number.push(BigInt(i));
        last = p;
      }
    });
  });
  return { points: Float32Array.from(points), number: BigInt64Array.from(number) };
}

export class Recognizer {
  constructor(ort, session, meta) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.script = meta.script;
    this.chars = meta.chars;
    this.index = new Map(meta.chars.map((c, i) => [c, i]));
    this.queue = Promise.resolve();
  }

  _run({ points, number }, expected = 0) {
    const { Tensor } = this.ort, n = number.length;
    const go = () => this.session.run({
      points: new Tensor('float32', points, [1, n, 2]),
      stroke: new Tensor('int64', number, [1, n]),
      expected: new Tensor('int64', BigInt64Array.of(BigInt(expected)), [1]),
    });
    const result = this.queue.then(go); // one at a time: a session does not run twice at once
    this.queue = result.catch(() => {});
    return result;
  }

  // The most probable characters: [{ char, probability }, ...]. only: choose just from these characters (string, array or Set).
  async recognize(strokes, { count = 10, only = null } = {}) {
    const packed = pack(strokes);
    if (!packed) return [];
    const scores = (await this._run(packed)).scores.data;
    const pick = only === null ? this.chars.map((_, i) => i)
      : [...new Set([...only].filter(c => this.index.has(c)).map(c => this.index.get(c)))].sort((a, b) => a - b);
    if (!pick.length) return [];
    const top = pick.reduce((m, i) => Math.max(m, scores[i]), -Infinity);
    const sum = pick.reduce((m, i) => m + Math.exp(scores[i] - top), 0);
    return pick.sort((a, b) => scores[b] - scores[a]).slice(0, count)
      .map(i => ({ char: this.chars[i], probability: Math.exp(scores[i] - top) / sum }));
  }

  // Is this drawing the expected character, whole and correct?
  // strictness: 1, 2 or 5 = about how many of a hundred right drawings get questioned.
  // ok: true, false, or null when the model does not know the expected character
  // reason: null, 'other' (looks like another character), 'incomplete' (something is missing), 'empty' or 'unknown'
  // looksLike: another character that is more probable than the expected one, else null; with ok true the drawing passes, but could be read either way
  async check(strokes, expected, { strictness = 2 } = {}) {
    const none = { ok: null, reason: 'unknown', looksLike: null, margin: null, complete: null };
    if (!this.index.has(expected)) return none;
    const packed = pack(strokes);
    if (!packed) return { ...none, ok: false, reason: 'empty' };
    const limit = this.meta.thresholds[`${strictness}%`];
    const out = await this._run(packed, this.index.get(expected));
    const other = this.chars[Number(out.other.data[0])], margin = out.margin.data[0], complete = out.complete.data[0];
    const least = (limit.strict[expected] ?? '').includes(other) ? 0 : limit.margin;
    const reason = margin < least ? 'other' : complete < limit.complete ? 'incomplete' : null;
    return { ok: reason === null, reason, looksLike: margin < 0 || reason === 'other' ? other : null, margin, complete };
  }
}

// script: 'zh' (simplified Chinese), 'zh-tw' (traditional Chinese) or 'ja' (Japanese)
// models: address of the folder (in Node also a path) with <script>.onnx and <script>.json; ort: ONNX Runtime, when it is neither global nor installed
export async function load(script = 'zh', { models, ort } = {}) {
  const engine = await runtime(ort);
  let from = import.meta.url;
  if (models && globalThis.document) from = document.baseURI;
  else if (models && globalThis.process?.versions?.node) from = (await import('node:url')).pathToFileURL(process.cwd() + '/').href;
  const base = new URL(models ? String(models).replace(/\/?$/, '/') : '../models/', from);
  const [net, meta] = await Promise.all([read(new URL(`${script}.onnx`, base).href), read(new URL(`${script}.json`, base).href)]);
  const session = await engine.InferenceSession.create(net, { executionProviders: ['wasm'] });
  return new Recognizer(engine, session, JSON.parse(new TextDecoder().decode(meta)));
}

const loaded = new Map();
const get = (script, options) => {
  if (!loaded.has(script)) loaded.set(script, load(script, options).catch(e => { loaded.delete(script); throw e; }));
  return loaded.get(script);
};

// The short way: the model of a script loads at the first call.
export const recognize = async (strokes, script = 'zh', options = {}) => (await get(script, options)).recognize(strokes, options);
export const check = async (strokes, expected, script = 'zh', options = {}) => (await get(script, options)).check(strokes, expected, options);
