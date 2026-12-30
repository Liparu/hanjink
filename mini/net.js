'use strict';
// --- numbers out of the text: an arithmetic decoder whose digits are the 94 printable ASCII characters ---
function decoder(text) {
  const TOP = 94 ** 6;
  let at = 0, range = TOP * 94, code = 0;
  const digit = () => { let c; do c = text.charCodeAt(at++); while (c < 33); return c === c ? c - 33 : 0; };   // line breaks do not count
  for (let i = 0; i < 7; i++) code = code * 94 + digit();
  const bit = (p, i) => {                       // p[i], p[i + 1]: how often a 1 came here, remembered for short and for long
    const split = Math.floor(range / 65536) * (p[i] + p[i + 1] >> 1), one = code < split;
    if (one) { range = split; p[i] += 65536 - p[i] >> 4; p[i + 1] += 65536 - p[i + 1] >> 7; }
    else { code -= split; range -= split; p[i] -= p[i] >> 4; p[i + 1] -= p[i + 1] >> 7; }
    while (range < TOP) { range *= 94; code = code * 94 + digit(); }
    return one;
  };
  const half = new Int32Array(2), even = () => bit(half.fill(32768), 0);
  return (n, row) => {                          // n whole numbers; the size of the neighbours tells how large the next one will be
    const out = new Int16Array(n), p = new Int32Array(9 * 40).fill(32768);
    let fine = 0;                               // so many of the last binary digits are written as they are, without guessing
    for (let j = 0; j < 4; j++) fine = 2 * fine + even();
    const size = i => Math.abs(out[i] >> fine);
    for (let i = 0; i < n; i++) {
      const c = 40 * Math.min(8, (i % row ? size(i - 1) : 0) + (i % row > 1 ? size(i - 2) : 0) + (i < row ? 0 : size(i - row)));
      let m = 0;
      if (!bit(p, c)) {
        const minus = bit(p, c + 2);
        for (m = 1; bit(p, c + 2 + 2 * m);) m++;
        if (minus) m = -m;
      }
      for (let j = 0; j < fine; j++) m = 2 * m + even();
      out[i] = m;
    }
    return out;
  };
}

// --- strokes to picture: how close every pixel is to the nearest line, and which way that line runs ---
const SIZE = 64, MARGIN = 3, WIDTH = 2.4, REACH = 2, PRESS = 3.5, LEAN = .8, SAME = 1e-3, CLOSED = .01;

function paint(strokes) {
  const x = [], y = [], last = [], { min, max, abs, sqrt, sign, hypot } = Math;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) for (const [u, v] of s) { x0 = min(x0, u); x1 = max(x1, u); y0 = min(y0, v); y1 = max(y1, v); }
  const long = max(x1 - x0, y1 - y0) || 1, near = .2 / 57;
  for (const s of strokes) s.forEach(([u, v], j) => {        // points that lie closer than a fifth of a pixel to the last one add nothing
    const a = (u - x0) / long, b = (v - y0) / long, k = x.length - 1;
    if (j && j < s.length - 1 && abs(a - x[k]) < near && abs(b - y[k]) < near) return;
    x.push(a); y.push(b); last.push(false);
    if (j) last[k] = false;
    last[k + 1] = true;
  });
  x1 = (x1 - x0) / long; y1 = (y1 - y0) / long;
  const n = x.length, tiny = 1e-3 * max(x1, y1) + 1e-9;
  let a = 0, b = x1, c = 0, d = y1;
  for (let round = 0; round < 2; round++) {                  // the frame: two standard deviations of the ink from its centre, so that a long tail does not shrink the rest
    let wx = 0, wy = 0, mx = 0, my = 0, sx = 0, sy = 0;
    for (let i = 0; i < n; i++) {
      if (last[i] && i && !last[i - 1]) continue;
      const dx = last[i] ? 0 : x[i + 1] - x[i], dy = last[i] ? 0 : y[i + 1] - y[i], u = x[i] + dx / 2, v = y[i] + dy / 2, h = hypot(dx, dy) + tiny;
      if (a - tiny <= u && u <= b + tiny) { wx += h; mx += h * u; sx += h * (u * u + dx * dx / 12); }
      if (c - tiny <= v && v <= d + tiny) { wy += h; my += h * v; sy += h * (v * v + dy * dy / 12); }
    }
    const cx = mx / wx, cy = my / wy, fx = REACH * sqrt(max(0, sx / wx - cx * cx)) + tiny, fy = REACH * sqrt(max(0, sy / wy - cy * cy)) + tiny;
    a = max(0, cx - fx); b = min(x1, cx + fx); c = max(0, cy - fy); d = min(y1, cy + fy);
  }
  const side = max(b - a, d - c), wide = (min(side, x1) - (b - a)) / max(a + x1 - b, 1e-12), high = (min(side, y1) - (d - c)) / max(c + y1 - d, 1e-12);
  a -= a * wide; b += (x1 - b) * wide; c -= c * high; d += (y1 - d) * high;
  const scale = (SIZE - 1 - 2 * MARGIN) / max(side, 1e-6);
  const place = (q, from, to) => {                           // what sticks out of the frame is pressed into the margin
    const half = (to - from) / 2 * scale, t = (q - (from + to) / 2) * scale, over = abs(t) - half;
    return (over <= 0 ? t : sign(t) * (half + PRESS * (1 - Math.exp(-over / PRESS)))) + (SIZE - 1) / 2;
  };
  for (let i = 0; i < n; i++) { x[i] = place(x[i], a, b); y[i] = place(y[i], c, d); }
  const way = new Array(n), all = SIZE * SIZE, dist = new Float64Array(all).fill(1e9), many = new Uint16Array(all), out = new Float64Array(3 * all);
  for (let i = 0, from = 0; i < n; i++) if (last[i]) {       // every stroke counts as drawn to the right and down, however it was drawn
    const f = y[i] - y[from] + LEAN * (x[i] - x[from]);
    way.fill(abs(f) < CLOSED ? 0 : sign(f), from, i + 1);
    from = i + 1;
  }
  const r = WIDTH / 2 + 1;
  for (const second of [false, true]) for (let i = 0; i < n; i++) {
    const ax = x[i], ay = y[i], bx = last[i] ? ax : x[i + 1], by = last[i] ? ay : y[i + 1], vx = bx - ax, vy = by - ay, ll = vx * vx + vy * vy + 1e-6;
    if (second && ll < 2e-6) continue;
    const gx = way[i] * vx / sqrt(ll), gy = way[i] * vy / sqrt(ll);
    for (let v = max(0, min(ay, by) - r | 0), v1 = min(SIZE - 1, (max(ay, by) + r | 0) + 1); v <= v1; v++)
      for (let u = max(0, min(ax, bx) - r | 0), u1 = min(SIZE - 1, (max(ax, bx) + r | 0) + 1); u <= u1; u++) {
        const t = min(1, max(0, ((u - ax) * vx + (v - ay) * vy) / ll)), ex = u - ax - t * vx, ey = v - ay - t * vy, q = ex * ex + ey * ey, k = v * SIZE + u;
        if (!second) { if (q < dist[k]) dist[k] = q; } else if (q <= dist[k] + SAME) { out[3 * k + 1] += gx; out[3 * k + 2] += gy; many[k]++; }
      }
  }
  for (let k = 0; k < all; k++) {
    const q = min(1, max(0, .5 + WIDTH / 2 - sqrt(dist[k]))), m = q / max(1, many[k]);
    out[3 * k] = q; out[3 * k + 1] *= m; out[3 * k + 2] *= m;
  }
  return { c: 3, n: SIZE, v: out };
}

// --- the network: conv, relu, keep (remember this map) and add (the remembered one); a list of steps over square maps { c channels, n x n points, v: for every point its channels } ---
// Every layer with weights is a convolution, either from all channels to all (groups 1) or every channel for itself.
// About half of the numbers between the layers are zero, so the first kind adds up only what the others bring, four at a time.
function layer(read, c, [, outs, k = 1, stride = 1, groups = 1, pad = k >> 1]) {
  const row = c / groups * k * k, middle = read(1, 1)[0], size = read(outs, outs), bias = read(outs, outs), w = read(outs * row, row);
  const by = new Float64Array(outs * row);                    // by[tap][out]; a tap is a place under the kernel and, with groups 1, a channel there
  for (let o = 0; o < outs; o++) for (let j = 0; j < row; j++) {
    const tap = groups > 1 ? j : j % (k * k) * c + (j / (k * k) | 0);
    by[tap * outs + o] = w[o * row + j] * 2 ** ((middle + size[o]) / 16);
  }
  const base = Float64Array.from(bias, b => b / 512), from = new Int32Array(row + 4), much = new Float64Array(row + 4);
  return ({ n, v }) => {
    const to = (n + 2 * pad - k) / stride + 1 | 0, out = new Float64Array(outs * to * to);
    for (let y = 0, q = 0; y < to; y++) for (let x = 0; x < to; x++, q += outs) {
      out.set(base, q);
      let many = 0;
      for (let j = 0; j < k * k; j++) {
        const yy = y * stride - pad + (j / k | 0), xx = x * stride - pad + j % k;
        if (yy < 0 || xx < 0 || yy >= n || xx >= n) continue;
        const at = (yy * n + xx) * c;
        if (groups > 1) { for (let o = 0, t = j * c; o < c; o++, t++) out[q + o] += by[t] * v[at + o]; }
        else for (let i = 0; i < c; i++) if (v[at + i] !== 0) { from[many] = (j * c + i) * outs; much[many++] = v[at + i]; }
      }
      while (many % 4) { from[many] = 0; much[many++] = 0; }
      for (let t = 0; t < many; t += 4) {
        const m0 = much[t], m1 = much[t + 1], m2 = much[t + 2], m3 = much[t + 3];
        let a = from[t], b = from[t + 1], d = from[t + 2], e = from[t + 3];
        for (let o = q, end = q + outs; o < end; o++) out[o] += m0 * by[a++] + m1 * by[b++] + m2 * by[d++] + m3 * by[e++];
      }
    }
    return { c: outs, n: to, v: out };
  };
}

const each = (x, f) => ({ ...x, v: x.v.map(f) }), relu = v => (v > 0 ? v : 0);
function network(steps, text) {
  const read = decoder(text), run = [];
  let c = 3;
  for (const step of steps) {
    const [name, a] = step;
    if (name === 'conv') { run.push([name, layer(read, c, step)]); c = a; }
    else run.push([name]);
  }
  return strokes => {
    let x = paint(strokes);
    let kept;
    for (const [name, f] of run) {
      if (name === 'conv') x = f(x);
      else if (name === 'relu') x = each(x, relu);
      else if (name === 'keep') kept = x.v;
      else if (name === 'add') x = each(x, (v, i) => v + kept[i]);
    }
    return x.v;
  };
}

// --- the characters: the national standard GB 2312 in its own order, which the browser knows, and the rest by name ---
function characters(rest) {
  const codes = [];
  for (let r = 0xb0; r < 0xf8; r++) for (let c = 0xa1; c < 0xff; c++) if (r !== 0xd7 || c < 0xfa) codes.push(r, c);
  return [...new TextDecoder('gb2312').decode(Uint8Array.from(codes)) + rest];
}
