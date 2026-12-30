// Does the page compute what the network was trained to?  node test.mjs hanjink-mini.html drawings.json
// drawings.json: { drawings: [{ name, strokes, picture (3 x 64 x 64), top: [[character, score], ...] }] }, from the trainer
import fs from 'node:fs';
const [, , page, file] = process.argv, html = fs.readFileSync(page, 'utf8');
const part = id => html.match(new RegExp(`<script id="${id}"[^>]*>([\\s\\S]*?)</script>`))[1];
const { network, paint, characters } = new Function(`${part('net')}; return { network, paint, characters };`)();
const about = JSON.parse(part('about')), read = network(about.steps, part('weights')), chars = characters(about.rest);
let picture = 0, score = 0, same = 0;
const { drawings } = JSON.parse(fs.readFileSync(file, 'utf8'));
for (const d of drawings) {
  const all = d.strokes.flat(), x0 = Math.min(...all.map(p => p[0])), y0 = Math.min(...all.map(p => p[1])), long = Math.max(...all.map(p => p[0] - x0), ...all.map(p => p[1] - y0)) || 1;
  d.strokes = d.strokes.map(s => s.map(([x, y]) => [Math.round((x - x0) * (255 / long)), Math.round((y - y0) * (255 / long))]));      // the trainer keeps whole numbers from 0 to 255
  paint(d.strokes).v.forEach((v, i) => { picture = Math.max(picture, Math.abs(v - d.picture[i % 3 * 4096 + (i / 3 | 0)])); });
  const mine = [...read(d.strokes)].map((s, i) => [chars[i], s]).sort((a, b) => b[1] - a[1]).slice(0, d.top.length);
  same += mine.every(([c], i) => c === d.top[i][0]);
  mine.forEach(([, s], i) => { score = Math.max(score, Math.abs(s - d.top[i][1])); });
}
console.log(`${drawings.length} drawings: the same list for ${same}, largest difference of a point of the picture ${picture.toExponential(1)}, of a score ${score.toExponential(1)}`);
process.exit(same === drawings.length && picture < 1e-3 && score < 1e-2 ? 0 : 1);
