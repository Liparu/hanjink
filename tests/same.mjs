// The JavaScript half of same.py: drawings in, answers out.
import { createInterface } from 'node:readline';
import { load } from '../js/hanjink.js';
const reader = await load(process.argv[2] ?? 'zh');
for await (const line of createInterface({ input: process.stdin })) {
  const d = JSON.parse(line), group = async strokes => { const out = []; for (const c of d.against) out.push(await reader.check(strokes, c)); return out; };
  console.log(JSON.stringify({ found: await reader.recognize(d.strokes), whole: await group(d.strokes), less: await group(d.strokes.slice(1)) }));
}
