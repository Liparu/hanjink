// mini-kanji as its README says.
import { createInterface } from 'node:readline';
const { createCharReader } = await import(`${process.argv[2]}/repos/mini-kanji/lib/mini-kanji-char.js`);
const reader = createCharReader();
for await (const line of createInterface({ input: process.stdin }))
  console.log(JSON.stringify((await reader.read(JSON.parse(line))).map(m => [m.char, m.score])));
