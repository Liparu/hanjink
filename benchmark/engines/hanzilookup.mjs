// HanziLookupJS as its README says: strokes on a 256 x 256 board, one data set, a ranked list.
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import vm from 'node:vm';
const [, , data, name] = process.argv, dist = `${data}/repos/HanziLookupJS/dist/`;
globalThis.window = globalThis;
globalThis.XMLHttpRequest = class {           // the library loads its data by XMLHttpRequest
  open(_, url) { this.url = url; }
  overrideMimeType() {}
  send() { this.readyState = 4; this.status = 200; this.responseText = this.response = readFileSync(this.url, 'utf8'); (this.onreadystatechange ?? this.onload)?.call(this); }
};
vm.runInThisContext(readFileSync(dist + 'hanzilookup.min.js', 'utf8'));
await new Promise(ok => HanziLookup.init(name, `${dist}${name}.json`, ok));
const matcher = new HanziLookup.Matcher(name);
for await (const line of createInterface({ input: process.stdin })) {
  let found = [];
  try {
    matcher.match(new HanziLookup.AnalyzedCharacter(JSON.parse(line)), 100, m => { found = m; });
  } catch { /* over 64 pieces of strokes the library stops with an error: no answer */ }
  console.log(JSON.stringify(found.map(m => [m.character, m.score])));
}
