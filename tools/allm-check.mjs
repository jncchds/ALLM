#!/usr/bin/env node
// allm-check: run the Allm known-issue detectors over a project folder.
//
//   node tools/allm-check.mjs <project-folder> [--issue=LLM-007] [--all] [--json]
//
// For each catalogue entry (known-issues/catalogue.json) it greps the project's C# files with the
// entry's detector patterns and prints `LLM-id | hits | evidence file:line`. A hit means "look
// here", not "this is a bug": read the evidence and decide. It also says whether the project
// already references Allm packages, in which case most entries are covered by the package.
// Skips bin/, obj/, node_modules/, .git/ and .claude/. Read-only: it never writes to the project.
// --all prints every hit instead of the first three per entry. --json prints machine output.

import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const catalogue = JSON.parse(readFileSync(join(here, '..', 'known-issues', 'catalogue.json'), 'utf8'));

const args = process.argv.slice(2);
const root = args.find(a => !a.startsWith('--'));
const only = args.find(a => a.startsWith('--issue='))?.slice(8);
const all = args.includes('--all');
const asJson = args.includes('--json');
if (!root) {
  console.error('usage: node tools/allm-check.mjs <project-folder> [--issue=LLM-007] [--all] [--json]');
  process.exit(2);
}

const skip = new Set(['bin', 'obj', 'node_modules', '.git', '.claude', '.vs', 'artifacts', 'TestResults']);
const files = [];
const projects = [];
(function walk(dir) {
  for (const name of readdirSync(dir)) {
    if (skip.has(name)) continue;
    const p = join(dir, name);
    let s;
    try { s = statSync(p); } catch { continue; }
    if (s.isDirectory()) walk(p);
    else if (name.endsWith('.cs')) files.push(p);
    else if (name.endsWith('.csproj') || name === 'Directory.Packages.props') projects.push(p);
  }
})(root);

const usesAllm = projects.some(p => /Include="Allm\./.test(readFileSync(p, 'utf8')));
const sources = files.map(f => ({ file: relative(root, f), lines: readFileSync(f, 'utf8').split('\n') }));

const results = [];
for (const issue of catalogue.issues) {
  if (only && issue.id !== only) continue;
  const hits = [];
  for (const d of issue.detect) {
    const re = new RegExp(d.pattern);
    for (const src of sources) {
      src.lines.forEach((line, i) => {
        if (re.test(line)) hits.push({ file: src.file, line: i + 1, meaning: d.meaning, text: line.trim().slice(0, 120) });
      });
    }
  }
  results.push({ id: issue.id, title: issue.title, hits });
}

if (asJson) {
  console.log(JSON.stringify({ root, usesAllm, files: files.length, results }, null, 2));
  process.exit(0);
}

console.log(`allm-check ${root}: ${files.length} C# files, Allm referenced: ${usesAllm ? 'yes' : 'no'}`);
console.log('');
for (const r of results) {
  const head = `${r.id} | ${String(r.hits.length).padStart(3)} | ${r.title}`;
  console.log(head);
  for (const h of (all ? r.hits : r.hits.slice(0, 3))) console.log(`         ${h.file}:${h.line}  (${h.meaning})`);
  if (!all && r.hits.length > 3) console.log(`         ... ${r.hits.length - 3} more (--all)`);
}
