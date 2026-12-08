'use strict';
const fs = require('fs'), os = require('os'), path = require('path'), crypto = require('crypto');
const http = require('http'), https = require('https');

const C = __CONFIG__;

const dir = process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), '.pi', 'agent');
const pad = n => String(n).padStart(2, '0');
const d0 = new Date();
const stamp = `${d0.getFullYear()}${pad(d0.getMonth() + 1)}${pad(d0.getDate())}-${pad(d0.getHours())}${pad(d0.getMinutes())}${pad(d0.getSeconds())}`;
const fmt = n => Number(n).toLocaleString('en-US');
const lines = [];
let failed = false;

function stable(v) {
  if (Array.isArray(v)) return v.map(stable);
  if (v && typeof v === 'object') { const o = {}; for (const k of Object.keys(v).sort()) o[k] = stable(v[k]); return o; }
  return v;
}
const same = (a, b) => JSON.stringify(stable(a)) === JSON.stringify(stable(b));

function readJSON(file) {
  let raw;
  try { raw = fs.readFileSync(file, 'utf8'); } catch (e) { if (e.code === 'ENOENT') return { obj: {}, raw: null }; throw e; }
  let obj;
  try { obj = JSON.parse(raw); } catch (e) { throw new Error(`${file} is not valid JSON, left untouched (${e.message})`); }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw new Error(`${file} is not a JSON object, left untouched`);
  return { obj, raw };
}

function writeFileSafe(file, text, mode) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp-${stamp}`;
  fs.writeFileSync(tmp, text, { mode });
  fs.renameSync(tmp, file);
}

function backup(file, raw) { const b = `${file}.bak-${stamp}`; fs.writeFileSync(b, raw, { mode: 0o600 }); return path.basename(b); }

function step(name, fn) {
  return Promise.resolve().then(fn).then(msg => lines.push(`  ${name.padEnd(14)}${msg}`), e => { failed = true; lines.push(`  ${name.padEnd(14)}FAILED: ${e.message}`); });
}

function get(url) {
  return new Promise((resolve, reject) => {
    const mod = url.startsWith('https:') ? https : http;
    mod.get(url, res => {
      if (res.statusCode !== 200) { res.resume(); return reject(new Error(`${url} answered ${res.statusCode}`)); }
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => resolve(Buffer.concat(chunks)));
    }).on('error', reject);
  });
}

(async () => {
  const existedBefore = fs.existsSync(dir);
  await step('models.json', () => {
    const file = path.join(dir, 'models.json');
    const entry = JSON.parse(JSON.stringify(C.entry));
    if (C.key_needed) {
      if (!process.env.STARLIGHT_API_KEY) throw new Error('this launcher has an API key set: run again with STARLIGHT_API_KEY=<the key> in front of node');
      entry.apiKey = process.env.STARLIGHT_API_KEY;
    }
    const { obj: root, raw } = readJSON(file);
    if (!root.providers || typeof root.providers !== 'object') root.providers = {};
    const had = root.providers[C.provider];
    const hadLegacy = Object.prototype.hasOwnProperty.call(root.providers, C.legacy);
    if (had && same(had, entry) && !hadLegacy) return `already right: provider ${C.provider}`;
    delete root.providers[C.legacy];
    root.providers[C.provider] = entry;
    const bak = raw !== null ? backup(file, raw) : null;
    writeFileSafe(file, JSON.stringify(root, null, 2) + '\n', 0o600);
    const m = entry.models[0];
    return `set: provider ${C.provider}, window ${fmt(m.contextWindow)}, answers up to ${fmt(m.maxTokens)}${bak ? `  (backup ${bak})` : ''}`;
  });

  await step('settings.json', () => {
    const file = path.join(dir, 'settings.json');
    const { obj: root, raw } = readJSON(file);
    const comp = root.compaction && typeof root.compaction === 'object' && !Array.isArray(root.compaction) ? root.compaction : {};
    const prev = comp.reserveTokens;
    if (prev === C.reserve) return `already right: compaction.reserveTokens ${fmt(C.reserve)}`;
    comp.reserveTokens = C.reserve;
    root.compaction = comp;
    const bak = raw !== null ? backup(file, raw) : null;
    writeFileSafe(file, JSON.stringify(root, null, 2) + '\n', 0o644);
    return `set: compaction.reserveTokens ${fmt(C.reserve)}${typeof prev === 'number' ? ` (was ${fmt(prev)})` : ''}${bak ? `  (backup ${bak})` : ''}`;
  });

  await step('extension', async () => {
    const file = path.join(dir, 'extensions', C.ext_name);
    const body = await get(C.ext_url);
    const sum = crypto.createHash('sha256').update(body).digest('hex');
    if (sum !== C.ext_sha256) throw new Error(`the download does not match the launcher's checksum (got ${sum.slice(0, 12)}, wanted ${C.ext_sha256.slice(0, 12)}); nothing written`);
    let cur = null;
    try { cur = fs.readFileSync(file); } catch (e) { if (e.code !== 'ENOENT') throw e; }
    if (cur && cur.equals(body)) return `already installed: ${C.ext_name}`;
    let bak = null;
    if (cur) { bak = `${file}.bak-${stamp}`; fs.writeFileSync(bak, cur); bak = path.basename(bak); }
    writeFileSafe(file, body, 0o644);
    return `installed: ${C.ext_name} (sha256 ${sum.slice(0, 12)})${bak ? `  (old file kept as ${bak})` : ''}`;
  });

  console.log(`Starlight launcher at ${C.base.replace(/\/v1$/, '')}: set up pi on this computer (pi folder ${dir})`);
  console.log(lines.join('\n'));
  if (!existedBefore) console.log('  note: the pi folder did not exist before; it was created (is pi installed on this computer?)');
  console.log(failed ? 'Something failed (above). Nothing that failed was changed.' : `Done. Restart pi, then pick "${C.entry.models[0].name}" in pi's model list.`);
  process.exitCode = failed ? 1 : 0;
})();
