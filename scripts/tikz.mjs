// Renders ```tikz blocks in content/ to SVG with node-tikzjax, before Hugo runs.
//
//   node scripts/tikz.mjs           render new or changed diagrams, delete unused ones, then exit
//   node scripts/tikz.mjs --watch   same, then again whenever a file in content/ changes
//
// The SVGs go in data/tikz.json as { "<hash>": "<svg ...>" }, where <hash> is the first 16 hex digits of
//   sha256(libraries + "\0" + packages + "\0" + trimmed source)
// layouts/_markup/render-codeblock-tikz.html computes the same hash and inlines hugo.Data.tikz.<hash>. Keep both in step.
// The block's other attributes (caption, alt) don't affect the drawing, so they're not in the hash.
// A data file, not one asset per diagram: under hugo server, Hugo re-renders pages that read a data file when it
// changes, but never re-renders a page whose resources.Get found nothing, so a new SVG wouldn't show up.
//
// Also copies the Computer Modern fonts the SVG text uses to static/tikz/ (served as /tikz/fonts.css).
// data/tikz.json and static/tikz/ are generated: both are in .gitignore.

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const contentDir = path.join(root, "content");
const outFile = path.join(root, "data", "tikz.json");
const fontDir = path.join(root, "static", "tikz");
const require = createRequire(import.meta.url);
const pkgDir = path.dirname(require.resolve("node-tikzjax/package.json"));

// ---- Finding blocks -------------------------------------------------------------------------

function markdownFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...markdownFiles(p));
    else if (/\.(md|markdown)$/i.test(entry.name)) out.push(p);
  }
  return out;
}

// Parses a Goldmark attribute list: {caption="A b" libraries=calc}
function parseAttributes(info) {
  const attrs = {};
  const m = info.match(/\{(.*)\}\s*$/);
  if (!m) return attrs;
  for (const [, key, dq, sq, bare] of m[1].matchAll(/([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s}]+))/g)) {
    attrs[key.toLowerCase()] = dq ?? sq ?? bare;
  }
  return attrs;
}

// Finds ```tikz / ~~~tikz fenced blocks, including ones indented inside lists.
function findBlocks(file) {
  const lines = fs.readFileSync(file, "utf8").replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  for (let i = 0; i < lines.length; i++) {
    const open = lines[i].match(/^( *)(`{3,}|~{3,})\s*tikz(?=[\s{]|$)(.*)$/);
    if (!open) continue;
    const [, indent, fence, info] = open;
    const close = new RegExp(`^ *${fence[0] === "`" ? "`" : "~"}{${fence.length},}\\s*$`);
    const body = [];
    let j = i + 1;
    for (; j < lines.length && !close.test(lines[j]); j++) {
      body.push(lines[j].replace(new RegExp(`^ {0,${indent.length}}`), ""));
    }
    blocks.push({ file, line: i + 1, source: body.join("\n").trim(), attrs: parseAttributes(info) });
    i = j;
  }
  return blocks;
}

const list = (s) => (s ?? "").split(",").map((x) => x.trim()).filter(Boolean).join(",");

function key(block) {
  const libraries = list(block.attrs.libraries);
  const packages = list(block.attrs.packages);
  const hash = createHash("sha256").update(`${libraries}\0${packages}\0${block.source}`).digest("hex").slice(0, 16);
  return { hash, libraries, packages };
}

// ---- Rendering ------------------------------------------------------------------------------

let tex2svg;
async function engine() {
  if (!tex2svg) {
    const mod = await import("node-tikzjax");
    tex2svg = mod.default?.default ?? mod.default;
  }
  return tex2svg;
}

// Makes the raw SVG fit for inlining into a page.
function postprocess(svg, hash) {
  // IDs (clip paths, etc.) get a per-diagram prefix so two diagrams on one page can't clash.
  svg = svg
    .replace(/\bid="([^"]+)"/g, `id="tikz-${hash}-$1"`)
    .replace(/url\(#([^)]+)\)/g, `url(#tikz-${hash}-$1)`)
    .replace(/href="#([^"]+)"/g, `href="#tikz-${hash}-$1"`);
  // Black follows the text colour (main.css sets it per theme).
  svg = svg.replace(/(fill|stroke)="(?:#000|#000000|black)"/gi, '$1="currentColor"');
  // Any other colour can't simply follow the theme: mark the diagram so dark mode inverts it instead.
  const colored = /(?:fill|stroke)="(?!none"|currentColor")[^"]+"/.test(svg);
  // Size comes from CSS (in em, from the viewBox), so drop the fixed pixel size.
  const viewBox = svg.match(/viewBox="([^"]+)"/)[1].trim().split(/[\s,]+/).map(Number);
  return svg.replace(/^<svg([^>]*)>/, (_, a) => {
    a = a.replace(/\s(width|height)="[^"]*"/g, "");
    return `<svg${a} style="--w:${viewBox[2]}"${colored ? " data-color" : ""}>`;
  });
}

async function render(block, { hash, libraries, packages }) {
  const render = await engine();
  let source = block.source;
  if (!/\\begin\{document\}/.test(source)) source = `\\begin{document}\n${source}\n\\end{document}`;
  const options = {
    tikzLibraries: libraries,
    texPackages: Object.fromEntries(packages ? packages.split(",").map((p) => [p, ""]) : []),
  };
  try {
    return postprocess(await render(source, options), hash);
  } catch (err) {
    // Render again with the TeX log printed, so the error is visible.
    console.error(`\n--- TeX log for ${path.relative(root, block.file)}:${block.line} ---`);
    try { await render(source, { ...options, showConsole: true }); } catch {}
    throw new Error(`${path.relative(root, block.file)}:${block.line}: TeX error (log above)`);
  }
}

// ---- Fonts ----------------------------------------------------------------------------------

function copyFonts() {
  const src = path.join(pkgDir, "css");
  const stamp = path.join(fontDir, ".version");
  const version = require("node-tikzjax/package.json").version;
  if (fs.existsSync(stamp) && fs.readFileSync(stamp, "utf8") === version) return;
  fs.rmSync(fontDir, { recursive: true, force: true });
  fs.cpSync(src, fontDir, { recursive: true });
  // Show labels in a fallback font while a Computer Modern file loads, rather than blank.
  const css = fs.readFileSync(path.join(fontDir, "fonts.css"), "utf8").replace(/\}/g, " font-display: swap; }");
  fs.writeFileSync(path.join(fontDir, "fonts.css"), css);
  fs.writeFileSync(stamp, version);
}

// ---- Main -----------------------------------------------------------------------------------

async function build() {
  const t0 = Date.now();
  let old = {};
  try { old = JSON.parse(fs.readFileSync(outFile, "utf8")); } catch {}
  const wanted = new Map();
  for (const file of markdownFiles(contentDir)) {
    for (const block of findBlocks(file)) {
      const k = key(block);
      if (!wanted.has(k.hash)) wanted.set(k.hash, { block, k });
    }
  }

  let rendered = 0;
  const failures = [];
  const svgs = {};
  // One at a time: node-tikzjax doesn't support concurrent renders.
  for (const [hash, { block, k }] of [...wanted].sort(([a], [b]) => a.localeCompare(b))) {
    if (typeof old[hash] === "string") { svgs[hash] = old[hash]; continue; }
    try {
      svgs[hash] = await render(block, k);
      rendered++;
    } catch (err) {
      failures.push(err.message);
    }
  }
  const removed = Object.keys(old).filter((h) => !wanted.has(h)).length;

  // Write only on a change (each write makes hugo server rebuild), and via a rename so Hugo never reads half a file.
  const json = JSON.stringify(svgs, null, 1) + "\n";
  if (!fs.existsSync(outFile) || fs.readFileSync(outFile, "utf8") !== json) {
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    const tmp = path.join(root, ".tikz.json.tmp");  // outside data/, which Hugo watches
    fs.writeFileSync(tmp, json);
    fs.renameSync(tmp, outFile);
  }

  copyFonts();
  console.log(`tikz: ${wanted.size} diagrams, ${rendered} rendered, ${removed} removed (${Date.now() - t0} ms)`);
  if (failures.length) {
    console.error(`tikz: ${failures.length} failed:\n  ${failures.join("\n  ")}`);
    return false;
  }
  return true;
}

if (process.argv.includes("--watch")) {
  await build();
  let timer, running = false, again = false;
  const run = async () => {
    if (running) { again = true; return; }
    running = true;
    try { await build(); } catch (err) { console.error(`tikz: ${err.message}`); }
    running = false;
    if (again) { again = false; run(); }
  };
  fs.watch(contentDir, { recursive: true }, (_, name) => {
    if (name && !/\.(md|markdown)$/i.test(name)) return;
    clearTimeout(timer);
    timer = setTimeout(run, 150);
  });
  console.log("tikz: watching content/");
} else {
  process.exitCode = (await build()) ? 0 : 1;
}
