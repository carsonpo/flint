#!/usr/bin/env node
// Flint documentation build pipeline: reads docs/*.md (single source of truth)
// and writes docs/site/public/{pages.json, *.md, llms.txt, llms-full.txt, og/*.png}.
//
// Zero npm dependencies; runs on Node or Bun.
//
//   node docs/site/build.mjs               write docs/site/public/
//   node docs/site/build.mjs --check       check links and anchors, and compile every Flint sample
//   node docs/site/build.mjs --finish DIR  after `mote build`: write sitemap.xml, robots.txt, llms.txt

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { gzipSync, inflateRawSync } from "node:zlib";

if (typeof globalThis.Bun === "undefined") {
  globalThis.Bun = { inflateSync: (b) => new Uint8Array(inflateRawSync(b)) };
}

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const opt = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);

const docsDir = path.resolve(opt("--docs", path.join(here, "..")));
const repoDir = path.resolve(docsDir, "..");
const outDir = path.resolve(opt("--out", path.join(here, "public")));
const moteBin = opt("--mote", process.env.MOTE_BIN || "");

const GITHUB = "https://github.com/carsonpo/flint";
const TAGLINE = "A systems language that builds in milliseconds";
const SUMMARY =
  "Flint compiles to ARM64, x86-64 and WebAssembly. The compiler finds memory errors before the program runs. It has no garbage collector and no lifetime annotations.";

const SKIP_DIRS = new Set(["site", "assets", "plans", "node_modules"]);

const rel = (file) => path.relative(repoDir, file).split(path.sep).join("/");
const read = (file) => fs.readFileSync(file, "utf8").replace(/\r\n?/g, "\n");
const write = (file, data) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, data);
};

// Map doc file basenames to clean lowercase kebab-case URL slugs.
function slugForFile(file, rootFile) {
  if (file === rootFile) return "";
  const relDoc = path.relative(docsDir, file).split(path.sep).join("/").replace(/\.md$/i, "");
  return relDoc
    .split("/")
    .map((seg) => seg.toLowerCase().replace(/_/g, "-"))
    .join("/");
}

// ---- Post-build hook (`--finish DIR`) ---------------------------------------
if (flag("--finish")) {
  const dist = path.resolve(opt("--finish"));
  const origin = (process.env.MOTE_URL ?? "https://flintlang.sh").replace(/\/+$/, "");
  if (/^https?:\/\//.test(origin) && fs.existsSync(path.join(dist, "pages.json"))) {
    const pages = JSON.parse(read(path.join(dist, "pages.json"))).pages;
    const amp = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const urls = pages.map((p) => `  <url><loc>${amp(origin + (p.path ? "/" + encodeURI(p.path) : "/"))}</loc></url>`);
    write(
      path.join(dist, "sitemap.xml"),
      `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.join("\n")}\n</urlset>\n`,
    );
    write(
      path.join(dist, "robots.txt"),
      `User-agent: *\nAllow: /\n\nSitemap: ${origin}/sitemap.xml\n`,
    );
  }
  const index = path.join(outDir, "llms.txt");
  const built = path.join(dist, "llms.txt");
  if (fs.existsSync(index)) {
    const content = read(index);
    write(built, content);
    if (fs.existsSync(built + ".gz")) {
      fs.writeFileSync(built + ".gz", gzipSync(Buffer.from(content, "utf8")));
    }
  }
  const htmlPath = path.join(dist, "index.html");
  if (fs.existsSync(htmlPath)) {
    const html = read(htmlPath);
    const escAttr = (s) =>
      String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/"/g, "&quot;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    const stripMeta = (src) =>
      src
        .replace(/<title>[\s\S]*?<\/title>/i, "")
        .replace(/<meta\s+name="(?:description|twitter:[^"]+)"[^>]*>/gi, "")
        .replace(/<meta\s+property="og:[^"]+"[^>]*>/gi, "")
        .replace(/<link\s+rel="canonical"[^>]*>/gi, "");
    const applyPageMeta = (src, p) => {
      const isHome = !p.path;
      const slug = isHome ? "index" : p.path;
      const pageTitle = isHome
        ? `Flint: ${TAGLINE}`
        : `${p.title} · Flint`;
      const pageDesc = isHome
        ? SUMMARY
        : p.blurb || `${p.title}: Flint documentation.`;
      const pageUrl = `${origin}${isHome ? "/" : "/" + encodeURI(p.path)}`;
      const ogImage = `${origin}/og/${encodeURI(slug)}.png`;
      const metaBlock =
        `<title>${escAttr(pageTitle)}</title>` +
        `<meta name="description" content="${escAttr(pageDesc)}">` +
        `<link rel="canonical" href="${escAttr(pageUrl)}">` +
        `<meta property="og:type" content="website">` +
        `<meta property="og:site_name" content="Flint">` +
        `<meta property="og:url" content="${escAttr(pageUrl)}">` +
        `<meta property="og:title" content="${escAttr(pageTitle)}">` +
        `<meta property="og:description" content="${escAttr(pageDesc)}">` +
        `<meta property="og:image" content="${escAttr(ogImage)}">` +
        `<meta property="og:image:width" content="1200">` +
        `<meta property="og:image:height" content="630">` +
        `<meta property="og:image:alt" content="${escAttr(pageTitle)}">` +
        `<meta name="twitter:card" content="summary_large_image">` +
        `<meta name="twitter:title" content="${escAttr(pageTitle)}">` +
        `<meta name="twitter:description" content="${escAttr(pageDesc)}">` +
        `<meta name="twitter:image" content="${escAttr(ogImage)}">`;
      const cleaned = stripMeta(src);
      // On a phone, a long name in a table breaks, so the next column stays on the screen.
      const phoneCss = "@media(max-width:639px){.hk-md-table td code{overflow-wrap:anywhere}.hk-md-table td{min-width:64px}.hk-md-table td:first-child{min-width:108px}}";
      return cleaned.replace(/<style>/i, `${metaBlock}<style>`).replace(/<\/style>/i, `${phoneCss}</style>`);
    };

    const pagesList = fs.existsSync(path.join(dist, "pages.json"))
      ? JSON.parse(read(path.join(dist, "pages.json"))).pages
      : [{ path: "", title: "Flint", blurb: "" }];
    for (const p of pagesList) {
      const targetHtml = p.path ? path.join(dist, p.path, "index.html") : htmlPath;
      const rendered = applyPageMeta(html, p);
      write(targetHtml, rendered);
      if (fs.existsSync(targetHtml + ".gz") || !p.path) {
        fs.writeFileSync(targetHtml + ".gz", gzipSync(Buffer.from(rendered, "utf8")));
      }
    }
  }
  process.exit(0);
}

// ---- Markdown scanning ------------------------------------------------------

function plain(md) {
  return md
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)/g, "$1")
    .replace(/\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\[[^\]]*\]/g, "$1")
    .replace(/<((?:https?|mailto):[^>]+)>/g, "$1")
    .replace(/(`+)(.*?)\1/g, "$2")
    .replace(/(\*\*|__)(?=\S)(.+?)(?<=\S)\1/g, "$2")
    .replace(/(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])/g, "$2")
    .replace(/(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])/g, "$2")
    .replace(/~~(.+?)~~/g, "$1")
    .replace(/\\([\\`*_{}\[\]()#+\-.!|<>~])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function slug(title) {
  const s = title.toLowerCase().trim().replace(/[^\p{L}\p{N}\s_-]/gu, "").replace(/\s+/g, "-");
  return s || "section";
}

function maskCode(line) {
  let out = "";
  let i = 0;
  while (i < line.length) {
    if (line[i] === "\\" && i + 1 < line.length) {
      out += "\\" + (line[i + 1] === "`" ? "x" : line[i + 1]);
      i += 2;
      continue;
    }
    if (line[i] !== "`") {
      out += line[i++];
      continue;
    }
    let n = 0;
    while (line[i + n] === "`") n++;
    let j = i + n;
    let close = -1;
    while (j < line.length) {
      if (line[j] !== "`") {
        j++;
        continue;
      }
      let m = 0;
      while (line[j + m] === "`") m++;
      if (m === n) {
        close = j;
        break;
      }
      j += m;
    }
    if (close < 0) {
      out += line.slice(i, i + n);
      i += n;
    } else {
      out += "`".repeat(n) + "x".repeat(close - i - n) + "`".repeat(n);
      i = close + n;
    }
  }
  return out;
}

function inferLang(rawLang, code) {
  const l = (rawLang || "").trim().toLowerCase();
  if (l) return l;
  const trimmed = code.trim();
  if (/^(flint|cargo|clang|rustc|python3?|bun|node|git|sh|bash)\s/m.test(trimmed)) return "sh";
  if (/^\s*(?:@export\s+)?(?:fn|linear\s+struct|struct|enum|impl|use|spec\s+fn|theorem|lemma|test)\b/m.test(trimmed)) return "flint";
  if (/^\s*\{[\s\S]*"[\w-]+"[\s\S]*\}\s*$/.test(trimmed)) return "json";
  if (/^\s*\[[a-zA-Z0-9_.-]+\]\s*$/m.test(trimmed)) return "toml";
  return "text";
}

const INLINE_LINK = /(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*(<[^>]*>|[^)\s]*)((?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*)\)/g;
const LINK_DEF = /^( {0,3}\[(?!\^)([^\]]+)\]:\s*)(<[^>]*>|\S+)(.*)$/;
const LIST_ITEM = /^\s*(?:[-*+]|\d{1,9}[.)])\s+/;

function scan(text) {
  const lines = text.split("\n");
  const kinds = new Array(lines.length).fill("prose");
  const heads = [];
  const fences = [];
  const links = [];
  let fence = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (fence) {
      const close = line.match(/^\s*(`{3,}|~{3,})\s*$/);
      if (close && close[1][0] === fence.mark[0] && close[1].length >= fence.mark.length) {
        kinds[i] = "fence";
        fence.end = i + 1;
        fence.code = fence.rows.map((r) => (r.startsWith(fence.pad) ? r.slice(fence.pad.length) : r)).join("\n");
        fence.lang = inferLang(fence.rawLang, fence.code);
        fences.push(fence);
        fence = null;
      } else {
        kinds[i] = "code";
        fence.rows.push(line);
      }
      continue;
    }
    const open = line.match(/^(\s*(?:>\s*)*)(`{3,}|~{3,})\s*([^`]*)$/);
    if (open) {
      kinds[i] = "fence";
      const info = open[3].trim();
      const [rawLang = "", ...rest] = info.split(/\s+/);
      const titleMatch = rest.join(" ").match(/title="([^"]+)"/);
      const errorMatch = rest.join(" ").match(/error=(F\d{3})/);
      fence = {
        line: i + 1,
        end: lines.length,
        mark: open[2],
        pad: open[1],
        indent: open[1].length,
        rawLang,
        lang: rawLang,
        title: titleMatch ? titleMatch[1] : "",
        error: errorMatch ? errorMatch[1] : "",
        rows: [],
        code: "",
      };
      continue;
    }
    if (line.trim() === "") continue;
    const atx = line.match(/^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$/);
    if (atx && atx[2].trim() !== "") {
      heads.push({ level: atx[1].length, raw: atx[2].trim(), line: i + 1, top: /^#/.test(line), span: 1 });
    }
    const masked = maskCode(line);
    const def = masked.match(LINK_DEF);
    if (def) {
      links.push({ line: i + 1, dest: line.slice(def[1].length, def[1].length + def[3].length), from: def[1].length, to: def[1].length + def[3].length, image: false, def: true, text: def[2] });
      continue;
    }
    for (const m of masked.matchAll(INLINE_LINK)) {
      const from = m.index + m[1].length + 1 + m[2].length + 2 + (m[0].slice(m[1].length + m[2].length + 3).length - m[0].slice(m[1].length + m[2].length + 3).trimStart().length);
      links.push({ line: i + 1, dest: line.slice(from, from + m[3].length), from, to: from + m[3].length, image: m[1] === "!", def: false, text: line.slice(m.index + m[1].length + 1, m.index + m[1].length + 1 + m[2].length) });
    }
  }
  if (fence) {
    fence.code = fence.rows.join("\n");
    fence.lang = inferLang(fence.rawLang, fence.code);
    fences.push(fence);
  }
  const seen = new Map();
  for (const h of heads) {
    h.title = plain(h.raw);
    h.base = slug(h.title);
    const n = seen.get(h.base) ?? 0;
    seen.set(h.base, n + 1);
    h.id = n === 0 ? h.base : `${h.base}-${n}`;
  }
  return { lines, kinds, heads, fences, links };
}

function walk(dir, top) {
  const found = [];
  for (const name of fs.readdirSync(dir).sort()) {
    const full = path.join(dir, name);
    const st = fs.statSync(full);
    if (st.isDirectory()) {
      if (!(top && SKIP_DIRS.has(name)) && !name.startsWith(".")) found.push(...walk(full, false));
    } else if (name.toLowerCase().endsWith(".md")) {
      found.push(full);
    }
  }
  return found;
}

const pages = [];
const byFile = new Map();
function addPage(file, pagePath) {
  const text = read(file);
  const s = scan(text);
  const h1 = s.heads.find((h) => h.level === 1);
  const title = h1 ? h1.title : path.basename(file, ".md");
  let blurb = "";
  for (let i = h1 ? h1.line : 0; i < s.lines.length; i++) {
    const line = s.lines[i];
    if (line.trim() === "") {
      if (blurb) break;
      continue;
    }
    if (s.kinds[i] !== "prose" || /^\s*(#|\||>|```|~~~)/.test(line) || LIST_ITEM.test(line)) {
      if (blurb) break;
      continue;
    }
    blurb += " " + line.trim();
  }
  blurb = plain(blurb);
  if (blurb.length > 220) blurb = blurb.slice(0, 217).replace(/\s+\S*$/, "") + "…";
  const page = { path: pagePath, file: rel(file), abs: file, text, title, blurb, section: "", parent: "", placed: false, kids: [], ...s };
  pages.push(page);
  byFile.set(file, page);
  return page;
}

const rootFile = path.join(docsDir, "README.md");
for (const file of walk(docsDir, true)) {
  addPage(file, slugForFile(file, rootFile));
}
const root = byFile.get(rootFile) ?? null;

const routeOf = (page, anchor) => (anchor ? `/${page.path || "index"}/${anchor}` : `/${page.path}`);
const mdOf = (page) => (page.path || "index") + ".md";

function resolve(page, dest) {
  let d = dest.trim();
  if (d.startsWith("<") && d.endsWith(">")) d = d.slice(1, -1);
  if (d === "") return { kind: "empty" };
  if (/^file:\/\//i.test(d)) {
    // A link to a file in the repository opens it on GitHub.
    const stripped = d.replace(/^file:\/\//i, "");
    const m = stripped.match(/\/flint\/(.+)$/);
    if (m) return { kind: "file", route: `${GITHUB}/blob/main/${m[1]}` };
    return { kind: "outside" };
  }
  if (/^[a-z][a-z0-9+.\-]*:/i.test(d) || d.startsWith("//")) return { kind: "outside" };
  if (d.startsWith("/")) return { kind: "outside" };
  let hash = "";
  const at = d.indexOf("#");
  if (at >= 0) {
    hash = d.slice(at + 1);
    d = d.slice(0, at);
  }
  d = d.replace(/\?.*$/, "");
  try {
    d = decodeURIComponent(d);
    hash = decodeURIComponent(hash);
  } catch {}
  let target = page;
  if (d !== "") {
    const file = path.resolve(path.dirname(page.abs), d);
    target = byFile.get(file) ?? (fs.existsSync(file) && fs.statSync(file).isDirectory() ? byFile.get(path.join(file, "README.md")) : null) ?? null;
    if (!target) {
      const inRepo = !path.relative(repoDir, file).startsWith("..");
      if (fs.existsSync(file) && inRepo) return { kind: "file", file, route: `${GITHUB}/blob/main/${rel(file)}` };
      return { kind: "missing", route: "/missing/" + path.relative(docsDir, file).split(path.sep).join("/"), why: `${d} does not exist` };
    }
  }
  if (hash !== "" && !target.heads.some((h) => h.id === hash)) {
    const near = target.heads.find((h) => h.id.includes(hash.toLowerCase()) || hash.toLowerCase().includes(h.id));
    return { kind: "anchor", target, route: routeOf(target), why: `no heading makes #${hash} in ${target.file}${near ? ` (nearest: #${near.id})` : ""}` };
  }
  return { kind: "page", target, hash, route: routeOf(target, hash) };
}

// ---- Section ordering from docs/README.md -----------------------------------
const sections = [];
function sectionNamed(name) {
  let s = sections.find((x) => x.name === name);
  if (!s) sections.push((s = { name, pages: [] }));
  return s;
}
function place(page, section, parent) {
  page.placed = true;
  page.section = section;
  page.parent = parent ? parent.path : "";
  if (parent) parent.kids.push(page);
  else sectionNamed(section).pages.push(page);
}

const reached = new Set();
if (root) {
  place(root, "Start", null);
  const headAt = new Map(root.heads.map((h) => [h.line, h]));
  const linksAt = new Map();
  for (const l of root.links) linksAt.set(l.line, [...(linksAt.get(l.line) ?? []), l]);
  for (const listed of [true, false]) {
    let section = "Start";
    for (let n = 1; n <= root.lines.length; n++) {
      const h = headAt.get(n);
      if (h && h.level >= 2) section = h.title;
      const text = root.lines[n - 1];
      for (const l of linksAt.get(n) ?? []) {
        const opens = /^\s*(?:\|\s*|(?:[-*+]|\d{1,9}[.)])\s+)\[$/.test(text.slice(0, text.lastIndexOf("[", l.from)) + "[");
        if (listed && !opens) continue;
        const r = resolve(root, l.dest);
        if (r.kind !== "page" || r.target.placed) continue;
        place(r.target, section, null);
        if (listed) {
          const after = plain(text.slice(text.indexOf(")", l.to) + 1).replace(/\|\s*$/, "").replace(/^[\s|:–—\-,.]+/, ""));
          if (after.length > 12 && !after.includes("](")) r.target.note = after[0].toUpperCase() + after.slice(1);
        }
      }
    }
  }
  const walkFrom = (p) => {
    if (reached.has(p)) return;
    reached.add(p);
    for (const l of p.links) {
      const r = resolve(p, l.dest);
      if (r.kind === "page" || r.kind === "anchor") walkFrom(r.target);
    }
  };
  walkFrom(root);
}
for (const p of pages.filter((x) => !x.placed)) place(p, "Reference", null);

const order = [];
const follow = (p) => {
  order.push(p);
  p.kids.forEach(follow);
};
for (const s of sections) s.pages.forEach(follow);

// ---- Cut each page into parts: headings ("h"), code ("code"), figures ("fig"), prose ("md") ----
// `<!-- figure: name -->` on its own line shows a figure from figures.mote. GitHub shows nothing.
const FIGURE = /^<!--\s*figure:\s*([\w-]+)\s*-->\s*$/;
const figureNames = new Set(
  [...read(path.join(here, "figures.mote")).split(/^component Figure\(/m)[1].matchAll(/^\s+"([\w-]+)"$/gm)].map((m) => m[1]),
);
const problems = [];
const problem = (page, line, what) => problems.push({ file: page.file, line, what });
let linkCount = 0;

function partsOf(page) {
  const parts = [];
  const headAt = new Map(page.heads.filter((h) => h.top).map((h) => [h.line, h]));
  const fenceAt = new Map(page.fences.filter((f) => f.indent === 0).map((f) => [f.line, f]));
  const linksAt = new Map();
  for (const l of page.links) linksAt.set(l.line, [...(linksAt.get(l.line) ?? []), l]);
  const defs = [];
  let buf = [];
  const flush = () => {
    const text = buf.join("\n").replace(/^\n+|\s+$/g, "");
    if (text !== "") parts.push({ k: "md", text });
    buf = [];
  };
  for (let n = 1; n <= page.lines.length; n++) {
    let line = page.lines[n - 1];
    const h = headAt.get(n);
    if (h) {
      flush();
      parts.push({ k: "h", level: h.level, id: h.id, title: h.title, raw: h.raw, line: n });
      continue;
    }
    const f = fenceAt.get(n);
    if (f) {
      flush();
      parts.push({ k: "code", lang: f.lang, code: f.code, title: f.title || "", error: f.error, line: f.line });
      n = f.end;
      continue;
    }
    const fig = line.match(FIGURE);
    if (fig) {
      flush();
      if (!figureNames.has(fig[1])) problem(page, n, `no figure named ${fig[1]} in figures.mote`);
      parts.push({ k: "fig", id: fig[1], line: n });
      continue;
    }
    for (const l of [...(linksAt.get(n) ?? [])].reverse()) {
      const r = resolve(page, l.dest);
      linkCount++;
      let to = null;
      if (r.kind === "page") to = encodeURI(r.route);
      else if (r.kind === "anchor") {
        problem(page, n, `broken link: ${l.dest}: ${r.why}`);
        to = encodeURI(r.route);
      } else if (r.kind === "missing") {
        problem(page, n, `broken link: ${l.dest}: ${r.why}`);
        to = encodeURI(r.route);
      } else if (r.kind === "file") {
        to = encodeURI(r.route);
      } else if (r.kind === "empty") {
        problem(page, n, `broken link: [${l.text}] goes nowhere`);
      }
      if (to !== null) {
        line = line.slice(0, l.from) + to + line.slice(l.to);
      }
      if (l.def) defs.push(line);
    }
    // Keep a number and its unit on one line in a table.
    if (line.startsWith("|")) line = line.replace(/(\d) (ms|s|MB)\b/g, "$1\u00a0$2");
    buf.push(line);
  }
  flush();
  if (defs.length > 0) {
    for (const p of parts) {
      if (p.k === "md" && /\]\[|\[[^\]]+\](?!\()/.test(p.text)) {
        p.text += "\n\n" + defs.filter((d) => !p.text.includes(d)).join("\n");
      }
    }
  }
  return parts;
}

if (!flag("--check")) {
  fs.rmSync(outDir, { recursive: true, force: true, maxRetries: 3 });
  fs.mkdirSync(outDir, { recursive: true });
}
for (const p of order) p.parts = partsOf(p);

if (!root) problems.push({ file: rel(rootFile), line: 1, what: "missing docs/README.md" });
for (const p of pages.filter((x) => !reached.has(x))) {
  problem(p, 1, `unreachable from docs/README.md`);
}

// ---- Samples for the home page: samples/NAME.fl, and the compiler output in samples/NAME.out ----
const samplesDir = path.join(here, "samples");
const samples = fs
  .readdirSync(samplesDir)
  .filter((f) => f.endsWith(".fl"))
  .sort()
  .map((f) => {
    const out = path.join(samplesDir, f.replace(/\.fl$/, ".out"));
    return {
      name: f.replace(/\.fl$/, ""),
      code: read(path.join(samplesDir, f)).trimEnd(),
      out: fs.existsSync(out) ? read(out).trimEnd() : "",
    };
  });

// ---- Compile each Flint sample (`--check`) ----------------------------------
// A ```flint block must build. If it has tests, they must pass.
// A ```flint error=F301 block must fail with that code.
function checkSamples() {
  const local = path.join(repoDir, "target", "release", "flint");
  const bin = process.env.FLINT_BIN || (fs.existsSync(local) ? local : "");
  if (!bin) {
    console.log("docs check: Flint samples not checked. Run `cargo build --release`, or set FLINT_BIN.");
    return 0;
  }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "flint-docs-"));
  const env = { ...process.env, FLINT_STD: process.env.FLINT_STD || path.join(repoDir, "std") };
  const run = (...argv) => {
    const r = spawnSync(bin, argv, { cwd: tmp, env, encoding: "utf8", timeout: 60000 });
    return { ok: r.status === 0, text: `${r.stdout ?? ""}${r.stderr ?? ""}` };
  };
  const firstLine = (t) => t.trim().split("\n")[0];
  let count = 0;
  try {
    for (const p of pages) {
      for (const f of p.fences.filter((x) => x.rawLang === "flint")) {
        count++;
        const hasTests = /^test "/m.test(f.code);
        const hasMain = /^fn main\b/m.test(f.code);
        let code = f.code.replaceAll('"../packages/', `"${repoDir}/packages/`);
        // A library build makes machine code only for exported functions.
        if (!hasTests && !hasMain) code = code.replace(/^fn /gm, "@export fn ");
        const file = path.join(tmp, "sample.fl");
        fs.writeFileSync(file, code + "\n");
        if (f.error) {
          const r = run("check", file);
          if (r.ok) problem(p, f.line, `sample compiles, but the page says that it fails with ${f.error}`);
          else if (!r.text.includes(`error[${f.error}]`)) problem(p, f.line, `sample must fail with ${f.error}: ${firstLine(r.text)}`);
          continue;
        }
        const r = hasTests
          ? run("test", file)
          : hasMain
            ? run("build", file, "-o", path.join(tmp, "sample"))
            : /^@export fn /m.test(code)
              ? run("build", "--emit", "staticlib", file, "-o", path.join(tmp, "sample.a"))
              : run("check", file);
        if (!r.ok) problem(p, f.line, `sample does not build: ${firstLine(r.text)}`);
      }
    }
    for (const s of samples) {
      count++;
      fs.writeFileSync(path.join(tmp, `${s.name}.fl`), s.code + "\n");
      const r = run("check", `${s.name}.fl`);
      const at = { file: `docs/site/samples/${s.name}.fl` };
      if (s.out === "" && !r.ok) problem(at, 1, `sample does not build: ${firstLine(r.text)}`);
      if (s.out !== "" && r.text.trim() !== s.out) problem(at, 1, `compiler output is different from ${s.name}.out:\n${r.text.trim()}`);
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
  return count;
}

if (flag("--check")) {
  const checked = checkSamples();
  problems.sort((a, b) => (a.file === b.file ? a.line - b.line : a.file < b.file ? -1 : 1));
  const summary = `${order.length} pages, ${linkCount} links, ${checked} samples: ${problems.length === 0 ? "nothing wrong" : problems.length + " problem(s)"}`;
  for (const p of problems) console.log(`${p.file}:${p.line}: ${p.what}`);
  console.log(`docs check: ${summary}`);
  process.exit(problems.length === 0 ? 0 : 1);
}

const gitRev = (() => {
  const r = spawnSync("git", ["rev-parse", "--short", "HEAD"], { cwd: repoDir, encoding: "utf8" });
  return r.status === 0 ? r.stdout.trim() : "";
})();

const site = {
  flint: {
    version: (read(path.join(repoDir, "Cargo.toml")).match(/^version\s*=\s*"([^"]+)"/m) ?? [])[1] ?? "0.1.0",
    build: gitRev,
  },
  built: new Date().toISOString(),
  root: root ? root.file : "",
  samples,
  sections: sections.map((s) => ({ name: s.name, pages: s.pages.map((p) => p.path) })),
  pages: order.map((p, i) => ({
    path: p.path,
    file: p.file,
    md: mdOf(p),
    title: p.title,
    section: p.section,
    parent: p.parent,
    kids: p.kids.map((k) => k.path),
    blurb: p.note ?? p.blurb,
    prev: i > 0 ? order[i - 1].path : "",
    next: i + 1 < order.length ? order[i + 1].path : "",
    headings: p.heads.filter((h) => h.top).map((h) => ({ level: h.level, id: h.id, title: h.title })),
    parts: p.parts.map((x) => ({
      k: x.k,
      text: x.text ?? "",
      level: x.level ?? 0,
      id: x.id ?? "",
      title: x.title ?? "",
      raw: x.raw ?? "",
      lang: x.lang ?? "",
      code: x.code ?? "",
      error: x.error ?? "",
      line: x.line ?? 0,
    })),
  })),
};

write(path.join(outDir, "pages.json"), JSON.stringify(site));
for (const p of order) write(path.join(outDir, mdOf(p)), p.text);

// ---- Pre-render static 1200x630 OG PNG share cards via `mote build --lib` ----
async function buildOgCards() {
  const ogSrc = path.join(here, "og.mote");
  if (!moteBin || !fs.existsSync(moteBin) || !fs.existsSync(ogSrc)) return 0;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "flint-og-"));
  try {
    const libOut = path.join(tmp, "og.mjs");
    const r = spawnSync(moteBin, ["build", ogSrc, "--lib", "--out", libOut], { encoding: "utf8" });
    if (r.status !== 0) {
      console.warn(`og: warning: mote build --lib og.mote failed: ${r.stderr || r.stdout}`);
      return 0;
    }
    const mod = await import(pathToFileURL(libOut).href);
    const ogOutDir = path.join(outDir, "og");
    fs.mkdirSync(ogOutDir, { recursive: true });
    let count = 0;
    for (const p of site.pages) {
      const slugName = p.path === "" ? "index" : p.path;
      const png = await mod.renderOgCard(slugName, p.section, p.title, p.blurb);
      const dest = path.join(ogOutDir, `${slugName}.png`);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, png);
      count++;
    }
    return count;
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

const ogCount = await buildOgCards();

// ---- llms.txt & llms-full.txt -----------------------------------------------
const siteName = "Flint Language Documentation";
let llms = `# ${siteName}\n\n`;
llms += `> ${TAGLINE}. ${SUMMARY}\n\n`;
llms +=
  "Official documentation for Flint (https://flintlang.sh).\n\n" +
  "- **Full single-file docs:** [`llms-full.txt`](llms-full.txt)\n" +
  "- **Raw Markdown:** Every page `/<slug>` is available as `/<slug>.md` (root page is `index.md`).\n" +
  "- **Structured JSON:** [`pages.json`](pages.json)\n\n";

for (const s of sections) {
  llms += `## ${s.name}\n\n`;
  for (const p of s.pages) {
    const desc = p.note ?? p.blurb;
    llms += `- [${p.title}](${encodeURI(mdOf(p))})${desc ? ": " + desc : ""}\n`;
  }
  llms += "\n";
}
write(path.join(outDir, "llms.txt"), llms);

let full = `# ${siteName}: Complete Reference\n\nOfficial Flint documentation (https://flintlang.sh). Every page is enclosed in <page> tags in reading order.\n`;
for (const p of order) {
  full += `\n<page path="${mdOf(p)}" source="${p.file}" title="${p.title.replace(/"/g, "'")}" section="${p.section.replace(/"/g, "'")}">\n\n${p.text.trim()}\n\n</page>\n`;
}
write(path.join(outDir, "llms-full.txt"), full);

problems.sort((a, b) => (a.file === b.file ? a.line - b.line : a.file < b.file ? -1 : 1));
const summary = `${order.length} pages, ${linkCount} links, ${ogCount} OG PNG cards: ${problems.length === 0 ? "nothing wrong" : problems.length + " problem(s)"}`;
console.log(`docs: ${summary}`);
console.log(`docs: wrote ${path.relative(process.cwd(), outDir) || "."} (pages.json ${fs.statSync(path.join(outDir, "pages.json")).size} bytes)`);
if (problems.length > 0) {
  for (const p of problems) console.error(`${p.file}:${p.line}: ${p.what}`);
  process.exit(1);
}
