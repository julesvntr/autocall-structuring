#!/usr/bin/env node
/**
 * Build docs/Autocall_structuring_note.docx from docs/note.md with docx-js.
 *
 * docs/note.md is rendered from docs/templates/note.md.tmpl by
 * scripts/render_docs.py (every number comes from results/metrics/*.json);
 * this script only lays it out. The `docx` and `jszip` packages are pinned in
 * docs/package.json and locked in docs/package-lock.json; install them once into
 * docs/node_modules (git-ignored), from which Node resolves them for this file:
 *
 *   npm ci --prefix docs
 *   node docs/build_note.js        # or: make note (render + build)
 *
 * Supported Markdown subset (enough for note.md): `# ` title, `## ` section
 * headings, paragraphs, `- ` bullet lists, pipe tables, figures written as
 * `![caption](relative/path.png){width=f}` where f is a fraction of the text
 * width (default 1), and inline **bold**, *italic*, `code`. HTML comments (the
 * generated-file banner) are dropped. The first paragraph after the title is
 * the byline; the last paragraph of the file is the footer line.
 */
"use strict";

const fs = require("fs");
const path = require("path");

let docx;
let JSZip;
try {
  docx = require("docx");
  JSZip = require("jszip");
} catch (err) {
  console.error("build_note.js: the docx or jszip package is missing; run `npm ci --prefix docs` first (versions in docs/package-lock.json).");
  throw err;
}
const {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  ImageRun,
  PageNumber,
  Packer,
  Paragraph,
  Table,
  TableCell,
  TableRow,
  TextRun,
  WidthType,
  VerticalAlign,
} = docx;

// ---------------------------------------------------------------- layout ----
const FONT = "Calibri";
const BODY_PT = 10.5;
const SMALL_PT = 9; // table
const CAPTION_PT = 8.5; // byline, captions, footer line
const HEADING_PT = 11.5;
const TITLE_PT = 14;
const PAGE_W_TWIPS = 11906; // A4
const PAGE_H_TWIPS = 16838;
const MARGIN_TWIPS = 1134; // 2 cm
const TEXT_W_TWIPS = PAGE_W_TWIPS - 2 * MARGIN_TWIPS; // 9638 twips = 17.0 cm
const TEXT_W_PX = Math.round((TEXT_W_TWIPS / 1440) * 96); // 642 px at 96 dpi
const FIG_MAX_H_PX = 351; // 9.3 cm: a taller figure is narrowed to this height, so that the note keeps to two pages
const LINE_240 = { line: 240, lineRule: "auto" }; // 1.0 line spacing
const GREY = "595959";

const half = (pt) => Math.round(pt * 2);

// -------------------------------------------------------------- parsing -----
const docsDir = __dirname;
const mdPath = path.join(docsDir, "note.md");
// Optional first argument: another output path (layout trials), default docs/Autocall_structuring_note.docx.
const outPath = process.argv[2] ? path.resolve(process.argv[2]) : path.join(docsDir, "Autocall_structuring_note.docx");
// HTML comments (the banner written by scripts/render_docs.py) are not part of the note.
const md = fs
  .readFileSync(mdPath, "utf8")
  .replace(/\r\n/g, "\n")
  .replace(/<!--[\s\S]*?-->[ \t]*\n?/g, "");

function splitBlocks(text) {
  const blocks = [];
  let cur = [];
  for (const line of text.split("\n")) {
    if (line.trim() === "") {
      if (cur.length) blocks.push(cur.join("\n"));
      cur = [];
    } else {
      cur.push(line);
    }
  }
  if (cur.length) blocks.push(cur.join("\n"));
  return blocks;
}

/** Inline parser: **bold**, *italic*, `code`. Returns TextRun[]. */
function inline(text, base) {
  const runs = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0;
  let m;
  const push = (s, extra) => {
    if (!s) return;
    runs.push(new TextRun({ text: s, font: FONT, ...base, ...extra }));
  };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index), {});
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("`")) push(tok.slice(1, -1), { font: "Consolas", size: half((base.sizePt || BODY_PT) - 1) });
    else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last), {});
  return runs;
}

function para(text, opts = {}) {
  const sizePt = opts.sizePt || BODY_PT;
  const base = { size: half(sizePt), color: opts.color, italics: opts.italics, bold: opts.bold };
  return new Paragraph({
    children: inline(text, base),
    alignment: opts.alignment || AlignmentType.JUSTIFIED,
    spacing: { ...LINE_240, before: opts.before || 0, after: opts.after == null ? 40 : opts.after },
    keepNext: opts.keepNext,
    keepLines: opts.keepLines,
    numbering: opts.numbering,
    indent: opts.indent,
    border: opts.border,
  });
}

function heading(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: half(HEADING_PT), bold: true })],
    spacing: { ...LINE_240, before: 90, after: 20 },
    keepNext: true,
  });
}

function title(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: half(TITLE_PT), bold: true })],
    spacing: { ...LINE_240, before: 0, after: 40 },
  });
}

function figure(caption, relPath, widthFrac, before = 20) {
  const imgPath = path.resolve(docsDir, relPath);
  const data = fs.readFileSync(imgPath);
  // PNG header: width at bytes 16-19, height at 20-23 (big endian).
  const pxW = data.readUInt32BE(16);
  const pxH = data.readUInt32BE(20);
  let w = Math.round(TEXT_W_PX * widthFrac);
  let h = Math.round((w * pxH) / pxW);
  if (h > FIG_MAX_H_PX) {
    h = FIG_MAX_H_PX;
    w = Math.round((h * pxW) / pxH);
  }
  const image = new Paragraph({
    children: [new ImageRun({ type: "png", data, transformation: { width: w, height: h } })],
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE_240, before, after: 0 },
    keepNext: true,
  });
  const cap = para(caption, { sizePt: CAPTION_PT, color: GREY, after: 40, alignment: AlignmentType.LEFT });
  return [image, cap];
}

function table(lines) {
  const rows = lines
    .map((l) => l.trim())
    .filter((l) => l.startsWith("|"))
    .map((l) => l.slice(1, -1).split("|").map((c) => c.trim()))
    .filter((cells) => !cells.every((c) => /^:?-+:?$/.test(c)));
  const nCols = rows[0].length;
  // Two-column compact layout: label columns wide, number columns narrow.
  const widths = nCols === 4 ? [3000, 1819, 3000, 1819] : Array(nCols).fill(Math.floor(TEXT_W_TWIPS / nCols));
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const cellMargins = { top: 20, bottom: 30, left: 80, right: 80 };
  const mkCell = (text, i, isHeader, isLast) =>
    new TableCell({
      children: [
        new Paragraph({
          children: [
            new TextRun({ text, font: FONT, size: half(SMALL_PT), bold: isHeader }),
          ],
          alignment: i % 2 === 1 ? AlignmentType.RIGHT : AlignmentType.LEFT,
          spacing: { ...LINE_240, before: 0, after: 0 },
        }),
      ],
      width: { size: widths[i], type: WidthType.DXA },
      margins: cellMargins,
      verticalAlign: VerticalAlign.CENTER,
      borders: {
        top: isHeader ? thin : none,
        bottom: isHeader || isLast ? thin : none,
        left: none,
        right: none,
      },
    });
  const tableRows = rows.map(
    (cells, r) =>
      new TableRow({
        children: cells.map((c, i) => mkCell(c, i, r === 0, r === rows.length - 1)),
        height: { value: 255, rule: docx.HeightRule.ATLEAST },
        cantSplit: true,
        tableHeader: r === 0,
      })
  );
  return new Table({
    rows: tableRows,
    width: { size: TEXT_W_TWIPS, type: WidthType.DXA },
    columnWidths: widths,
    layout: docx.TableLayoutType.FIXED,
  });
}

// ------------------------------------------------------------- assemble -----
const blocks = splitBlocks(md);
const children = [];
let sawTitle = false;
let bylineDone = false;
let prevWasTable = false;

blocks.forEach((block, idx) => {
  const isLast = idx === blocks.length - 1;
  const lines = block.split("\n");
  const first = lines[0];

  if (first.startsWith("# ")) {
    children.push(title(first.slice(2).trim()));
    sawTitle = true;
    return;
  }
  if (first.startsWith("## ")) {
    children.push(heading(first.slice(3).trim()));
    return;
  }
  if (lines.every((l) => l.startsWith("- "))) {
    lines.forEach((l) =>
      children.push(
        para(l.slice(2).trim(), {
          numbering: { reference: "dash", level: 0 },
          after: 0,
        })
      )
    );
    return;
  }
  if (first.startsWith("|")) {
    children.push(table(lines));
    prevWasTable = true; // the next block gets the spacing a table cannot carry
    return;
  }
  const afterTable = prevWasTable ? 80 : 0;
  prevWasTable = false;
  const fig = /^!\[(.*)\]\((.*?)\)(?:\{width=([0-9.]+)\})?\s*$/s.exec(block);
  if (fig) {
    children.push(...figure(fig[1], fig[2], fig[3] ? parseFloat(fig[3]) : 1.0, Math.max(20, afterTable)));
    return;
  }
  const text = lines.join(" ");
  const nextIsTable = idx + 1 < blocks.length && blocks[idx + 1].startsWith("|");
  if (nextIsTable) {
    // Lead-in line of a table: small caption style, kept with the table.
    children.push(para(text, { sizePt: CAPTION_PT, color: GREY, before: 40, after: 30, alignment: AlignmentType.LEFT, keepNext: true }));
    return;
  }
  if (sawTitle && !bylineDone) {
    bylineDone = true;
    children.push(para(text, { sizePt: CAPTION_PT, color: GREY, after: 80, alignment: AlignmentType.LEFT }));
    return;
  }
  if (isLast) {
    children.push(
      para(text, {
        sizePt: CAPTION_PT,
        color: GREY,
        before: 80,
        after: 0,
        alignment: AlignmentType.LEFT,
        border: { top: { style: BorderStyle.SINGLE, size: 4, color: "808080", space: 4 } },
      })
    );
    return;
  }
  children.push(para(text, { before: afterTable }));
});

const doc = new Document({
  creator: "build_note.js",
  title: "Autocall structuring note",
  styles: {
    default: {
      document: { run: { font: FONT, size: half(BODY_PT) } },
    },
  },
  numbering: {
    config: [
      {
        reference: "dash",
        levels: [
          {
            level: 0,
            format: "bullet",
            text: "–",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 284, hanging: 200 } } },
          },
        ],
      },
    ],
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: PAGE_W_TWIPS, height: PAGE_H_TWIPS },
          margin: { top: MARGIN_TWIPS, bottom: MARGIN_TWIPS, left: MARGIN_TWIPS, right: MARGIN_TWIPS, footer: 567 },
        },
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              children: [
                new TextRun({ children: [PageNumber.CURRENT, " / ", PageNumber.TOTAL_PAGES], font: FONT, size: half(SMALL_PT), color: GREY }),
              ],
            }),
          ],
        }),
      },
      children,
    },
  ],
});

// ---------------------------------------------------- reproducible output ---
// docx-js stamps docProps/core.xml and every zip entry with the build time, so two builds of the same
// note.md would differ byte for byte. Both are set to the data snapshot date of the footer line
// ("data snapshot YYYY-MM-DD"): the .docx is then a function of note.md and the figure only.
const snapshot = /data snapshot (\d{4}-\d{2}-\d{2})\b/.exec(md);
if (!snapshot) {
  throw new Error("build_note.js: no 'data snapshot YYYY-MM-DD' in docs/note.md; it dates the .docx metadata");
}
const stampIso = `${snapshot[1]}T00:00:00Z`;
const stamp = new Date(stampIso);

async function reproducible(buf) {
  const zip = await JSZip.loadAsync(buf);
  const corePath = "docProps/core.xml";
  const core = await zip.file(corePath).async("string");
  const stamped = core.replace(
    /(<dcterms:(created|modified)\b[^>]*>)[^<]*(<\/dcterms:\2>)/g,
    (_, open, _tag, close) => `${open}${stampIso}${close}`
  );
  if (!stamped.includes(`>${stampIso}</dcterms:created>`) || !stamped.includes(`>${stampIso}</dcterms:modified>`)) {
    throw new Error("build_note.js: dcterms:created/modified not found in docProps/core.xml");
  }
  zip.file(corePath, stamped);
  zip.forEach((_, entry) => {
    entry.date = stamp;
  });
  return zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE", platform: "DOS" });
}

Packer.toBuffer(doc)
  .then(reproducible)
  .then((buf) => {
    fs.writeFileSync(outPath, buf);
    console.log(`wrote ${outPath} (${buf.length} bytes, ${children.length} blocks, dated ${snapshot[1]})`);
  })
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
