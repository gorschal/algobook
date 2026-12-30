import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import katex from "katex";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const mmdcBin = path.join(scriptDir, "node_modules", ".bin", "mmdc");
const files = process.argv.slice(2).filter((file) => file.endsWith(".md"));

if (files.length === 0) {
  console.log("No Markdown files to validate");
  process.exit(0);
}

const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "algobook-docs-"));
const puppeteerConfigPath = path.join(tempDir, "puppeteer-config.json");
fs.writeFileSync(
  puppeteerConfigPath,
  JSON.stringify({
    executablePath: findChrome(),
    args: ["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
  }),
);

let errors = 0;

function reportError(file, line, message) {
  console.error(`${file}:${line}: ${message}`);
  errors++;
}

function findChrome() {
  const candidates = [
    process.env.PUPPETEER_EXECUTABLE_PATH,
    process.env.CHROME_PATH,
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  return candidates.find((candidate) => fs.existsSync(candidate));
}

function maskInlineCode(line) {
  let result = "";
  let index = 0;
  while (index < line.length) {
    if (line[index] !== "`") {
      result += line[index++];
      continue;
    }
    let runEnd = index;
    while (runEnd < line.length && line[runEnd] === "`") runEnd++;
    const ticks = line.slice(index, runEnd);
    const close = line.indexOf(ticks, runEnd);
    if (close === -1) {
      result += line.slice(index);
      break;
    }
    result += " ".repeat(close + ticks.length - index);
    index = close + ticks.length;
  }
  return result;
}

function validateKatex(file, line, expression, displayMode) {
  if (expression.trim() === "") {
    reportError(file, line, "empty math expression");
    return;
  }
  try {
    katex.renderToString(expression, { throwOnError: true, displayMode, strict: "ignore" });
  } catch (error) {
    reportError(file, line, `invalid math: ${error.message}`);
  }
}

function validateInlineMath(file, lineNumber, text) {
  const masked = maskInlineCode(text);
  let index = 0;
  while (index < masked.length) {
    if (masked[index] === "\\") {
      index += 2;
      continue;
    }
    if (masked[index] !== "$") {
      index++;
      continue;
    }
    let end = index + 1;
    while (end < masked.length) {
      if (masked[end] === "\\") {
        end += 2;
        continue;
      }
      if (masked[end] === "$") break;
      end++;
    }
    if (end >= masked.length) {
      reportError(file, lineNumber, "unclosed inline math delimiter '$'");
      return;
    }
    validateKatex(file, lineNumber, text.slice(index + 1, end), false);
    index = end + 1;
  }
}

function validateMath(file, content) {
  const lines = content.split(/\r?\n/);
  let inFrontMatter = lines[0]?.trim() === "---";
  let fence = null;
  let displayMath = null;
  let displayStartLine = 0;

  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const lineNumber = index + 1;

    if (inFrontMatter) {
      if (index > 0 && line.trim() === "---") inFrontMatter = false;
      continue;
    }

    const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    if (fence) {
      if (
        fenceMatch &&
        fenceMatch[1][0] === fence.char &&
        fenceMatch[1].length >= fence.length &&
        fenceMatch[2].trim() === ""
      ) {
        fence = null;
      }
      continue;
    }
    if (fenceMatch) {
      fence = { char: fenceMatch[1][0], length: fenceMatch[1].length };
      continue;
    }

    if (displayMath !== null) {
      const masked = maskInlineCode(line);
      const closeIndex = masked.indexOf("$$");
      if (closeIndex === -1) {
        displayMath += `\n${line}`;
        continue;
      }
      displayMath += `\n${line.slice(0, closeIndex)}`;
      validateKatex(file, displayStartLine, displayMath, true);
      displayMath = null;
      validateInlineMath(file, lineNumber, line.slice(closeIndex + 2));
      continue;
    }

    let remaining = line;
    while (true) {
      const masked = maskInlineCode(remaining);
      const openIndex = masked.indexOf("$$");
      if (openIndex === -1) {
        validateInlineMath(file, lineNumber, remaining);
        break;
      }
      validateInlineMath(file, lineNumber, remaining.slice(0, openIndex));
      const afterOpen = remaining.slice(openIndex + 2);
      const maskedAfterOpen = maskInlineCode(afterOpen);
      const closeIndex = maskedAfterOpen.indexOf("$$");
      if (closeIndex === -1) {
        displayMath = afterOpen;
        displayStartLine = lineNumber;
        break;
      }
      validateKatex(file, lineNumber, afterOpen.slice(0, closeIndex), true);
      remaining = afterOpen.slice(closeIndex + 2);
    }
  }

  if (fence) {
    reportError(file, lines.length, "unclosed code fence");
  }
  if (displayMath !== null) {
    reportError(file, displayStartLine, "unclosed display math delimiter '$$'");
  }
}

function validateMermaid(file, content) {
  const lines = content.split(/\r?\n/);
  let inFrontMatter = lines[0]?.trim() === "---";
  let fence = null;
  let mermaid = null;
  let diagramIndex = 0;

  const validateBlock = (startLine, source) => {
    diagramIndex++;
    const inputPath = path.join(tempDir, `diagram-${diagramIndex}.mmd`);
    const outputPath = path.join(tempDir, `diagram-${diagramIndex}.svg`);
    fs.writeFileSync(inputPath, source);
    const result = spawnSync(
      mmdcBin,
      ["-q", "-p", puppeteerConfigPath, "-i", inputPath, "-o", outputPath],
      { encoding: "utf8", timeout: 60_000 },
    );
    if (result.error) {
      reportError(file, startLine, `mermaid error: ${result.error.message}`);
      return;
    }
    if (result.status !== 0) {
      const details = (result.stderr || result.stdout || "").trim().split("\n").slice(0, 12).join("\n");
      reportError(file, startLine, `mermaid error:\n${details}`);
    }
  };

  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const lineNumber = index + 1;

    if (inFrontMatter) {
      if (index > 0 && line.trim() === "---") inFrontMatter = false;
      continue;
    }

    if (!fence) {
      const opening = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
      if (!opening) continue;
      fence = { char: opening[1][0], length: opening[1].length };
      const info = opening[2].trim().split(/\s+/)[0]?.toLowerCase();
      if (info === "mermaid") {
        mermaid = { startLine: lineNumber + 1, lines: [] };
      }
      continue;
    }

    const closing = line.match(/^ {0,3}(`{3,}|~{3,})\s*$/);
    if (closing && closing[1][0] === fence.char && closing[1].length >= fence.length) {
      if (mermaid) {
        validateBlock(mermaid.startLine, mermaid.lines.join("\n"));
        mermaid = null;
      }
      fence = null;
      continue;
    }
    if (mermaid) mermaid.lines.push(line);
  }
  if (mermaid) {
    reportError(file, mermaid.startLine, "unclosed mermaid code block");
  }
}

for (const file of files) {
  const content = fs.readFileSync(file, "utf8");
  validateMath(file, content);
  validateMermaid(file, content);
}

fs.rmSync(tempDir, { recursive: true, force: true });

if (errors > 0) {
  console.error(`\nValidation failed with ${errors} error(s)`);
  process.exit(1);
}
console.log(`Validated ${files.length} file(s): Mermaid diagrams and math formulas are valid`);
