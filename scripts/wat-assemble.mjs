#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// WASM SIMD TTS - Zero-Overhead WebAssembly Text (WAT) Module & Macro Assembler
//
// Assembles modular `.wat` source files into a single flat standard `.wat` document
// fed directly into `wasm-tools parse`, preserving exact hand-tuned instruction order
// and V8 register live ranges with zero runtime overhead.
//
// Supported comment-safe directives:
//   ;;@include "relative/path.wat"
//   ;;@macro NAME(arg1, arg2, ...) ... ;;@endmacro
//   ;;@expand NAME(val1, val2, ...)
//   ;;@repeat var = start..end ... ;;@endrepeat
//   ;;@if <expr> ... [;;@else ...] ;;@endif
//   ${expr}  (variable substitution & compile-time integer arithmetic: + - * / %)

import fs from "node:fs";
import path from "node:path";

/**
 * Evaluate a safe compile-time integer expression (supports + - * / % and parentheses).
 */
function evalIntExpr(rawExpr, env, loc) {
  const tokens = [];
  let i = 0;
  while (i < rawExpr.length) {
    const ch = rawExpr[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if ("+-*/%()".includes(ch)) {
      tokens.push({ type: "op", val: ch });
      i++;
      continue;
    }
    if (/\d/.test(ch)) {
      let j = i;
      while (j < rawExpr.length && /\d/.test(rawExpr[j])) j++;
      tokens.push({ type: "num", val: Number(rawExpr.slice(i, j)) });
      i = j;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < rawExpr.length && /[\w]/.test(rawExpr[j])) j++;
      const name = rawExpr.slice(i, j);
      if (!(name in env)) {
        throw new Error(`${loc}: undefined variable '${name}' in expression '${rawExpr}'`);
      }
      const v = env[name];
      if (typeof v === "number") {
        tokens.push({ type: "num", val: v });
      } else if (/^-?\d+$/.test(String(v).trim())) {
        tokens.push({ type: "num", val: Number(v) });
      } else {
        throw new Error(`${loc}: variable '${name}' ('${v}') is not an integer in '${rawExpr}'`);
      }
      i = j;
      continue;
    }
    throw new Error(`${loc}: unexpected token '${ch}' in expression '${rawExpr}'`);
  }

  let pos = 0;
  function parseExpr() {
    let left = parseTerm();
    while (pos < tokens.length && tokens[pos].type === "op" && (tokens[pos].val === "+" || tokens[pos].val === "-")) {
      const op = tokens[pos++].val;
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  }
  function parseTerm() {
    let left = parseUnary();
    while (pos < tokens.length && tokens[pos].type === "op" && "*/%".includes(tokens[pos].val)) {
      const op = tokens[pos++].val;
      const right = parseUnary();
      if (op === "*") left *= right;
      else if (op === "/") left = Math.trunc(left / right);
      else left %= right;
    }
    return left;
  }
  function parseUnary() {
    if (pos < tokens.length && tokens[pos].type === "op" && tokens[pos].val === "-") {
      pos++;
      return -parseUnary();
    }
    if (pos < tokens.length && tokens[pos].type === "op" && tokens[pos].val === "(") {
      pos++;
      const v = parseExpr();
      if (pos >= tokens.length || tokens[pos].val !== ")") {
        throw new Error(`${loc}: missing ')' in expression '${rawExpr}'`);
      }
      pos++;
      return v;
    }
    if (pos < tokens.length && tokens[pos].type === "num") {
      return tokens[pos++].val;
    }
    throw new Error(`${loc}: invalid expression '${rawExpr}'`);
  }

  const result = parseExpr();
  if (pos !== tokens.length) {
    throw new Error(`${loc}: trailing tokens in expression '${rawExpr}'`);
  }
  return result;
}

function evalCondition(rawCond, env, loc) {
  const m = /^(.*?)\s*(==|!=|<=|>=|<|>)\s*(.*)$/.exec(rawCond.trim());
  if (!m) {
    return evalIntExpr(rawCond, env, loc) !== 0;
  }
  const lhs = evalIntExpr(m[1], env, loc);
  const rhs = evalIntExpr(m[3], env, loc);
  switch (m[2]) {
    case "==":
      return lhs === rhs;
    case "!=":
      return lhs !== rhs;
    case "<":
      return lhs < rhs;
    case "<=":
      return lhs <= rhs;
    case ">":
      return lhs > rhs;
    case ">=":
      return lhs >= rhs;
    default:
      return false;
  }
}

function interpolate(text, env, loc) {
  return text.replace(/\$\{([^}]+)\}/g, (_m, inner) => {
    const trimmed = inner.trim();
    if (/^[A-Za-z_]\w*$/.test(trimmed) && trimmed in env) {
      return String(env[trimmed]);
    }
    return String(evalIntExpr(trimmed, env, loc));
  });
}

function findMatchingEnd(lines, startIdx, openRe, closeRe, elseRe, loc) {
  let depth = 0;
  let elseIdx = -1;
  for (let i = startIdx + 1; i < lines.length; i++) {
    const t = lines[i].trim();
    if (openRe.test(t)) depth++;
    else if (closeRe.test(t)) {
      if (depth === 0) return { endIdx: i, elseIdx };
      depth--;
    } else if (elseRe && depth === 0 && elseRe.test(t)) {
      if (elseIdx !== -1) throw new Error(`${loc}: duplicate ;;@else`);
      elseIdx = i;
    }
  }
  throw new Error(`${loc}: unterminated block directive`);
}

function splitArgs(rawArgs) {
  if (!rawArgs.trim()) return [];
  const args = [];
  let cur = "";
  let depth = 0;
  for (const ch of rawArgs) {
    if (ch === "(" || ch === "{") depth++;
    else if (ch === ")" || ch === "}") depth--;
    if (ch === "," && depth === 0) {
      args.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  args.push(cur.trim());
  return args;
}

const RELAXED_FLOAT_OPS = new Map([
  ["f32x4.relaxed_madd", { arity: 3, emit: (a, b, c) => `(f32x4.add (f32x4.mul ${a} ${b}) ${c})` }],
  ["f32x4.relaxed_nmadd", { arity: 3, emit: (a, b, c) => `(f32x4.sub ${c} (f32x4.mul ${a} ${b}))` }],
  ["f32x4.relaxed_max", { arity: 2, emit: (a, b) => `(f32x4.pmax ${a} ${b})` }],
  ["f32x4.relaxed_min", { arity: 2, emit: (a, b) => `(f32x4.pmin ${a} ${b})` }],
]);

/** Skip WAT whitespace, `;;` line comments, and `(; ... ;)` block comments starting at `pos`. */
function skipWatTrivia(text, pos) {
  const n = text.length;
  while (pos < n) {
    const ch = text[pos];
    if (/\s/.test(ch)) {
      pos++;
      continue;
    }
    if (ch === ";" && text[pos + 1] === ";") {
      pos += 2;
      while (pos < n && text[pos] !== "\n") pos++;
      continue;
    }
    if (ch === "(" && text[pos + 1] === ";") {
      pos += 2;
      let depth = 1;
      while (pos < n && depth > 0) {
        if (text[pos] === "(" && text[pos + 1] === ";") {
          depth++;
          pos += 2;
        } else if (text[pos] === ";" && text[pos + 1] === ")") {
          depth--;
          pos += 2;
        } else {
          pos++;
        }
      }
      continue;
    }
    break;
  }
  return pos;
}

/** Read one balanced WAT S-expression or atom starting at `pos` (after trivia). */
function readWatSExpr(text, pos) {
  const n = text.length;
  const start = pos;
  if (pos >= n) throw new Error("Unexpected EOF while lowering Relaxed SIMD S-expression");
  if (text[pos] === "(") {
    let depth = 0;
    while (pos < n) {
      const ch = text[pos];
      if (ch === ";" && text[pos + 1] === ";") {
        pos += 2;
        while (pos < n && text[pos] !== "\n") pos++;
      } else if (ch === "(" && text[pos + 1] === ";") {
        pos = skipWatTrivia(text, pos);
      } else if (ch === '"') {
        pos++;
        while (pos < n && text[pos] !== '"') {
          if (text[pos] === "\\") pos++;
          pos++;
        }
        pos++;
      } else if (ch === "(") {
        depth++;
        pos++;
      } else if (ch === ")") {
        depth--;
        pos++;
        if (depth === 0) return { expr: text.slice(start, pos), next: pos };
      } else {
        pos++;
      }
    }
    throw new Error("Unterminated S-expression while lowering Relaxed SIMD");
  }
  while (pos < n && !/[\s();"]/.test(text[pos])) pos++;
  return { expr: text.slice(start, pos), next: pos };
}

/**
 * Lower Relaxed-SIMD floating-point S-expressions into standard WebAssembly 128-bit SIMD
 * (`f32x4.add`/`f32x4.sub`/`f32x4.mul`/`f32x4.pmax`/`f32x4.pmin`) for Safari/WebKit fallback builds.
 */
export function lowerRelaxedSimd(text) {
  let out = "";
  let i = 0;
  const n = text.length;

  while (i < n) {
    const ch = text[i];
    if (ch === ";" && text[i + 1] === ";") {
      const start = i;
      while (i < n && text[i] !== "\n") i++;
      out += text.slice(start, i);
      continue;
    }
    if (ch === "(" && text[i + 1] === ";") {
      const start = i;
      i = skipWatTrivia(text, i);
      out += text.slice(start, i);
      continue;
    }
    if (ch === '"') {
      const start = i++;
      while (i < n && text[i] !== '"') {
        if (text[i] === "\\") i++;
        i++;
      }
      i++;
      out += text.slice(start, i);
      continue;
    }
    if (ch === "(") {
      let p = skipWatTrivia(text, i + 1);
      let opEnd = p;
      while (opEnd < n && !/[\s();"]/.test(text[opEnd])) opEnd++;
      const op = text.slice(p, opEnd);
      const spec = RELAXED_FLOAT_OPS.get(op);
      if (spec) {
        p = opEnd;
        const args = [];
        for (let a = 0; a < spec.arity; a++) {
          p = skipWatTrivia(text, p);
          const { expr, next } = readWatSExpr(text, p);
          args.push(lowerRelaxedSimd(expr));
          p = next;
        }
        p = skipWatTrivia(text, p);
        if (text[p] !== ")") {
          throw new Error(`Expected ')' after ${op} (${spec.arity} args), found '${text.slice(p, p + 24)}'`);
        }
        out += spec.emit(...args);
        i = p + 1;
        continue;
      }
    }
    out += ch;
    i++;
  }

  return out;
}

export function assembleWat(entryPath, initialEnv = {}) {
  const macros = new Map();
  const activeFiles = new Set();

  function processLines(lines, filePath, env, baseIndent = "") {
    const out = [];
    const dir = path.dirname(filePath);

    for (let i = 0; i < lines.length; i++) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();
      const loc = `${path.basename(filePath)}:${i + 1}`;
      const lineIndent = rawLine.match(/^(\s*)/)[1];

      // 1. ;;@include "relative/file.wat"
      let m = /^;;@include\s+"([^"]+)"\s*$/.exec(trimmed);
      if (m) {
        const incPath = path.resolve(dir, m[1]);
        if (activeFiles.has(incPath)) {
          throw new Error(`${loc}: circular include '${m[1]}'`);
        }
        activeFiles.add(incPath);
        const incLines = fs.readFileSync(incPath, "utf8").split(/\r?\n/);
        const expanded = processLines(incLines, incPath, env, baseIndent + lineIndent);
        activeFiles.delete(incPath);
        out.push(...expanded);
        continue;
      }

      // 2. ;;@macro NAME(p1, p2) ... ;;@endmacro
      m = /^;;@macro\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*$/.exec(trimmed);
      if (m) {
        const name = m[1];
        const params = splitArgs(m[2]);
        const { endIdx } = findMatchingEnd(lines, i, /^;;@macro\b/, /^;;@endmacro\s*$/, null, loc);
        const body = lines.slice(i + 1, endIdx);
        // Strip common leading whitespace from macro body for clean indentation at expansion sites
        const nonEmpty = body.filter((l) => l.trim().length > 0);
        const minIndent = nonEmpty.reduce((min, l) => Math.min(min, l.match(/^(\s*)/)[1].length), Infinity);
        const dedented = body.map((l) => (l.trim().length ? l.slice(minIndent) : ""));
        macros.set(name, { params, body: dedented, filePath });
        i = endIdx;
        continue;
      }

      // 3. ;;@expand NAME(a1, a2)
      m = /^;;@expand\s+([A-Za-z_]\w*)\s*\((.*)\)\s*$/.exec(trimmed);
      if (m) {
        const name = m[1];
        const macro = macros.get(name);
        if (!macro) {
          throw new Error(`${loc}: unknown macro '${name}'`);
        }
        const rawArgs = splitArgs(m[2]);
        if (rawArgs.length !== macro.params.length) {
          throw new Error(`${loc}: macro '${name}' expects ${macro.params.length} args, got ${rawArgs.length}`);
        }
        const childEnv = { ...env };
        for (let a = 0; a < macro.params.length; a++) {
          childEnv[macro.params[a]] = interpolate(rawArgs[a], env, loc);
        }
        const expanded = processLines(macro.body, macro.filePath, childEnv, baseIndent + lineIndent);
        out.push(...expanded);
        continue;
      }

      // 4. ;;@repeat var = start..end ... ;;@endrepeat
      m = /^;;@repeat\s+([A-Za-z_]\w*)\s*=\s*(.+?)\.\.(.+?)\s*$/.exec(trimmed);
      if (m) {
        const varName = m[1];
        const start = evalIntExpr(m[2], env, loc);
        const end = evalIntExpr(m[3], env, loc);
        const { endIdx } = findMatchingEnd(lines, i, /^;;@repeat\b/, /^;;@endrepeat\s*$/, null, loc);
        const body = lines.slice(i + 1, endIdx);
        for (let v = start; v <= end; v++) {
          const expanded = processLines(body, filePath, { ...env, [varName]: v }, baseIndent);
          out.push(...expanded);
        }
        i = endIdx;
        continue;
      }

      // 5. ;;@if expr ... [;;@else ...] ;;@endif
      m = /^;;@if\s+(.+)$/.exec(trimmed);
      if (m) {
        const cond = evalCondition(m[1], env, loc);
        const { endIdx, elseIdx } = findMatchingEnd(lines, i, /^;;@if\b/, /^;;@endif\s*$/, /^;;@else\s*$/, loc);
        const branch = cond ? lines.slice(i + 1, elseIdx === -1 ? endIdx : elseIdx) : elseIdx === -1 ? [] : lines.slice(elseIdx + 1, endIdx);
        if (branch.length > 0) {
          out.push(...processLines(branch, filePath, env, baseIndent));
        }
        i = endIdx;
        continue;
      }

      if (/^;;@(?:endmacro|endrepeat|else|endif)\b/.test(trimmed)) {
        throw new Error(`${loc}: unexpected directive '${trimmed}'`);
      }

      const interpolated = interpolate(rawLine, env, loc);
      out.push(interpolated.trim().length > 0 ? baseIndent + interpolated : "");
    }

    return out;
  }

  const absEntry = path.resolve(entryPath);
  activeFiles.add(absEntry);
  const entryLines = fs.readFileSync(absEntry, "utf8").split(/\r?\n/);
  const effectiveEnv = { SHARED_MEM: 1, RELAXED_SIMD: 1, ...initialEnv };
  const result = processLines(entryLines, absEntry, effectiveEnv, "");
  activeFiles.delete(absEntry);
  let assembled = result.join("\n") + "\n";
  if (!effectiveEnv.RELAXED_SIMD) {
    assembled = lowerRelaxedSimd(assembled);
    const codeOnly = assembled.replace(/;;[^\n]*/g, "");
    const leftover = codeOnly.match(/[a-z0-9_]+\.relaxed_[a-z0-9_]+/);
    if (leftover) {
      throw new Error(`Unlowered Relaxed SIMD instruction in RELAXED_SIMD=0 build: ${leftover[0]}`);
    }
  }
  return assembled;
}

// CLI entrypoint
if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2);
  let outPath = null;
  let inPath = null;
  const defines = {};
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "-o" || args[i] === "--out") {
      outPath = args[++i];
    } else if (args[i] === "-D" || args[i] === "--define") {
      const kv = args[++i] || "";
      const eq = kv.indexOf("=");
      if (eq > 0) {
        const k = kv.slice(0, eq).trim();
        const v = kv.slice(eq + 1).trim();
        defines[k] = /^-?\d+$/.test(v) ? Number(v) : v;
      } else if (kv) {
        defines[kv] = 1;
      }
    } else if (!inPath) {
      inPath = args[i];
    }
  }
  if (!inPath) {
    console.error("Usage: node scripts/wat-assemble.mjs <entry.wat> [-D KEY=VAL] [-o out.wat]");
    process.exit(1);
  }
  const assembled = assembleWat(inPath, defines);
  if (outPath) {
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, assembled, "utf8");
  } else {
    process.stdout.write(assembled);
  }
}
