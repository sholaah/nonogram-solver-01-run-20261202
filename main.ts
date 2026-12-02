// Nonogram solver: exact line DP + propagation to a fixed point + depth-first
// search over the most constrained line. Deterministic: the search is cut off
// by a work budget (line solves counted), never by the wall clock, so two
// executions write the same bytes. Cell values: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

// Work budget per puzzle, in line solves. Calibrated on the practice set:
// the whole set must stay far inside the 60 s wall even on a slower machine.
export const WORK_PER_PUZZLE = 400000;

// ---- scratch buffers for the line solver (reused; the solver is never re-entered)
let _fw = null, _bw = null, _eb = null, _fb = null, _fm = null, _cL = 0, _cK = 0;
function scratch(L, k) {
  if (L > _cL || k > _cK) {
    _cL = Math.max(_cL, L); _cK = Math.max(_cK, k);
    _fw = new Uint8Array((_cK + 1) * (_cL + 1));
    _bw = new Uint8Array((_cK + 1) * (_cL + 2));
    _eb = new Int32Array(_cL + 1); _fb = new Int32Array(_cL + 1);
    _fm = new Int32Array(_cL + 1);
  }
}

// One line solved exactly: every block arrangement consistent with the known
// cells is weighed; `out` gets the cells they all agree on. False = no
// arrangement fits (contradiction).
export function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  scratch(L, k);
  const eb = _eb, fb = _fb;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === 2 ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === 1 ? 1 : 0);
  }
  const noE = (a, b) => eb[b] - eb[a] === 0;
  const noF = (a, b) => fb[b] - fb[a] === 0;
  const W = L + 1, fwd = _fw;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W, prev = (j - 1) * W;
    fwd[base] = 0; // j blocks never fit in zero cells (scratch reuse: set explicitly)
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== 1) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;
  const W2 = L + 2, bwd = _bw;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks never fit in an empty range (scratch reuse)
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== 1 && bwd[base + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== 1 && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  const fill = _fm;
  for (let c = 0; c <= L; c++) fill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== 1 && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fill[s]++; fill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const f = run > 0;
    let e = false;
    if (line[c] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = true; break; }
      }
    }
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

// The block lengths of one line of cells.
export function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

export function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    s = s.trim();
    return s === '' || s === '0' ? [] : s.split(/\s+/).map(Number);
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

export function verify(puz, g) {
  const { w, h } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) {
    if (!same(lineClue(g.subarray(y * w, (y + 1) * w)), puz.rows[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    const col = [];
    for (let y = 0; y < h; y++) col.push(g[y * w + x]);
    if (!same(lineClue(col), puz.cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on `g` (changed in place). Status:
// 'solved' | 'stuck' (unknowns left, or work budget spent) | 'bad'.
// `w` is the shared work counter {n}; `max` its cap in line solves.
export function propagate(puz, g, w, max) {
  const { w: W, h: H } = puz;
  const rD = new Uint8Array(H).fill(1), cD = new Uint8Array(W).fill(1);
  const rb = new Int8Array(W), ro = new Int8Array(W);
  const cb = new Int8Array(H), co = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (rb[x] === 0) unk++; }
      if (!unk) continue;
      if (++w.n > max) return 'stuck';
      if (!solveLine(rb, puz.rows[y], ro)) return 'bad';
      for (let x = 0; x < W; x++) {
        if (ro[x] !== rb[x]) { g[y * W + x] = ro[x]; cD[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (cb[y] === 0) unk++; }
      if (!unk) continue;
      if (++w.n > max) return 'stuck';
      if (!solveLine(cb, puz.cols[x], co)) return 'bad';
      for (let y = 0; y < H; y++) {
        if (co[y] !== cb[y]) { g[y * W + x] = co[y]; rD[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'stuck';
  return verify(puz, g) ? 'solved' : 'bad';
}

// First unknown cell of the line (row or column) with the fewest unknowns.
export function branchCell(puz, g) {
  const { w: W, h: H } = puz;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) {
      if (g[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) {
      if (g[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// Depth-first search for one solution. Returns the solved grid, or null when
// the work budget runs out or no solution exists under it.
export function search(puz, maxWork) {
  const w = { n: 0 };
  const dfs = (g) => {
    if (w.n > maxWork) return null;
    const st = propagate(puz, g, w, maxWork);
    if (st === 'bad' || w.n > maxWork) return null;
    if (st === 'solved') return g;
    const cell = branchCell(puz, g);
    if (cell < 0) return null;
    for (const v of [1, 2]) {
      const g2 = g.slice();
      g2[cell] = v;
      const s = dfs(g2);
      if (s) return s;
      if (w.n > maxWork) return null;
    }
    return null;
  };
  return dfs(new Int8Array(puz.w * puz.h));
}

// Solve one puzzle; `workUsed` (optional {n}) receives the line solves spent.
// Falls back to the line-solved partial grid when the search gives up.
export function solvePuzzle(puz, maxWork = WORK_PER_PUZZLE, workUsed = null) {
  const found = search(puz, maxWork);
  if (found) {
    if (workUsed) workUsed.n = -1; // caller measures separately when needed
    return found;
  }
  const g = new Int8Array(puz.w * puz.h);
  const w = { n: 0 };
  propagate(puz, g, w, maxWork);
  if (workUsed) workUsed.n = w.n;
  return g;
}

export function gridText(puz, g) {
  const rows = [];
  for (let y = 0; y < puz.h; y++) {
    let s = '';
    for (let x = 0; x < puz.w; x++) s += g[y * puz.w + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const g = solvePuzzle(puz);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puz, g));
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
