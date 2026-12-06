// Nonogram solver: exact line DP + loopy belief propagation + decimation + DFS.
// One program answers 10 puzzles in a single run. Deterministic: all budgets are
// counted in work units (line solves / search nodes), never wall-clock time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- puzzle I/O ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}
function gridText(p, g) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += g[y * p.width + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------- exact line solving (forward/backward DP) ----------
// solveLine: every arrangement of `clue` consistent with `line` weighed; writes the
// cells every arrangement agrees on into `out`. False when no arrangement fits.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const eB = new Int32Array(L + 1), fB = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (line[i] === E ? 1 : 0);
    fB[i + 1] = fB[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => eB[b] - eB[a] === 0;
  const noF = (a, b) => fB[b] - fB[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canE = new Uint8Array(L);
  const fm = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fm[s]++; fm[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fm[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Returns
// {status: 'solved'|'stuck'|'contradiction', work}. `budget` caps line solves.
function lineSolve(p, g, budget, rD = null, cD = null) {
  const W = p.width, H = p.height;
  const rowDirty = rD ?? new Uint8Array(H).fill(1);
  const colDirty = cD ?? new Uint8Array(W).fill(1);
  const rB = new Int8Array(W), rO = new Int8Array(W);
  const cB = new Int8Array(H), cO = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let un = 0;
      for (let x = 0; x < W; x++) { rB[x] = g[y * W + x]; if (rB[x] === U) un++; }
      if (un === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rB, p.rows[y], rO)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rO[x] !== rB[x]) { g[y * W + x] = rO[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let un = 0;
      for (let y = 0; y < H; y++) { cB[y] = g[y * W + x]; if (cB[y] === U) un++; }
      if (un === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(cB, p.cols[x], cO)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (cO[y] !== cB[y]) { g[y * W + x] = cO[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return { status: 'stuck', work };
  return { status: verify(p, g) ? 'solved' : 'contradiction', work };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function verify(p, g) {
  const W = p.width, H = p.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(g.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(lineClue(Array.from({ length: H }, (_, y) => g[y * W + x])), p.cols[x])) return false;
  return true;
}

// ---------- weighted line DP: marginals for belief propagation ----------
// lineMarginals: given a line, its clue, and per-cell priors P(filled) from the
// perpendicular factor, writes into `out` each cell's marginal P(filled) under
// the clue. Returns the total weight Z (0 when infeasible). Determined cells
// (already F/E) are forced to 1/0.
function lineMarginals(line, clue, prior, out) {
  const L = line.length, k = clue.length;
  const p = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    if (line[i] === F) p[i] = 1;
    else if (line[i] === E) p[i] = 0;
    else p[i] = Math.min(0.999999, Math.max(0.000001, prior[i]));
  }
  // blockProd[j][s]: product of p over block j placed at s.
  const W1 = L + 1;
  const bp = new Float64Array(k * W1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      let v = 1;
      for (let c = s; c < s + len; c++) v *= p[c];
      bp[j * W1 + s] = v;
    }
  }
  // fwd[j][i]: weight of placing blocks 0..j-1 in cells [0,i).
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * (1 - p[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1] * (1 - p[i - 1]);
      const s = i - len;
      if (s >= 0) {
        if (j === 1) v += fwd[s] * bp[(j - 1) * W1 + s];
        else if (s >= 1) v += fwd[(j - 1) * W1 + s - 1] * (1 - p[s - 1]) * bp[(j - 1) * W1 + s];
      }
      fwd[j * W1 + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (Z <= 0) return 0;
  // bwd[j][i]: weight of placing blocks j..k-1 in cells [i,L).
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1] * (1 - p[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1] * (1 - p[i]);
      const e = i + len;
      if (e <= L) {
        if (j === k - 1) v += bp[j * W1 + i] * bwd[k * W2 + e];
        else if (e < L) v += bp[j * W1 + i] * (1 - p[e]) * bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v;
    }
  }
  // Marginals: for each block j, V_j(s) = before * blockProd * after; prefix-sum
  // over s, then each cell's filled weight is the range sum over starts covering it.
  const V = new Float64Array(W1);
  const pref = new Float64Array(W1 + 1);
  const fillW = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    V.fill(0);
    for (let s = 0; s + len <= L; s++) {
      let before;
      if (j === 0) before = fwd[s];
      else if (s >= 1) before = fwd[j * W1 + s - 1] * (1 - p[s - 1]);
      else continue;
      const e = s + len;
      let after;
      if (j === k - 1) after = bwd[k * W2 + e];
      else if (e < L) after = (1 - p[e]) * bwd[(j + 1) * W2 + e + 1];
      else continue;
      V[s] = before * bp[j * W1 + s] * after;
    }
    pref[0] = 0;
    for (let s = 0; s <= L; s++) pref[s + 1] = pref[s] + V[s];
    for (let i = 0; i < L; i++) {
      const a = i - len + 1;
      const lo = a < 0 ? 0 : a;
      fillW[i] += pref[i + 1] - pref[lo];
    }
  }
  for (let i = 0; i < L; i++) {
    if (line[i] === F) out[i] = 1;
    else if (line[i] === E) out[i] = 0;
    else out[i] = Math.min(1, Math.max(0, fillW[i] / Z));
  }
  return Z;
}

// ---------- loopy belief propagation ----------
// runBP: iterate row/column marginals; returns beliefs Float64Array P(filled)
// per cell. `iters` fixed (deterministic). `damp` in (0,1]: 1 = no damping.
function runBP(p, g, iters, damp) {
  const W = p.width, H = p.height, N = W * H;
  const rm = new Float64Array(N).fill(0.5);
  const cm = new Float64Array(N).fill(0.5);
  const bel = new Float64Array(N);
  const rLine = new Int8Array(W), cLine = new Int8Array(H);
  const rPrior = new Float64Array(W), cPrior = new Float64Array(H);
  const rMarg = new Float64Array(W), cMarg = new Float64Array(H);
  const EPS = 1e-6;
  const clamp = (v) => (v < EPS ? EPS : v > 1 - EPS ? 1 - EPS : v);
  for (let it = 0; it < iters; it++) {
    // Rows: marginals from column messages; divide out the column prior.
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        rLine[x] = g[y * W + x];
        rPrior[x] = cm[y * W + x];
      }
      if (lineMarginals(rLine, p.rows[y], rPrior, rMarg) === 0) continue;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (rLine[x] !== U) { rm[i] = rLine[x] === F ? 1 : 0; continue; }
        const pr = clamp(rPrior[x]);
        const m = clamp(rMarg[x]);
        const nf = (m / pr) / (m / pr + (1 - m) / (1 - pr));
        rm[i] = damp * nf + (1 - damp) * rm[i];
      }
    }
    // Columns: marginals from row messages; divide out the row prior.
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        cLine[y] = g[y * W + x];
        cPrior[y] = rm[y * W + x];
      }
      if (lineMarginals(cLine, p.cols[x], cPrior, cMarg) === 0) continue;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (cLine[y] !== U) { cm[i] = cLine[y] === F ? 1 : 0; continue; }
        const pr = clamp(cPrior[y]);
        const m = clamp(cMarg[y]);
        const nf = (m / pr) / (m / pr + (1 - m) / (1 - pr));
        cm[i] = damp * nf + (1 - damp) * cm[i];
      }
    }
  }
  for (let i = 0; i < N; i++) {
    if (g[i] === F) { bel[i] = 1; continue; }
    if (g[i] === E) { bel[i] = 0; continue; }
    const a = rm[i], b = cm[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    bel[i] = den > 0 ? num / den : 0.5;
  }
  return bel;
}

// ---------- solver driver ----------
// Work is counted in line solves (lineSolve work) plus BP cost (each BP
// iteration over the whole grid counts as W+H line solves, a fair proxy).
// All budgets are deterministic counts, never wall-clock time.
// Two phases: (1) BP decimation — run BP once, then fix cells one at a time
// from those beliefs (cheap line solves), re-running BP only when the
// beliefs run out; this collapses the puzzle to a small hard core.
// (2) DFS over the small remainder, backtracking with line solving.
function solvePuzzle(p, budget) {
  const W = p.width, H = p.height, N = W * H;
  let work = 0;
  const g = new Int8Array(N);
  let r = lineSolve(p, g, budget - work);
  work += r.work;
  if (r.status === 'solved') return { grid: g, solved: true, work };
  if (r.status === 'contradiction') return { grid: g, solved: false, work };
  const THRESH = 0.49;
  let out = false;
  for (let round = 0; round < 60 && !out; round++) {
    let unk = 0;
    for (let i = 0; i < N; i++) if (g[i] === U) unk++;
    if (unk === 0) break;
    const bel = runBP(p, g, 8, 0.6);
    work += 8 * (W + H);
    if (work >= budget) { out = true; break; }
    let fixed = 0;
    for (let guard = 0; guard < 600; guard++) {
      let cell = -1, best = THRESH;
      for (let i = 0; i < N; i++) {
        if (g[i] !== U) continue;
        const s = Math.abs(bel[i] - 0.5);
        if (s > best) { best = s; cell = i; }
      }
      if (cell < 0) break;
      const val = bel[cell] >= 0.5 ? F : E;
      const g2 = g.slice();
      g2[cell] = val;
      const r2 = lineSolve(p, g2, budget - work);
      work += r2.work;
      if (work >= budget) { out = true; break; }
      if (r2.status === 'contradiction') {
        const g3 = g.slice();
        g3[cell] = val === F ? E : F;
        const r3 = lineSolve(p, g3, budget - work);
        work += r3.work;
        if (work >= budget) { out = true; break; }
        if (r3.status === 'contradiction') break;
        g.set(g3);
        fixed++;
        if (r3.status === 'solved') return { grid: g, solved: true, work };
      } else {
        g.set(g2);
        fixed++;
        if (r2.status === 'solved') return { grid: g, solved: true, work };
      }
    }
    if (fixed === 0) break;
  }
  if (out) return { grid: g, solved: false, work };
  // Phase 2: DFS over the small remainder. Branch on a cell in the most
  // constrained line (fewest unknowns), trying F then E.
  function dfs(grid) {
    if (out) return null;
    const st = lineSolve(p, grid, budget - work);
    work += st.work;
    if (work >= budget) { out = true; return null; }
    if (st.status === 'contradiction') return null;
    if (st.status === 'solved') return grid;
    let cell = -1, bestCount = 1e9;
    for (let y = 0; y < H; y++) {
      let c = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === U) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { cell = y * W + x; break; }
      }
    }
    if (cell < 0) return null;
    for (const v of [F, E]) {
      const g2 = grid.slice();
      g2[cell] = v;
      const s = dfs(g2);
      if (s) return s;
      if (out) return null;
    }
    return null;
  }
  const sol = dfs(g.slice());
  if (sol) return { grid: sol, solved: true, work };
  return { grid: g, solved: false, work };
}

// ---------- main ----------
// Per-puzzle work budget scales with size; the whole set stays far inside
// the 60 s wall by work, not by clock. Small puzzles get a modest budget,
// large ones a bigger one; the sum is capped by the global budget.
function budgetFor(p) {
  const n = p.width * p.height;
  if (n <= 900) return 20000;
  if (n <= 2500) return 60000;
  return 200000;
}
function main() {
  const ids = readdirSync(IN).sort();
  let totalWork = 0;
  const GLOBAL = 800000;
  for (const id of ids) {
    const puzzle = readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    const b = Math.min(budgetFor(puzzle), GLOBAL - totalWork);
    const { grid, solved, work } = solvePuzzle(puzzle, Math.max(b, 5000));
    totalWork += work;
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), gridText(puzzle, grid));
  }
}
main();
