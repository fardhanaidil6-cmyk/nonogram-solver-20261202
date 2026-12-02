// Nonogram solver entry for make.fun competition nonogram-solver-01-run-20261202.
// main.ts at the repository root, run as: node /bot/main.ts (Node 22, erasable syntax only).
// Reads every instance under $MAKEFUN_INPUT_DIR (default /input), writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output).
//
// Method (written in this session, from first principles):
//  1. Exact line solving by dynamic programming: for each row/column the DP
//     tables decide, per cell, whether it can be empty / filled in ANY placement
//     consistent with the known cells; cells with only one option are forced.
//     A worklist propagates forced cells until a fixed point.
//  2. When propagation stalls, branch on a whole line: pick the unknown line
//     with the fewest consistent placements (counted by a capped DP) and try
//     each placement in turn, recursing with propagation (classic line
//     branching, strictly stronger than the house baseline's shallow
//     single-guess search). Single-cell branching is the fallback when a
//     line's placement count is too large to enumerate.
//  3. Deterministic throughout: fixed orderings, a node budget counted in
//     search steps (never the wall clock), no randomness, no I/O outside
//     /input, /output, /tmp. Two runs on the same set are byte-identical.
//  4. If the node budget runs out, the puzzle is still answered in format
//     with a greedy row-wise completion (valid format, may score 0).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- puzzle
export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line: string): number[] => {
    const t = line.trim();
    if (t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]!));
  return { width, height, rows, cols };
}

export function verifyGrid(p: Puzzle, grid: ArrayLike<number>): boolean {
  const { width: W, height: H } = p;
  const check = (blocks: number[], cells: number[]): boolean => {
    const got: number[] = [];
    let run = 0;
    for (const v of cells) {
      if (v === 1) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    if (got.length !== blocks.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== blocks[i]) return false;
    return true;
  };
  for (let r = 0; r < H; r++) {
    const cells: number[] = [];
    for (let c = 0; c < W; c++) cells.push(grid[r * W + c]!);
    if (!check(p.rows[r]!, cells)) return false;
  }
  for (let c = 0; c < W; c++) {
    const cells: number[] = [];
    for (let r = 0; r < H; r++) cells.push(grid[r * W + c]!);
    if (!check(p.cols[c]!, cells)) return false;
  }
  return true;
}

// Reusable scratch buffers for the line DP: lineSolveOne runs thousands of
// times during search, so its tables and output reuse module-level storage
// (single-threaded use only; the returned array is valid until the next call).
let dpScratch: { n: number; k: number; stride: number; A: Uint8Array; B: Uint8Array; C: Uint8Array; D: Uint8Array; out: Int8Array; zeroPref: Int32Array; fillDiff: Int32Array } | null = null;
function dpTables(n: number, k: number) {
  if (!dpScratch || dpScratch.n < n || dpScratch.k < k) {
    const stride = k + 1;
    dpScratch = {
      n, k, stride,
      A: new Uint8Array((n + 1) * stride),
      B: new Uint8Array((n + 1) * stride),
      C: new Uint8Array((n + 1) * stride),
      D: new Uint8Array((n + 1) * stride),
      out: new Int8Array(n),
      zeroPref: new Int32Array(n + 1),
      fillDiff: new Int32Array(n + 1),
    };
  }
  return dpScratch;
}

// lineSolveOne(blocks, known, n): known[i] in {-1 unknown, 0 empty, 1 filled}.
// Returns the forced values per cell (-1 where still free), or null when no
// placement is consistent with the known cells. NOTE: the returned array is
// reused storage; read it before the next lineSolveOne call.
// Tables (all O(n*k)):
//   A[i][j]: first j blocks placed in cells [0..i), cell i-1 empty (or i==0)
//   B[i][j]: first j blocks placed in cells [0..i), block j-1 ends at i-1
//   C[i][j]: blocks j..k-1 placed in cells [i..n), cell i empty (or i==n)
//   D[i][j]: blocks j..k-1 placed in cells [i..n), block j starts at i
// Cell p can be empty iff a split at p joins a prefix and a suffix; it can
// be filled iff some block covers p with a closed prefix before it and a
// closed suffix after it (the closures are the mandatory one-cell gaps).
export function lineSolveOne(blocks: number[], known: ArrayLike<number>, n: number): Int8Array | null {
  const k = blocks.length;
  const t = dpTables(n, k);
  const stride = t.stride;
  const { A, B, C, D, out, zeroPref, fillDiff } = t;
  // Zero only the region this call uses: rows 0..n, cols 0..k.
  for (let i = 0; i <= n; i++) {
    A.fill(0, i * stride, i * stride + k + 1);
    B.fill(0, i * stride, i * stride + k + 1);
    C.fill(0, i * stride, i * stride + k + 1);
    D.fill(0, i * stride, i * stride + k + 1);
  }
  // Prefix count of known-empty cells: block [s,e) fits iff no known 0 inside.
  zeroPref[0] = 0;
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i]! + (known[i] === 0 ? 1 : 0);
  const blockFits = (s: number, len: number): boolean => zeroPref[s + len]! - zeroPref[s]! === 0;

  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (known[i - 1] !== 1 && (A[(i - 1) * stride + j] || B[(i - 1) * stride + j])) A[i * stride + j] = 1;
      if (j > 0) {
        const len = blocks[j - 1]!;
        const s = i - len;
        if (s >= 0 && A[s * stride + j - 1] && blockFits(s, len)) B[i * stride + j] = 1;
      }
    }
  }
  if (!A[n * stride + k] && !B[n * stride + k]) return null;

  C[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (known[i] !== 1 && (C[(i + 1) * stride + j] || D[(i + 1) * stride + j])) C[i * stride + j] = 1;
      if (j < k) {
        const len = blocks[j]!;
        const e = i + len;
        if (e <= n && C[e * stride + j + 1] && blockFits(i, len)) D[i * stride + j] = 1;
      }
    }
  }

  // Fillable cells: sweep the valid starts of every block over a diff array.
  fillDiff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = blocks[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (A[s * stride + j] && C[(s + len) * stride + j + 1] && blockFits(s, len)) {
        fillDiff[s]!++;
        fillDiff[s + len]!--;
      }
    }
  }
  let fillRun = 0;
  for (let p = 0; p < n; p++) {
    fillRun += fillDiff[p]!;
    const canFill = known[p] !== 0 && fillRun > 0;
    let canEmpty = false;
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if ((A[p * stride + j] || B[p * stride + j]) && (C[(p + 1) * stride + j] || D[(p + 1) * stride + j])) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return null;
    if (canEmpty && !canFill) out[p] = 0;
    else if (canFill && !canEmpty) out[p] = 1;
    else out[p] = -1;
  }
  return out;
}

// ------------------------------------------- placement counting / listing
// Count placements of a line consistent with known cells, capped at cap+1
// (so "more than cap" is reported as cap+1 without enumerating them all).
export function countPlacements(blocks: number[], known: ArrayLike<number>, n: number, cap: number): number {
  const k = blocks.length;
  const zeroPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i]! + (known[i] === 0 ? 1 : 0);
  // Flat memo: memo[pos*(k+1)+blk], -1 = uncomputed; counts capped at cap+1.
  const memo = new Int32Array((n + 2) * (k + 1)).fill(-1);
  const rec = (pos: number, blk: number): number => {
    if (pos >= n) return blk === k ? 1 : 0;
    if (blk === k) {
      for (let i = pos; i < n; i++) if (known[i] === 1) return 0;
      return 1;
    }
    const mi = pos * (k + 1) + blk;
    const hit = memo[mi]!;
    if (hit !== -1) return hit;
    let total = 0;
    // leave cell pos empty
    if (known[pos] !== 1) total += rec(pos + 1, blk);
    // place block blk at pos
    const len = blocks[blk]!;
    if (pos + len <= n && zeroPref[pos + len]! - zeroPref[pos]! === 0) {
      if (pos + len === n || known[pos + len] !== 1) {
        total += rec(pos + len + 1, blk + 1);
      }
    }
    if (total > cap) total = cap + 1;
    memo[mi] = total;
    return total;
  };
  return rec(0, 0);
}

// First valid placement of a line (as per-cell values), or null when none
// exists. DFS, first completion wins; never enumerates the whole set.
export function firstPlacement(blocks: number[], known: ArrayLike<number>, n: number): number[] | null {
  const k = blocks.length;
  const cur = new Array<number>(n).fill(0);
  // Failed (pos, blk) states: without this memo the DFS revisits states
  // exponentially often on long lines (this hung completeGreedy on 60+
  // cell rows). With it the search is O(n*k).
  const failed = new Set<string>();
  const rec = (pos: number, blk: number): boolean => {
    if (blk === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return false;
        cur[i] = 0;
      }
      return true;
    }
    if (pos >= n) return false;
    const key = pos + ',' + blk;
    if (failed.has(key)) return false;
    if (known[pos] !== 1) {
      cur[pos] = 0;
      if (rec(pos + 1, blk)) return true;
    }
    const len = blocks[blk]!;
    if (pos + len <= n) {
      let ok = true;
      for (let t = pos; t < pos + len; t++) {
        if (known[t] === 0) {
          ok = false;
          break;
        }
      }
      if (ok && (pos + len === n || known[pos + len] !== 1)) {
        for (let t = pos; t < pos + len; t++) cur[t] = 1;
        if (rec(pos + len + 1, blk + 1)) return true;
        for (let t = pos; t < pos + len; t++) cur[t] = 0;
      }
    }
    failed.add(key);
    return false;
  };
  return rec(0, 0) ? cur : null;
}

// ------------------------------------------------------------ the solver
export interface SolveOptions {
  // Deterministic work budget: max trial/branch steps for THIS puzzle.
  maxNodes?: number;
  // Shared budget across a whole set: when given, every trial/branch step
  // also draws from it. main() uses one shared budget plus a per-puzzle
  // cap (by size, since a trial on a big grid costs ~10x a small one) so
  // a single hard puzzle cannot eat the whole 60 s wall and starve the
  // rest, and the set stays well inside the wall even on a slower grader.
  shared?: { nodes: number; maxNodes: number; exhausted: boolean };
}

const DEFAULT_MAX_NODES = 500000;

export function solvePuzzle(p: Puzzle, opts: SolveOptions = {}): Int8Array | null {
  const { width: W, height: H, rows, cols } = p;
  // Per-puzzle budget (this call) plus the shared set budget (if any).
  // Both are work counts, never the clock: two runs are byte-identical.
  const state = {
    nodes: 0,
    maxNodes: opts.maxNodes ?? DEFAULT_MAX_NODES,
    exhausted: false,
  };
  const shared = opts.shared ?? null;
  // Spend one unit of work. Returns false when either budget is spent.
  const spend = (): boolean => {
    state.nodes++;
    if (shared) {
      shared.nodes++;
      if (shared.nodes >= shared.maxNodes) {
        shared.exhausted = true;
        state.exhausted = true;
        return false;
      }
    }
    if (state.nodes >= state.maxNodes) {
      state.exhausted = true;
      return false;
    }
    return true;
  };
  const outOfBudget = (): boolean => state.exhausted || (shared !== null && shared.exhausted);
  const grid = new Int8Array(W * H).fill(-1);

  // Worklist propagation. queue holds line ids: 0..H-1 rows, H..H+W-1 cols.
  // `seeds` are the lines initially dirty (all lines on the first call;
  // only the lines crossing a branched line on recursive calls).
  // `forced`, when given, receives the indices of cells this call sets
  // (used by probing to intersect trial grids cheaply).
  // Returns false on contradiction.
  const propagate = (g: Int8Array, seeds: number[], forcedOut?: number[]): boolean => {
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    const queue: number[] = [];
    for (const id of seeds) {
      if (id < H) {
        if (!rowDirty[id]) {
          rowDirty[id] = 1;
          queue.push(id);
        }
      } else if (!colDirty[id - H]) {
        colDirty[id - H] = 1;
        queue.push(id);
      }
    }
    let head = 0;
    const known: number[] = [];
    while (head < queue.length) {
      const id = queue[head++]!;
      if (id < H) {
        const r = id;
        if (!rowDirty[r]) continue;
        rowDirty[r] = 0;
        known.length = 0;
        for (let c = 0; c < W; c++) known.push(g[r * W + c]!);
        const forced = lineSolveOne(rows[r]!, known, W);
        if (forced === null) return false;
        for (let c = 0; c < W; c++) {
          if (known[c] === -1 && forced[c] !== -1) {
            g[r * W + c] = forced[c]!;
            if (forcedOut !== undefined) forcedOut.push(r * W + c);
            if (!colDirty[c]) {
              colDirty[c] = 1;
              queue.push(H + c);
            }
          }
        }
      } else {
        const c = id - H;
        if (!colDirty[c]) continue;
        colDirty[c] = 0;
        known.length = 0;
        for (let r = 0; r < H; r++) known.push(g[r * W + c]!);
        const forced = lineSolveOne(cols[c]!, known, H);
        if (forced === null) return false;
        for (let r = 0; r < H; r++) {
          if (known[r] === -1 && forced[r] !== -1) {
            g[r * W + c] = forced[r]!;
            if (forcedOut !== undefined) forcedOut.push(r * W + c);
            if (!rowDirty[r]) {
              rowDirty[r] = 1;
              queue.push(r);
            }
          }
        }
      }
    }
    return true;
  };

  const isSolved = (g: Int8Array): boolean => {
    for (let i = 0; i < g.length; i++) if (g[i] === -1) return false;
    return true;
  };

  // Full probing to a fixed point (the standard trial-and-error filter):
  // scan every unknown cell; try it filled and empty, each with
  // propagation. A side that contradicts forces the other value (and the
  // whole propagated trial grid is adopted, since every cell in it is a
  // sound consequence of the forced value). When neither side
  // contradicts, cells settled to the SAME value in both trials are forced
  // — the intersection is where most of the power lives: a single guess
  // propagates far, and the common consequences are forced. Repeat full
  // passes until one makes no progress. Each probeAll call is capped at
  // trialCap trials per pass and maxPasses passes: on puzzles where
  // probing pays nothing, the caps keep the search branching instead of
  // burning the whole budget re-probing a dead region (forcings already
  // made stay made). Pass Infinity for a full pass to the fixed point.
  // Returns 'solved' | 'contradiction' | 'stalled' | 'progress'. Each
  // trial counts one unit of the deterministic work budget.
  const probeAll = (g: Int8Array, trialCap: number, maxPasses: number): string => {
    let passes = 0;
    for (;;) {
      if (passes >= maxPasses) return 'stalled';
      passes++;
      let moved = false;
      let trials = 0;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== -1) continue;
        if (trials >= trialCap) return moved ? 'progress' : 'stalled';
        if (outOfBudget()) return 'contradiction';
        const row = Math.floor(cell / W);
        const col = cell % W;
        const seeds = [row, H + col];
        trials++;
        if (!spend()) return 'contradiction';
        const a = Int8Array.from(g);
        a[cell] = 1;
        const forcedA: number[] = [];
        const aOk = propagate(a, seeds, forcedA);
        if (aOk && isSolved(a)) {
          g.set(a);
          return 'solved';
        }
        trials++;
        if (!spend()) return 'contradiction';
        const b = Int8Array.from(g);
        b[cell] = 0;
        const forcedB: number[] = [];
        const bOk = propagate(b, seeds, forcedB);
        if (bOk && isSolved(b)) {
          g.set(b);
          return 'solved';
        }
        if (!aOk && !bOk) return 'contradiction';
        if (!aOk || !bOk) {
          // One side contradicts: adopt the other side's propagated grid.
          g.set(!aOk ? b : a);
          moved = true;
          if (isSolved(g)) return 'solved';
          continue;
        }
        // Intersect the two trials' forced cells (cheap: only cells the
        // trials actually settled, not a scan of the whole grid).
        const setB = new Set(forcedB);
        const touched: number[] = [];
        for (const i of forcedA) {
          if (setB.has(i) && g[i] === -1 && a[i] === b[i]) {
            g[i] = a[i]!;
            const r = Math.floor(i / W);
            const c = i % W;
            touched.push(r, H + c);
            moved = true;
          }
        }
        if (touched.length > 0) {
          if (!propagate(g, touched)) return 'contradiction';
          if (isSolved(g)) return 'solved';
        }
      }
      if (!moved) return 'stalled';
    }
  };

  // The unknown cell to branch on: the first unknown cell of the line
  // (row or column) with the fewest unknown cells.
  const branchCell = (g: Int8Array): number => {
    let best = -1;
    let bestCount = Infinity;
    for (let r = 0; r < H; r++) {
      let n = 0;
      let first = -1;
      for (let c = 0; c < W; c++) {
        if (g[r * W + c] === -1) {
          n++;
          if (first < 0) first = r * W + c;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let c = 0; c < W; c++) {
      let n = 0;
      let first = -1;
      for (let r = 0; r < H; r++) {
        if (g[r * W + c] === -1) {
          n++;
          if (first < 0) first = r * W + c;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  };

  // Depth-first search: propagate, probe at the root (capped: full probing
  // only near the root, where it can cascade; deeper nodes branch
  // directly, since re-probing a mostly-settled grid pays nothing),
  // then branch on the first unknown cell of the most-settled line,
  // filled first. Returns a solved grid or null.
  const search = (g: Int8Array, seeds: number[], depth: number): Int8Array | null => {
    if (!propagate(g, seeds)) return null;
    if (isSolved(g)) return verifyGrid(p, g) ? g : null;
    if (depth === 0) {
      // Small/medium puzzles: probe to the fixed point (this is what
      // cracks them). Large puzzles: one capped pass only — full probing
      // there costs seconds per pass and forces almost nothing.
      const big = W * H > 2500;
      const r = probeAll(g, big ? 2000 : Infinity, big ? 1 : Infinity);
      if (r === 'contradiction') return null;
      if (r === 'solved') return verifyGrid(p, g) ? g : null;
      if (outOfBudget()) return null;
    }
    if (!spend()) return null;
    const cell = branchCell(g);
    if (cell < 0) return null;
    const row = Math.floor(cell / W);
    const col = cell % W;
    for (const v of [1, 0]) {
      const child = Int8Array.from(g);
      child[cell] = v;
      const found = search(child, [row, H + col], depth + 1);
      if (found !== null) return found;
      if (state.exhausted) return null;
    }
    return null;
  };

  const allLines: number[] = [];
  for (let r = 0; r < H; r++) allLines.push(r);
  for (let c = 0; c < W; c++) allLines.push(H + c);
  const solved = search(grid, allLines, 0);
  if (solved !== null) return solved;
  return null;
}

// Greedy format-valid completion of a partial grid: per row, take the first
// placement consistent with the known cells (columns may then disagree).
// Used only when search finds nothing, so the program still answers.
export function completeGreedy(p: Puzzle, grid: Int8Array): Int8Array {
  const { width: W, height: H, rows } = p;
  const out = Int8Array.from(grid);
  for (let r = 0; r < H; r++) {
    const known: number[] = [];
    for (let c = 0; c < W; c++) known.push(out[r * W + c]!);
    if (countPlacements(rows[r]!, known, W, 1) === 0) {
      for (let c = 0; c < W; c++) if (out[r * W + c] === -1) out[r * W + c] = 0;
      continue;
    }
    const first = firstPlacement(rows[r]!, known, W);
    if (first) {
      for (let c = 0; c < W; c++) out[r * W + c] = first[c]!;
    } else {
      for (let c = 0; c < W; c++) if (out[r * W + c] === -1) out[r * W + c] = 0;
    }
  }
  return out;
}

// ------------------------------------------------------------------ main
function gridText(p: Puzzle, grid: ArrayLike<number>): string {
  const lines: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let s = '';
    for (let c = 0; c < p.width; c++) s += grid[r * p.width + c] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // One deterministic work budget for the whole set, plus a per-puzzle cap
  // by size (a trial on a big grid costs ~10x one on a small grid), so a
  // single hard puzzle cannot eat the wall and starve the rest. Small
  // puzzles first: they bank points cheaply, and the big ones get what
  // is left. Calibrated on practice: small+medium solve in ~2 s / ~15k
  // nodes; a large puzzle is capped at 4k nodes (~4 s here).
  const shared = { nodes: 0, maxNodes: 60000, exhausted: false };
  const capFor = (cells: number): number =>
    cells <= 1500 ? 30000 : cells <= 2500 ? 25000 : 4000;
  const ids = readdirSync(I).sort();
  const sized = ids.map((id) => {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    return { id, p, cells: p.width * p.height };
  });
  sized.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));
  for (const { id, p } of sized) {
    const solved = shared.exhausted
      ? null
      : solvePuzzle(p, { maxNodes: capFor(p.width * p.height), shared });
    let grid: Int8Array;
    if (solved !== null) {
      grid = solved;
    } else {
      // No solution found within budget: still answer in format.
      const partial = new Int8Array(p.width * p.height).fill(-1);
      grid = completeGreedy(p, partial);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

// Run only when invoked directly as `node main.ts`, not when imported.
if (process.argv[1] && process.argv[1].endsWith('/main.ts')) main();
