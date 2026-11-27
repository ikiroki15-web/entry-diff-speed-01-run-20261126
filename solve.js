// A fast drop-in for makefun-diff 1.0.0: run(input) returns make.fun's own patch of
// input { old, new } as one JSON string, byte for byte what the reference returns.
//
// The rule (RULES.txt, and the reference's header): a text is cut after every "\n"
// (a "\r" is part of its line); a last line with no "\n" is a line too. The common
// prefix of lines is kept, then the common suffix of what is left; between them
// Myers's greedy search from the first lines, keeping on each diagonal the path
// reaching furthest into the old text, the deletion winning when a deletion and an
// insertion reach the same point, never moving past either text's end, pruning no
// edge diagonal, following every run of equal lines as far as it goes; the first
// path to reach both ends is the script. The patch is one header line, then hunks
// with up to 3 kept lines of context around each change run, runs at most 6 kept
// lines apart sharing a hunk, deletions listed before insertions, and a line that
// ends its text with no newline written with one and followed by a line "%".
//
// Speed: lines are hashed once to small integers (one shared map per case, the
// newline-or-its-absence folded into the id as a low bit), so the search compares
// integers in typed arrays. The search keeps the furthest old-line count reached
// on each diagonal in one flat trace buffer, reused across calls, indexed by the
// compact j = (k + d) / 2, so a level's two predecessors are the neighbouring
// entries of the previous level; guard slots holding NONE flank each level, so a
// read past either end needs no test, and nothing is allocated in the hot loop.
// The whole trace is kept so the script is recovered afterwards by walking back
// down the levels with the very same tie-break, which reproduces exactly the
// path the forward search found first. Only the diagonal k = N - M can reach
// both ends, so the end is tested on that diagonal alone.

/** The patch's first word. */
const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** Run kinds: kept, deleted, inserted. */
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** No path reached a diagonal: larger than any count the search can hold. */
const NONE = 1000000000;

/**
 * Both texts' lines as integer ids. The two texts share one map, so the same
 * line gets the same id in each; a line's id is twice its part's base id plus
 * one when the line ends in "\n", so "abc\n" and a bare last line "abc" differ.
 * Returns the ids, the split parts (for writing lines back out), and the count.
 */
function lineIds(text, state) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const n = parts[last] === '' ? last : parts.length;
  const ids = new Int32Array(n);
  const map = state.map;
  let next = state.next;
  for (let i = 0; i < n; i++) {
    const part = parts[i];
    let base = map.get(part);
    if (base === undefined) {
      base = next;
      next += 2;
      map.set(part, base);
    }
    ids[i] = base + (i < last ? 1 : 0);
  }
  state.next = next;
  return { ids, parts, n };
}

/**
 * The trace, one flat buffer reused across calls: level d holds d + 1 furthest
 * counts at base(d) + 1 + j, j = (k + d) / 2, flanked by guard slots holding
 * NONE, so a read past either end of the previous level (the j = 0 deletion's
 * source, the j = d insertion's) reads NONE with no test. base(d) is the sum
 * of the earlier levels' strides, d + 3 each: d * (d - 1) / 2 + 3 * d.
 */
let traceBuf = new Int32Array(1 << 20);
function traceBase(d) {
  return ((d * (d - 1)) >> 1) + 3 * d;
}
function traceEnsure(d) {
  const need = traceBase(d) + d + 3;
  if (need <= traceBuf.length) return;
  let size = traceBuf.length;
  while (size < need) size *= 2;
  const next = new Int32Array(size);
  next.set(traceBuf);
  traceBuf = next;
}

/**
 * The edit script of A into B as runs [kind, count]: the forward greedy
 * search, then the walk back down its trace with the same tie-break.
 */
function editRuns(A, B) {
  const N = A.length;
  const M = B.length;
  const kEnd = N - M;

  // d = 0: the snake from the first lines.
  let x = 0;
  while (x < N && x < M && A[x] === B[x]) x++;
  traceEnsure(0);
  traceBuf[0] = NONE;
  traceBuf[1] = x;
  traceBuf[2] = NONE;
  let D = x >= N && x >= M ? 0 : -1;

  for (let d = 1; D < 0 && d <= N + M; d++) {
    traceEnsure(d);
    const p = traceBase(d - 1) + 1;
    const c = traceBase(d) + 1;
    traceBuf[c - 1] = NONE;
    traceBuf[c + d + 1] = NONE;
    for (let j = 0; j <= d; j++) {
      const k = (j << 1) - d;
      const delX = traceBuf[p + j - 1];
      const insX = traceBuf[p + j];
      // The count after the step, or -1 when the step cannot be taken (NONE
      // fails both tests: NONE >= N, and NONE - k > M). The deletion wins
      // the tie: delX + 1 >= insX is delX >= insX - 1.
      const delVal = delX < N ? delX + 1 : -1;
      const insVal = insX - k <= M ? insX : -1;
      let nx = delVal >= insVal ? delVal : insVal;
      if (nx < 0) {
        traceBuf[c + j] = NONE;
        continue;
      }
      let y = nx - k;
      while (nx < N && y < M && A[nx] === B[y]) {
        nx++;
        y++;
      }
      traceBuf[c + j] = nx;
    }
    // Only diagonal kEnd can hold both ends (x = N, y = N - kEnd = M).
    if (((d + kEnd) & 1) === 0) {
      const jEnd = (kEnd + d) >> 1;
      if (jEnd >= 0 && jEnd <= d && traceBuf[c + jEnd] === N) D = d;
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk back down: at each level, the step into this diagonal and the snake
  // after it, decided by the same rule the forward search used.
  const kinds = new Int8Array(D + 1);
  const snakes = new Int32Array(D + 1);
  snakes[0] = traceBuf[1];
  let k = kEnd;
  let xEnd = N;
  for (let d = D; d >= 1; d--) {
    const p = traceBase(d - 1) + 1;
    const j = (k + d) >> 1;
    const delX = traceBuf[p + j - 1];
    const insX = traceBuf[p + j];
    const canDel = delX < N;
    const canIns = insX - k <= M;
    let xEdit;
    let xPrev;
    if (canDel && (!canIns || delX >= insX - 1)) {
      kinds[d] = DELETE;
      xEdit = delX + 1;
      xPrev = delX;
      k -= 1;
    } else if (canIns) {
      kinds[d] = INSERT;
      xEdit = insX;
      xPrev = insX;
      k += 1;
    } else {
      throw new Error('makefun-diff: the search ended without reaching both ends');
    }
    snakes[d] = xEnd - xEdit;
    xEnd = xPrev;
  }

  // Forward again: the d = 0 snake, then each level's one-line edit and snake.
  const runs = [];
  if (snakes[0] > 0) runs.push([KEEP, snakes[0]]);
  for (let d = 1; d <= D; d++) {
    const kind = kinds[d];
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1]++;
    else runs.push([kind, 1]);
    if (snakes[d] > 0) runs.push([KEEP, snakes[d]]);
  }
  return runs;
}

/** One patch line: op, the line, a newline, and "%" on a line of its own when the line had none. */
function emit(out, op, parts, last, i) {
  if (i < last) out.push(op, parts[i], '\n');
  else out.push(op, parts[i], '\n%\n');
}

/** make.fun's own patch of input.old into input.new (the header's rule). */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const state = { map: new Map(), next: 0 };
  const a = lineIds(input.old, state);
  const b = lineIds(input.new, state);
  const n = a.n;
  const m = b.n;
  const A = a.ids;
  const B = b.ids;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  runs.push(...editRuns(A.subarray(prefix, n - suffix), B.subarray(prefix, m - suffix)));
  if (suffix > 0) runs.push([KEEP, suffix]);

  // The change runs: each a stretch of deletions and insertions between two kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < runs.length; r++) {
    const kind = runs[r][0];
    const count = runs[r][1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const oldLast = a.parts.length - 1;
  const newLast = b.parts.length - 1;
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) emit(out, '=', a.parts, oldLast, at);
      for (let i = 0; i < c.dels; i++) emit(out, '-', a.parts, oldLast, c.o + i);
      for (let i = 0; i < c.ins; i++) emit(out, '+', b.parts, newLast, c.p + i);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) emit(out, '=', a.parts, oldLast, at);
  }
  return out.join('');
}
