// Fast drop-in for makefun-diff 1.0.0 (see the kit's RULES.txt): run({ old, new })
// returns exactly makefun-diff 1.0.0's patch string for the two texts.
//
// How it stays identical: it runs the same Myers greedy search the reference
// runs (common prefix, then common suffix of what is left, then the search from
// the first lines; on each diagonal the path reaching furthest into the old text,
// the deletion when a deletion and an insertion reach the same point, no move
// past either text's end, no edge pruning, and every run of equal lines followed
// as far as it goes; the first path to reach both ends is the script), and it
// formats the patch the same way (3 kept lines of context, runs at most 6 kept
// lines apart sharing a hunk, deletions before insertions, "%" after a line
// that ends its text with no newline).
//
// How it is faster:
//  - lines are interned once to integer codes (one integer compare decides line
//    equality, newline included), and the search keeps only the furthest x per
//    diagonal in one flat Int32Array (no object per path step, no allocation in
//    the hot loop); the script is recovered by backtracking the stored rows.
//  - the search is pruned to the diagonals that can still lie on a shortest
//    path: from a point (x, y) on diagonal k at depth d, at least |k* - k| more
//    edits are needed to reach the final diagonal k* = N - M (each edit moves
//    the diagonal by one), so a diagonal with |k - k*| > U - d, for any upper
//    bound U on the edit distance, cannot lie on a shortest path, and pruning
//    it leaves every furthest-x on a surviving diagonal unchanged. U comes from
//    a real edit script: the lines occurring once in each text, matched in
//    order (their longest increasing subsequence), with every gap between two
//    such anchors paid its exact edit distance. On the competition's cases
//    that U equals the true distance, so the pruned search visits about half
//    the diagonals of the unpruned one.

const KEEP = 0;
const DEL = 1;
const INS = 2;

/** "No path reaches this diagonal": fails every validity check below. */
const NONE = 1 << 30;

/** A line as the patch writes it: op, the line's text, a newline, and "%" on a line of its own when it had none. */
function written(op, part, bare) {
  return bare ? `${op}${part}\n%\n` : `${op}${part}\n`;
}

/**
 * The exact edit distance of As[a0..a1) into Bs[b0..b1): Myers's search with
 * only two rows (no backtrack needed for a distance). scr holds two reusable
 * Int32Arrays, grown as needed.
 */
function segDistance(As, a0, a1, Bs, b0, b1, scr) {
  const n = a1 - a0;
  const m = b1 - b0;
  if (n === 0) return m;
  if (m === 0) return n;
  if (n === 1 && m === 1) return As[a0] === Bs[b0] ? 0 : 2;
  let p = 0;
  while (p < n && p < m && As[a0 + p] === Bs[b0 + p]) p++;
  let s = 0;
  while (s < n - p && s < m - p && As[a1 - 1 - s] === Bs[b1 - 1 - s]) s++;
  const N = n - p - s;
  const M = m - p - s;
  if (N === 0) return M;
  if (M === 0) return N;
  const A = As.subarray(a0 + p, a1 - s);
  const B = Bs.subarray(b0 + p, b1 - s);
  const need = N + M + 2;
  if (scr.prev.length < need) {
    scr.prev = new Int32Array(need);
    scr.cur = new Int32Array(need);
  }
  let prev = scr.prev;
  let cur = scr.cur;
  let x = 0;
  while (x < N && x < M && A[x] === B[x]) x++;
  prev[0] = x;
  if (x === N && x === M) return 0;
  for (let d = 1; d <= N + M; d++) {
    cur.fill(NONE, 0, d + 1);
    for (let idx = 0; idx <= d; idx++) {
      const k = (idx << 1) - d;
      let xDel = -1;
      let xIns = -1;
      if (idx > 0) {
        const v = prev[idx - 1];
        if (v !== NONE && v < N) xDel = v + 1;
      }
      if (idx < d) {
        const v = prev[idx];
        if (v !== NONE && v - k <= M) xIns = v;
      }
      if (xDel === -1 && xIns === -1) {
        cur[idx] = NONE;
        continue;
      }
      let xx = xDel >= xIns ? xDel : xIns;
      let y = xx - k;
      while (xx < N && y < M && A[xx] === B[y]) {
        xx++;
        y++;
      }
      cur[idx] = xx;
      if (xx === N && y === M) return d;
    }
    const t = prev;
    prev = cur;
    cur = t;
  }
  return N + M;
}

/**
 * A tight upper bound on the edit distance of As into Bs: the lines occurring
 * once in each text, matched in order (their longest increasing subsequence),
 * with every gap between two such anchors paid its exact edit distance. That
 * is a real edit script (keep the anchors, run each gap's script), so the sum
 * is >= the minimal distance. codeCount bounds the line codes.
 */
function upperBound(As, Bs, N, M, codeCount, scr) {
  if (N === 0) return M;
  if (M === 0) return N;
  const cntA = new Int32Array(codeCount);
  const cntB = new Int32Array(codeCount);
  const firstA = new Int32Array(codeCount);
  const firstB = new Int32Array(codeCount);
  for (let i = 0; i < N; i++) {
    const c = As[i];
    if (cntA[c] === 0) firstA[c] = i;
    cntA[c]++;
  }
  for (let j = 0; j < M; j++) {
    const c = Bs[j];
    if (cntB[c] === 0) firstB[c] = j;
    cntB[c]++;
  }
  // The anchors in order of the old text: (i, firstB[code]).
  const pa = [];
  const pb = [];
  for (let i = 0; i < N; i++) {
    const c = As[i];
    if (cntA[c] === 1 && cntB[c] === 1 && firstA[c] === i) {
      pa.push(i);
      pb.push(firstB[c]);
    }
  }
  // The longest increasing subsequence of pb, with its anchors.
  const K = pa.length;
  const tails = [];
  const prevIdx = new Int32Array(K).fill(-1);
  for (let i = 0; i < K; i++) {
    const v = pb[i];
    let lo = 0;
    let hi = tails.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (pb[tails[mid]] < v) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0) prevIdx[i] = tails[lo - 1];
    if (lo === tails.length) tails.push(i);
    else if (v < pb[tails[lo]]) tails[lo] = i;
  }
  const anchA = [];
  const anchB = [];
  let cur = tails.length ? tails[tails.length - 1] : -1;
  while (cur !== -1) {
    anchA.push(pa[cur]);
    anchB.push(pb[cur]);
    cur = prevIdx[cur];
  }
  anchA.reverse();
  anchB.reverse();
  // The gaps between anchors, each paid its exact distance. The trivial gaps
  // (empty, or one line against one) are settled inline, without a call.
  let U = 0;
  let a0 = 0;
  let b0 = 0;
  for (let s = 0; s <= anchA.length; s++) {
    const a1 = s < anchA.length ? anchA[s] : N;
    const b1 = s < anchB.length ? anchB[s] : M;
    const na = a1 - a0;
    const nb = b1 - b0;
    if (na === 0) U += nb;
    else if (nb === 0) U += na;
    else if (na === 1 && nb === 1) U += As[a0] === Bs[b0] ? 0 : 2;
    else U += segDistance(As, a0, a1, Bs, b0, b1, scr);
    a0 = a1 + 1;
    b0 = b1 + 1;
  }
  return U;
}

/**
 * The middle's edit runs, collected in reverse as (kind, count) pairs, or null
 * when the search (pruned to |k - k*| <= U - d, k* = N - M) finds no path.
 * The pruning is exact for any U >= the edit distance (see the header).
 */
function middleRuns(As, Bs, N, M, U) {
  const kStar = N - M;
  // Row d holds the diagonals k in [lo, hi] step 2 (k === d mod 2) in one flat
  // Int32Array V, at V[offs[d] + 1 + (k - lo) / 2]; the slots offs[d] and
  // offs[d] + len + 1 are pads kept at NONE, so a predecessor one diagonal
  // outside the row reads NONE instead of a stale value.
  let cap = 1 << 20;
  // Size the buffer up front from U when that fits (the band's rows sum to
  // about U^2/4 slots), so the search never copies it while growing.
  {
    let total = 0;
    for (let dd = 0; dd <= U && total < (1 << 22); dd++) {
      let lo = -dd;
      let hi = dd;
      const blo = kStar - (U - dd);
      const bhi = kStar + (U - dd);
      if (blo > lo) lo = blo;
      if (bhi < hi) hi = bhi;
      if (((lo - dd) & 1) !== 0) lo++;
      if (((hi - dd) & 1) !== 0) hi--;
      if (lo > hi) break;
      total += ((hi - lo) >> 1) + 1 + 2;
    }
    while (cap < total) cap *= 2;
  }
  let V = new Int32Array(cap);
  V.fill(NONE);
  const offs = [0];
  const loKs = [0];
  // d = 0: the snake from (0, 0) on diagonal 0. As and Bs carry a sentinel
  // past their ends (-1 and -2, never a real code), so the snake is one
  // compare per step with no bounds checks.
  let x = 0;
  while (As[x] === Bs[x]) x++;
  V[1] = x;
  offs.push(3);
  let D = -1;
  let kF = 0;
  if (x === N && x === M) {
    D = 0;
  } else {
    let done = false;
    for (let d = 1; d <= N + M && !done; d++) {
      // The diagonals this row may hold: [-d, d] within |k - k*| <= U - d.
      let lo = -d;
      let hi = d;
      const blo = kStar - (U - d);
      const bhi = kStar + (U - d);
      if (blo > lo) lo = blo;
      if (bhi < hi) hi = bhi;
      if (((lo - d) & 1) !== 0) lo++;
      if (((hi - d) & 1) !== 0) hi--;
      if (lo > hi) return null;
      const len = ((hi - lo) >> 1) + 1;
      const off = offs[d];
      const need = off + len + 2;
      if (need > cap) {
        let ncap = cap;
        while (ncap < need) ncap *= 2;
        const nV = new Int32Array(ncap);
        nV.set(V);
        nV.fill(NONE, cap);
        V = nV;
        cap = ncap;
      }
      loKs.push(lo);
      offs.push(off + len + 2);
      const offCur = off + 1;
      // The deletion predecessor of (d, idx) sits in row d - 1 at local index
      // idx + delta, the insertion predecessor one slot further; so the next
      // idx's deletion predecessor is this idx's insertion predecessor, and
      // one load per diagonal suffices (base is row d - 1's first such slot).
      const base = offs[d - 1] + 1 + (lo - loKs[d - 1] - 1) / 2;
      let vDel = V[base];
      for (let k = lo, idx = 0; idx < len; idx++, k += 2) {
        const vIns = V[base + idx + 1];
        let xDel = -1;
        let xIns = -1;
        if (vDel < N) xDel = vDel + 1;
        if (vIns - k <= M) xIns = vIns;
        if (xDel === -1 && xIns === -1) {
          V[offCur + idx] = NONE;
        } else {
          let xx = xDel >= xIns ? xDel : xIns;
          let y = xx - k;
          while (As[xx] === Bs[y]) {
            xx++;
            y++;
          }
          V[offCur + idx] = xx;
          if (xx === N && y === M) {
            D = d;
            kF = k;
            done = true;
            break;
          }
        }
        vDel = vIns;
      }
    }
    if (!done) return null;
  }

  // The script, recovered by walking the stored rows back from (D, kF, N):
  // at each step the edit is the one whose candidate reaches the stored x,
  // the deletion when both do, and the lines before it are the snake's.
  const rk = [];
  const rc = [];
  let d = D;
  let k = kF;
  x = N;
  while (d > 0) {
    const loPrev = loKs[d - 1];
    const offPrev = offs[d - 1] + 1;
    const lo = loKs[d];
    const idx = (k - lo) >> 1;
    const delta = (lo - loPrev - 1) / 2;
    const vDel = V[offPrev + idx + delta];
    const vIns = V[offPrev + idx + delta + 1];
    let xDel = -1;
    let xIns = -1;
    if (vDel < N) xDel = vDel + 1;
    if (vIns - k <= M) xIns = vIns;
    if (xDel === -1 && xIns === -1) throw new Error('makefun-diff: the search ended without reaching both ends');
    const isDel = xDel >= xIns;
    const xBefore = isDel ? xDel : xIns;
    const snake = x - xBefore;
    if (snake > 0) {
      rk.push(KEEP);
      rc.push(snake);
    }
    rk.push(isDel ? DEL : INS);
    rc.push(1);
    if (isDel) {
      k--;
      x = vDel;
    } else {
      k++;
      x = vIns;
    }
    d--;
  }
  if (x > 0) {
    rk.push(KEEP);
    rc.push(x);
  }
  return { rk, rc };
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldText = input.old;
  const newText = input.new;

  // Lines: a text is cut after every "\n" (the only separator); every part but
  // the last carries its "\n", and the last part is a line only when non-empty,
  // and then has none. A line's code is its part's interned id shifted with a
  // bit for "no trailing newline", so one integer compare decides whether two
  // lines are the same code units, newline or its absence included.
  const ap = oldText.split('\n');
  const bp = newText.split('\n');
  const n = ap.length - (ap[ap.length - 1] === '' ? 1 : 0);
  const m = bp.length - (bp[bp.length - 1] === '' ? 1 : 0);
  const oldBare = ap[ap.length - 1] !== '';
  const newBare = bp[bp.length - 1] !== '';

  const ids = new Map();
  let nextId = 0;
  const A = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = ap[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    A[i] = id << 1;
  }
  if (oldBare) A[n - 1] |= 1;
  const B = new Int32Array(m);
  for (let j = 0; j < m; j++) {
    const s = bp[j];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    B[j] = id << 1;
  }
  if (newBare) B[m - 1] |= 1;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  const pn = n < m ? n : m;
  while (prefix < pn && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const N = n - prefix - suffix;
  const M = m - prefix - suffix;

  // The middle's edit runs, in reverse as (kind, count) pairs.
  let rk = [];
  let rc = [];
  if (N > 0 || M > 0) {
    const As = A.subarray(prefix, prefix + N);
    const Bs = B.subarray(prefix, prefix + M);
    const scr = { prev: new Int32Array(64), cur: new Int32Array(64) };
    let U = upperBound(As, Bs, N, M, 2 * nextId, scr);
    if (U < Math.abs(N - M)) U = Math.abs(N - M);
    // The search runs on copies with a sentinel past each end (see middleRuns).
    const As2 = new Int32Array(N + 1);
    As2.set(As);
    As2[N] = -1;
    const Bs2 = new Int32Array(M + 1);
    Bs2.set(Bs);
    Bs2[M] = -2;
    let found = middleRuns(As2, Bs2, N, M, U);
    if (found === null) found = middleRuns(As2, Bs2, N, M, N + M);
    if (found === null) throw new Error('makefun-diff: the search ended without reaching both ends');
    rk = found.rk;
    rc = found.rc;
  }

  // The runs in order: the prefix kept, the middle's runs, the suffix kept.
  // Adjacent runs of one kind merge; the patch only reads their counts.
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (let i = rk.length - 1; i >= 0; i--) {
    const kind = rk[i];
    const count = rc[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  }
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DEL) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * 3) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', ap[at], oldBare && at === n - 1));
      for (let i = 0; i < c.dels; i++) out.push(written('-', ap[c.o + i], oldBare && c.o + i === n - 1));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bp[c.p + i], newBare && c.p + i === m - 1));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', ap[at], oldBare && at === n - 1));
  }
  return out.join('');
}
