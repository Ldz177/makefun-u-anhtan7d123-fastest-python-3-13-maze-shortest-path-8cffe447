"""Fastest maze shortest-path solver (pure Python 3.13, standard library only).

Reads the single file /input/<id>.in holding one or more mazes separated by
exactly one empty line, and writes one answer per maze to /output/<id>.out:
the number of moves in a shortest 4-directional path from S to E, or -1.

Four search engines are combined per maze:

* Segment graph: when sampled rows (or columns) average only a couple of
  open runs each -- serpentine corridors, a wall line, an enclosed exit --
  each maximal horizontal run of open cells is a node.  A state is a run
  plus the column at which it was entered; moving to a run in the row
  above or below costs the horizontal travel to the overlap interval of
  the two runs (clamped to that interval, which is always optimal for a
  given entry column) plus one step down/up.  A* over these states is
  exact and tiny when runs are few.  The maze is transposed first when
  columns have fewer runs than rows.
* Bitset BFS: the whole grid is one Python integer (one bit per cell, the
  newline byte of each row acting as a wall column).  One BFS level is a
  handful of big-integer shifts/ORs, which run in C.  This wins when the
  path is not much longer than the Manhattan distance.  It is abandoned
  (falling back to the searches below) if the frontier stays very narrow
  early on -- the signature of a long corridor -- or if it runs far past
  the Manhattan distance with a narrow frontier.
* Room graph: when every cell of one parity class (say all even-row,
  even-column cells) is a wall, as in a perfect or looped maze built on
  a room lattice, open cells split into rooms and the passages between
  them, and the search runs over rooms only (two moves per room step),
  with each room's open passages packed into a bitmask.
* Cell BFS over a flat grid padded with a wall row top and bottom
  (the newline bytes pad the sides, so no bounds checks are needed).
  The grid starts as a bytearray, which is cheap to build if the search
  turns out to explore only a small region, and is converted to a list
  once a few thousand cells have been explored, because list indexing
  is faster in the inner loop.  It starts as a plain level-by-level
  search from S; if the frontier grows wide and the search has already
  gone past half the Manhattan distance, a reverse search from E is
  started and the smaller frontier is expanded each level.  The first
  edge joining the two searches gives the optimum: when a cell of one
  frontier touches a cell claimed by the other side, that other cell is
  necessarily on the other frontier, so the two frontier distances plus
  one is the shortest path length.

Engine choice uses wall density, the Manhattan distance, sampled run
counts, and (for denser mazes) how close the maze is to a room lattice:
a looped maze has most of one parity class walled, a random-walls maze
of the same density does not, and bitset BFS wins on the former but not
the latter.
"""

from os import listdir

# '.' 'S' 'E' -> 0 (open), everything else ('#', '\n') -> 1 (wall)
_TAB_CELL = bytes(0 if i in (46, 83, 69) else 1 for i in range(256))
# '.' 'S' 'E' -> '1', everything else -> '0', for int(..., 2)
_TAB_BIT = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))
# '.' 'S' 'E' -> 1, '#' -> 0, '\n' -> 2 (row separator)
_TAB_SEG = bytes(1 if i in (46, 83, 69) else (2 if i == 10 else 0)
                 for i in range(256))
# Room bitmask tables: wall room -> 64; passage bits left=4, up=8, down=2
_TAB_WALL64 = bytes(0 if i in (46, 83, 69) else 64 for i in range(256))
_TAB_L4 = bytes(4 if i == 1 else 0 for i in range(256))
_TAB_U8 = bytes(8 if i == 1 else 0 for i in range(256))
_TAB_D2 = bytes(2 if i == 1 else 0 for i in range(256))


def _bit(b, W, s, e, budget, dm):
    """Bitset BFS from S.  Returns the answer, -1 if unreachable, or None
    if abandoned (narrow frontier / over budget) so the caller can fall
    back to another search."""
    N = len(b)
    # Orient the bit order so E's bit index is the smaller one; the
    # per-level test `f & ebit` then scans fewer machine words.
    if e <= N - 1 - e:
        t = b.translate(_TAB_BIT)[::-1]
        spos, epos = s, e
    else:
        t = b.translate(_TAB_BIT)
        spos, epos = N - 1 - s, N - 1 - e
    unvis = int(t, 2)          # one bit per byte of b; newline bits are 0
    f = 1 << spos
    ebit = 1 << epos
    unvis ^= f
    d = 0
    # The answer has the same parity as the Manhattan distance (the grid
    # is bipartite), so E can only be reached on those levels, and not
    # before level dm; only test for it then.
    check_d = dm
    while f:
        f = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & unvis
        d += 1
        if d >= check_d:
            if f & ebit:
                return d
            check_d += 2
        unvis ^= f
        if (d == 64 and f.bit_count() <= 6) or \
                ((d == 128 or d == 256) and d < dm and f.bit_count() <= 10):
            return None         # long corridor: another search is faster
        if d >= budget:
            if f.bit_count() > 24:
                budget += dm // 2 + 64   # wide frontier: keep going
            else:
                return None
    return -1


def _cell(b, W, s, e, dm):
    """Level BFS on a flat grid; reverse search joins if worthwhile."""
    g = bytearray(b'\x01' * W)
    g += b.translate(_TAB_CELL)
    g += b'\x01' * W
    s += W
    e += W
    g[s] = 2
    fa = [s]
    da = 0
    trigger = dm // 2
    explored = 1
    listed = False
    while fa:
        nf = []
        ap = nf.append
        for p in fa:
            n = p - 1
            if not g[n]:
                g[n] = 2
                ap(n)
            n = p + 1
            if not g[n]:
                g[n] = 2
                ap(n)
            n = p - W
            if not g[n]:
                g[n] = 2
                ap(n)
            n = p + W
            if not g[n]:
                g[n] = 2
                ap(n)
        da += 1
        if g[e] == 2:
            return da
        fa = nf
        explored += len(fa)
        if not listed and explored > 4000:
            g = list(g)
            listed = True
        if da > trigger and len(fa) > 20:
            break
    else:
        return -1
    if not fa:
        return -1
    # Bidirectional phase: expand the smaller frontier, one level at a
    # time.  Markers: 2 = claimed from S, 3 = claimed from E, 1 = wall.
    g[e] = 3
    fb = [e]
    db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            nf = []
            ap = nf.append
            for p in fa:
                n = p - 1
                v = g[n]
                if v == 0:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = p + 1
                v = g[n]
                if v == 0:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = p - W
                v = g[n]
                if v == 0:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = p + W
                v = g[n]
                if v == 0:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
            fa = nf
            da += 1
        else:
            nf = []
            ap = nf.append
            for p in fb:
                n = p - 1
                v = g[n]
                if v == 0:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = p + 1
                v = g[n]
                if v == 0:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = p - W
                v = g[n]
                if v == 0:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = p + W
                v = g[n]
                if v == 0:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
            fb = nf
            db += 1
        explored += len(nf)
        if not listed and explored > 4000:
            g = list(g)
            listed = True
    return -1


def _seg(b):
    """A* over horizontal open runs.  Returns the answer, or None if the
    run/state count turns out too large for this engine to pay off."""
    from heapq import heappop, heappush
    nl = b.find(b'\n')
    W = nl + 1
    C = nl
    R = (len(b) + 1) // W
    s = b.find(b'S')
    e = b.find(b'E')
    sr, sc = divmod(s, W)
    er, ec = divmod(e, W)
    rows01 = b.translate(_TAB_SEG).split(b'\x02')
    overlaps = []        # per run: list of (other run, overlap lo, hi)
    run_row = []
    all_rows = []
    row_ids = []
    max_runs = 3 * R + 64
    for r, row in enumerate(rows01):
        runs = []
        ids = []
        pos = 0
        while pos < C:
            start = row.find(b'\x01', pos)
            if start < 0:
                break
            end = row.find(b'\x00', start)
            if end < 0:
                end = C
            runs.append((start, end - 1))
            ids.append(len(overlaps))
            overlaps.append([])
            run_row.append(r)
            pos = end + 1
        if len(overlaps) > max_runs:
            return None
        all_rows.append(runs)
        row_ids.append(ids)
    for r in range(R - 1):
        A = all_rows[r]
        B = all_rows[r + 1]
        Ai = row_ids[r]
        Bi = row_ids[r + 1]
        i = j = 0
        la, lb = len(A), len(B)
        while i < la and j < lb:
            a = A[i]
            bb = B[j]
            lo = a[0] if a[0] > bb[0] else bb[0]
            hi = a[1] if a[1] < bb[1] else bb[1]
            if lo <= hi:
                overlaps[Ai[i]].append((Bi[j], lo, hi))
                overlaps[Bi[j]].append((Ai[i], lo, hi))
            if a[1] < bb[1]:
                i += 1
            else:
                j += 1
    srun = erun = -1
    for (c1, c2), rid in zip(all_rows[sr], row_ids[sr]):
        if c1 <= sc <= c2:
            srun = rid
            break
    for (c1, c2), rid in zip(all_rows[er], row_ids[er]):
        if c1 <= ec <= c2:
            erun = rid
            break
    if srun == erun:
        return abs(sc - ec)
    stride = C + 1
    start_key = srun * stride + sc
    dist = {start_key: 0}
    heap = [(abs(sr - er) + abs(sc - ec), 0, start_key)]
    pops = 0
    while heap:
        _f, d, key = heappop(heap)
        if key < 0:
            return d
        if d != dist.get(key):
            continue
        pops += 1
        if pops > 25000:
            return None
        run, col = divmod(key, stride)
        if run == erun:
            cand = d + abs(col - ec)
            heappush(heap, (cand, cand, -1))
        for other, lo, hi in overlaps[run]:
            if col < lo:
                y = lo
                nd = d + (lo - col) + 1
            elif col > hi:
                y = hi
                nd = d + (col - hi) + 1
            else:
                y = col
                nd = d + 1
            k2 = other * stride + y
            if nd < dist.get(k2, 1 << 30):
                dist[k2] = nd
                heappush(heap, (nd + abs(run_row[other] - er) + abs(y - ec),
                                nd, k2))
    return -1


def _transpose(b, W, R, C):
    out = bytearray(b'\n' * (C * (R + 1)))
    stride = R + 1
    for c in range(C):
        out[c * stride:c * stride + R] = b[c::W]
    return bytes(out[:-1])


def _room(b, W, R, C, s, e, dm):
    """BFS over rooms of a room-lattice maze.  Returns the answer, or
    None if the maze is not on a room lattice (one parity class of
    cells not all walls)."""
    par = None
    for r0, c0 in ((1, 1), (0, 0)):
        for r in range(1 - r0, R, 2):
            seg = b[r * W + 1 - c0:r * W + C:2]
            if seg.count(35) != len(seg):
                break
        else:
            par = (r0, c0)
            break
    if par is None:
        return None
    r0, c0 = par
    sr, sc = divmod(s, W)
    er, ec = divmod(e, W)
    room_rows = range(r0, R, 2)
    Rr = len(room_rows)
    Cr = len(range(c0, C, 2))
    if Rr == 0 or Cr == 0:
        return -1
    # h[room] bitmask: 1/2/4/8 = passage open right/down/left/up,
    # 16 = claimed from S, 32 = claimed from E, 64 = wall room.
    h = bytearray(Rr * Cr)
    prev_dp = None
    for i, r in enumerate(room_rows):
        base = r * W
        rp = b[base + c0 + 1:base + C:2].translate(_TAB_SEG)
        if len(rp) < Cr:
            rp = rp + b'\x00' * (Cr - len(rp))
        if i < Rr - 1:
            dp = b[(r + 1) * W + c0:(r + 1) * W + C:2].translate(_TAB_SEG)
            if len(dp) < Cr:
                dp = dp + b'\x00' * (Cr - len(dp))
        else:
            dp = b'\x00' * Cr
        wall = b[base + c0:base + C:2].translate(_TAB_WALL64)
        left = (b'\x00' + rp[:-1]).translate(_TAB_L4) if Cr > 1 else b'\x00'
        up = prev_dp.translate(_TAB_U8) if prev_dp is not None \
            else b'\x00' * Cr
        prev_dp = dp
        val = (int.from_bytes(rp, 'little')
               | int.from_bytes(dp.translate(_TAB_D2), 'little')
               | int.from_bytes(left, 'little')
               | int.from_bytes(up, 'little')
               | int.from_bytes(wall, 'little'))
        h[i * Cr:(i + 1) * Cr] = val.to_bytes(Cr, 'little')
    for i in range(Rr):
        h[i * Cr + Cr - 1] &= ~1     # no room to the right of the last column
    h = list(h)

    def rooms_adjacent(r, c):
        if r % 2 == r0 and c % 2 == c0:
            return [((r - r0) // 2) * Cr + (c - c0) // 2], 0
        res = []
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and nr % 2 == r0 and nc % 2 == c0:
                res.append(((nr - r0) // 2) * Cr + (nc - c0) // 2)
        return res, 1

    srooms, ds0 = rooms_adjacent(sr, sc)
    erooms, de0 = rooms_adjacent(er, ec)
    srooms = [p for p in srooms if not h[p] & 64]
    erooms = [p for p in erooms if not h[p] & 64]
    if not srooms or not erooms:
        return -1
    fa = []
    for p in srooms:
        if not h[p] & 16:
            h[p] |= 16
            fa.append(p)
    da = ds0
    for p in erooms:
        if h[p] & 16:
            return da + de0
    trigger = dm // 2
    while fa:
        nf = []
        ap = nf.append
        for p in fa:
            v = h[p]
            if v & 1:
                n = p + 1
                if not h[n] & 80:
                    h[n] |= 16
                    ap(n)
            if v & 4:
                n = p - 1
                if not h[n] & 80:
                    h[n] |= 16
                    ap(n)
            if v & 2:
                n = p + Cr
                if not h[n] & 80:
                    h[n] |= 16
                    ap(n)
            if v & 8:
                n = p - Cr
                if not h[n] & 80:
                    h[n] |= 16
                    ap(n)
        da += 2
        fa = nf
        for p in erooms:
            if h[p] & 16:
                return da + de0
        if da > trigger and len(fa) > 20:
            break
    else:
        return -1
    if not fa:
        return -1
    fb = []
    for p in erooms:
        if h[p] & 16:
            return da + de0
        h[p] |= 32
        fb.append(p)
    db = de0
    while fa and fb:
        if len(fa) <= len(fb):
            nf = []
            ap = nf.append
            for p in fa:
                v = h[p]
                if v & 1:
                    n = p + 1
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 16
                        ap(n)
                    elif u & 32:
                        return da + db + 2
                if v & 4:
                    n = p - 1
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 16
                        ap(n)
                    elif u & 32:
                        return da + db + 2
                if v & 2:
                    n = p + Cr
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 16
                        ap(n)
                    elif u & 32:
                        return da + db + 2
                if v & 8:
                    n = p - Cr
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 16
                        ap(n)
                    elif u & 32:
                        return da + db + 2
            fa = nf
            da += 2
        else:
            nf = []
            ap = nf.append
            for p in fb:
                v = h[p]
                if v & 1:
                    n = p + 1
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 32
                        ap(n)
                    elif u & 16:
                        return da + db + 2
                if v & 4:
                    n = p - 1
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 32
                        ap(n)
                    elif u & 16:
                        return da + db + 2
                if v & 2:
                    n = p + Cr
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 32
                        ap(n)
                    elif u & 16:
                        return da + db + 2
                if v & 8:
                    n = p - Cr
                    u = h[n]
                    if not u & 112:
                        h[n] = u | 32
                        ap(n)
                    elif u & 16:
                        return da + db + 2
            fb = nf
            db += 2
    return -1


def _sample_runs(b, W, R, C):
    """Average open runs per sampled row and per sampled column."""
    total = 0
    count = 0
    step = max(1, R // 16) | 1   # odd step: sample both row parities
    for r in range(0, R, step):
        t = b[r * W:r * W + C].translate(_TAB_SEG)
        total += t.count(b'\x00\x01') + (t[:1] == b'\x01')
        count += 1
        if count >= 16 or total > 42:
            break       # average over 16 samples cannot reach 2.6 any more
    avg_h = total / count if total <= 42 else 99.0
    total = 0
    count = 0
    step = max(1, C // 16) | 1
    for c in range(0, C, step):
        t = b[c::W].translate(_TAB_SEG)
        total += t.count(b'\x00\x01') + (t[:1] == b'\x01')
        count += 1
        if count >= 16 or total > 42:
            break
    return avg_h, total / count if total <= 42 else 99.0


def _near_parity(b, W, R, C):
    """Largest sampled wall share of the (even, even) and (odd, odd)
    cell classes: near 1 for a room-lattice maze, near the wall density
    for random walls."""
    best = 0.0
    for r0, c0 in ((0, 0), (1, 1)):
        walls = tot = 0
        rows = list(range(r0, R, 2))
        step = max(1, len(rows) // 16)
        for r in rows[::step][:16]:
            seg = b[r * W + c0:r * W + C:2]
            walls += seg.count(35)
            tot += len(seg)
        if tot and walls / tot > best:
            best = walls / tot
    return best


def solve(b):
    """Answer for one maze block (rows joined by '\\n', no trailing '\\n')."""
    nl = b.find(b'\n')
    if nl < 0:
        C = len(b)
        W = C + 1
        R = 1
    else:
        C = nl
        W = nl + 1
        R = (len(b) + 1) // W
    s = b.find(b'S')
    e = b.find(b'E')
    sr, sc = divmod(s, W)
    er, ec = divmod(e, W)
    dm = abs(sr - er) + abs(sc - ec)
    if dm == 1:
        return 1
    walls = b.count(35)
    if walls == 0:
        return dm
    if R == 1 or C == 1:
        lo, hi = (s, e) if s < e else (e, s)
        seg = b[lo:hi:W] if C == 1 else b[lo:hi]
        return -1 if b'#' in seg else dm
    cells = R * C
    if cells >= 15000 and dm >= 40:
        avg_h, avg_v = _sample_runs(b, W, R, C)
        if avg_h <= 2.6:
            r = _seg(b)
            if r is not None:
                return r
        elif avg_v <= 2.6:
            r = _seg(_transpose(b, W, R, C))
            if r is not None:
                return r
    if walls * 25 <= 9 * cells and dm <= 1000:
        if cells >= 100000 and dm >= 400:
            # On a large room-lattice maze the room search beats bitset
            # BFS; the parity check fails fast on other mazes.
            r = _room(b, W, R, C, s, e, dm)
            if r is not None:
                return r
        r = _bit(b, W, s, e, int(1.9 * dm) + 100, dm)
        if r is not None:
            return r
    else:
        if cells >= 8000:
            r = _room(b, W, R, C, s, e, dm)
            if r is not None:
                return r
            if walls * 100 <= 43 * cells and dm <= 1000 \
                    and _near_parity(b, W, R, C) >= 0.80:
                r = _bit(b, W, s, e, int(1.9 * dm) + 100, dm)
                if r is not None:
                    return r
        return _cell(b, W, s, e, dm)
    if cells >= 8000:
        r = _room(b, W, R, C, s, e, dm)
        if r is not None:
            return r
    return _cell(b, W, s, e, dm)


def main():
    name = listdir('/input')[0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    if data.endswith(b'\n'):
        data = data[:-1]
    answers = [str(solve(block)) for block in data.split(b'\n\n')]
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    with open('/output/' + out_name, 'wb') as fh:
        fh.write(('\n'.join(answers) + '\n').encode())


if __name__ == '__main__':
    main()
