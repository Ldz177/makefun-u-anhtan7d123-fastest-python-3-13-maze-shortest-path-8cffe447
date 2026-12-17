"""Fastest maze shortest-path solver (pure Python 3.13, standard library only).

Reads the single file /input/<id>.in holding one or more mazes separated by
exactly one empty line, and writes one answer per maze to /output/<id>.out:
the number of moves in a shortest 4-directional path from S to E, or -1.

Two search engines are combined per maze, chosen by wall density and the
Manhattan distance between S and E:

* Bitset BFS: the whole grid is one Python integer (one bit per cell, the
  newline byte of each row acting as a wall column).  One BFS level is a
  handful of big-integer shifts/ORs, which run in C.  This wins when the
  path is not much longer than the Manhattan distance.  It is abandoned
  (falling back to the cell search) if the frontier stays narrow early on
  -- the signature of a long corridor, where level-by-level widening of
  the whole grid is wasteful -- or if it runs far past the Manhattan
  distance.
* Cell BFS over a flat grid padded with a wall row top and bottom
  (the newline bytes pad the sides, so no bounds checks are needed).
  The grid starts as a bytearray, which is cheap to build if the search
  turns out to explore only a small region, and is converted to a list
  once a few thousand cells have been explored, because list indexing
  is faster in the inner loop.
  It starts as a plain level-by-level search from S; if the frontier
  grows wide and the search has already gone past half the Manhattan
  distance, a reverse search from E is started and the smaller frontier
  is expanded each level.  The first edge joining the two searches gives
  the optimum: when a cell of one frontier touches a cell claimed by the
  other side, that other cell is necessarily on the other frontier, so
  the two frontier distances plus one is the shortest path length.
"""

from os import listdir

# '.' 'S' 'E' -> 0 (open), everything else ('#', '\n') -> 1 (wall)
_TAB_CELL = bytes(0 if i in (46, 83, 69) else 1 for i in range(256))
# '.' 'S' 'E' -> '1', everything else -> '0', for int(..., 2)
_TAB_BIT = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))


def _bit(b, W, s, e, budget, dm):
    """Bitset BFS from S.  Returns the answer, -1 if unreachable, or None
    if abandoned (narrow frontier / over budget) so the caller can fall
    back to the cell search."""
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
    while f:
        f = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & unvis
        d += 1
        if f & ebit:
            return d
        unvis ^= f
        if d >= budget:
            return None
        if d == 64 or d == 96 or d == 128 or (d > dm and not d & 63):
            if f.bit_count() <= 16:
                return None     # long corridor: cell search is faster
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
    if walls * 25 <= 9 * R * C and dm <= 1000:
        r = _bit(b, W, s, e, int(1.9 * dm) + 100, dm)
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
