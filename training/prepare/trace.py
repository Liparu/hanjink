"""Pictures of written characters -> pen lines. The order and direction of the lines are not the writer's."""
import numba
import numpy as np

from common import simplify

NX = np.array([0, 1, 1, 1, 0, -1, -1, -1]); NY = np.array([-1, -1, 0, 1, 1, 1, 0, -1])

@numba.njit
def thin(a):
    h, w = a.shape; ch = True
    while ch:
        ch = False
        for s in range(2):
            rm = []
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if not a[y, x]: continue
                    p = [a[y + NY[k], x + NX[k]] for k in range(8)]; b = 0; t = 0
                    for k in range(8): b += p[k]; t += (p[k] == 0) & (p[(k + 1) % 8] == 1)
                    if b < 2 or b > 6 or t != 1: continue
                    if s == 0 and (p[0] * p[2] * p[4] or p[2] * p[4] * p[6]): continue
                    if s == 1 and (p[0] * p[2] * p[6] or p[0] * p[4] * p[6]): continue
                    rm.append((y, x))
            for y, x in rm: a[y, x] = 0; ch = True
    # needless steps: a point with two neighbours that touch each other
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if a[y, x]:
                p = [a[y + NY[k], x + NX[k]] for k in range(8)]; t = 0; b = 0
                for k in range(8): b += p[k]
                for k in (0, 2, 4, 6):
                    if p[k] and p[(k + 2) % 8] and not p[(k + 5) % 8] and not p[(k + 4) % 8] and not p[(k + 6) % 8]: t = 1
                if t and b >= 2: a[y, x] = 0
    return a

@numba.njit
def trace(a):
    """Branches of the skeleton as paths; crossings are clusters of points with three or more neighbours, merged into one node."""
    h, w = a.shape; deg = np.zeros((h, w), np.int32); node = np.zeros((h, w), np.int32)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if a[y, x]:
                for k in range(8): deg[y, x] += a[y + NY[k], x + NX[k]]
    nn = 0; cx = [0.]; cy = [0.]; cc = [0]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if a[y, x] and deg[y, x] >= 3 and node[y, x] == 0:
                nn += 1; st = [(y, x)]; node[y, x] = nn; sx = 0.; sy = 0.; c = 0
                while st:
                    q, r = st.pop(); sx += r; sy += q; c += 1
                    for k in range(8):
                        u, v = q + NY[k], r + NX[k]
                        if a[u, v] and deg[u, v] >= 3 and node[u, v] == 0: node[u, v] = nn; st.append((u, v))
                cx.append(sx / c); cy.append(sy / c); cc.append(c)
    used = np.zeros((h, w), np.bool_); X = [0.]; Y = [0.]; S = [0]; EA = [0]; EB = [0]
    X.pop(); Y.pop(); EA.pop(); EB.pop()
    for pas in range(3):      # from crossings, from ends, then closed loops
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if not a[y, x] or used[y, x] or node[y, x]: continue
                nb_ = 0
                for k in range(8): nb_ = nb_ if not node[y + NY[k], x + NX[k]] else node[y + NY[k], x + NX[k]]
                if pas == 0 and not nb_: continue
                if pas == 1 and deg[y, x] > 1: continue
                na = nb_; n0 = len(X)
                if na: X.append(cx[na]); Y.append(cy[na])
                q, r = y, x; used[q, r] = True; X.append(float(r)); Y.append(float(q)); end = 0
                while True:
                    f = False
                    for k in (0, 2, 4, 6, 1, 3, 5, 7):
                        u, v = q + NY[k], r + NX[k]
                        if a[u, v] and not used[u, v] and not node[u, v]: q, r = u, v; f = True; break
                    if not f: break
                    used[q, r] = True; X.append(float(r)); Y.append(float(q))
                for k in range(8):
                    u, v = q + NY[k], r + NX[k]
                    if node[u, v] and (node[u, v] != na or len(X) - n0 > 4): end = node[u, v]
                if end: X.append(cx[end]); Y.append(cy[end])
                elif not na and len(X) - n0 > 6 and abs(q - y) <= 1 and abs(r - x) <= 1: X.append(float(x)); Y.append(float(y))
                S.append(len(X)); EA.append(na); EB.append(end)
    for i in range(1, nn + 1):   # a lone cluster (a dot)
        if cc[i] > 0 and not (i in EA) and not (i in EB): X.append(cx[i]); Y.append(cy[i]); S.append(len(X)); EA.append(0); EB.append(0)
    return np.array(X), np.array(Y), np.array(S), np.array(EA), np.array(EB)

def strokes(ink):
    """Picture of ink (True = ink) -> list of lines (x, y): skeleton, branches joined straight through crossings, cut at sharp corners."""
    ys, xs = np.nonzero(ink)
    if len(ys) == 0: return []
    a = np.zeros((ys.max() - ys.min() + 5, xs.max() - xs.min() + 5), np.uint8); a[ys - ys.min() + 2, xs - xs.min() + 2] = 1
    X, Y, S, A, B = trace(thin(a)); P = [np.stack([X[S[i]:S[i + 1]], Y[S[i]:S[i + 1]]], 1) for i in range(len(S) - 1)]; E = [[int(A[i]), int(B[i])] for i in range(len(P))]
    ln = lambda p: np.hypot(*np.diff(p, axis=0).T).sum() if len(p) > 1 else 0.
    k = [i for i in range(len(P)) if not (ln(P[i]) < 4 and (E[i][0] > 0) != (E[i][1] > 0))]; P = [P[i] for i in k]; E = [E[i] for i in k]   # hairs away
    nodes = {n for e in E for n in e if n}
    for n in nodes:
        while True:
            inc = [(i, s) for i in range(len(P)) for s in (0, 1) if P[i] is not None and E[i][s] == n]
            def d(i, s): p = P[i] if s == 0 else P[i][::-1]; v = p[min(len(p) - 1, 9)] - p[min(1, len(p) - 1)]; return v / (np.hypot(*v) + 1e-6)
            best = None
            for u in range(len(inc)):
                for v in range(u + 1, len(inc)):
                    if inc[u][0] == inc[v][0]: continue
                    c = -float(d(*inc[u]) @ d(*inc[v]))
                    if c > .8 and (best is None or c > best[0]): best = (c, inc[u], inc[v])
            if best is None: break
            (i, s), (j, t) = best[1:]; p = P[i] if s == 1 else P[i][::-1]; q = P[j] if t == 0 else P[j][::-1]
            P[i] = np.concatenate([p, q[1:]]); E[i] = [E[i][1 - s], E[j][1 - t]]; P[j] = None
    out = []
    for p in P:      # cut at sharp corners
        if p is None: continue
        if len(p) < 9: out.append(p); continue
        keep = np.zeros(len(p), np.bool_); simplify(p[:, 0].copy(), p[:, 1].copy(), 2., keep); k = np.nonzero(keep)[0]; cut = [0]
        for a_, b_, c_ in zip(k[:-2], k[1:-1], k[2:]):
            v, w = p[b_] - p[a_], p[c_] - p[b_]; lv, lw = np.hypot(*v), np.hypot(*w)
            if min(lv, lw) >= 8 and v @ w < .5 * lv * lw: cut.append(b_)
        cut.append(len(p) - 1)
        for a_, b_ in zip(cut[:-1], cut[1:]): out.append(p[a_:b_ + 1])
    return out

def smooth(p):
    """Takes the pixel steps out of a traced line."""
    if len(p) < 5: return p
    q = p.copy()
    for _ in range(2): q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return q

