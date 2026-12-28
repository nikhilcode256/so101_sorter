"""rims.py: where the coloured bins are, from the part of their outline that the hand's camera sees.

rims(seg, answers, cam, tz, bins, rgb) -> {bin: dict(xy, cov, right, by, square)} for those bins about which the picture says something. xy: middle of the bin on the table (m), cov: its own 2 x 2 covariance without the
place known before, right: chance that it is no mistake. by (2 x 3): how much xy moves per metre of the told half width, height and table height. These three err in the same way in every picture, so for a belief that
keeps them as unknowns cov - by @ diag(r_sd, h_sd, TABLE)^2 @ by.T is the changing part. square: what the picture itself says about the shape (chance, .5 = nothing), None when only one shape was tried.

How: 1. evidence: for each bin a map of 160 x 120 cells, +1 where the picture has the bin's colour, -1 where it has not, 0 where the eye sees something in front (arm, fingers, cubes). The colour decides where the border runs, with a
level found in each picture; the eye's classes only say what hides it and which colours to compare.
2. starts: the outline (rim at the height tz + h, foot on the table, walls between; round or square) is laid over the map at a grid of places and turns, at the belief and at the eye's answer; what lies inside is summed along the outline
(Green), so this costs little. Whether the outside of the walls has the bin's colour too (trays) or not (bowls of steel, coloured inside) is tried both ways.
3. fit: robust Gauss-Newton steps for the best few on place, turn, half width, height, foot and the table's height, held by what is known about the last five. Every piece of outline looks across itself for the place that parts bin from
not-bin best; a border that may be anywhere in a range (hidden, or where the picture ends) weighs little. The covariance of the place comes from the same equations, with the doubts of size, height, foot and table in it.
4. choice: the chance of each candidate from how much border fits, how much speaks against it, what of the bin's colour it leaves out and how likely its size is (weights learned on the dev scenes). When the told shape is not certain and
fits only so so, the other one is tried too. The belief's place only decides between candidates that the picture leaves open; it moves no answer. Along a direction that stays open, the evidence itself tells how far the bin can be moved.

What it cannot do: bins that lean on something or have tipped over (it takes them as standing on the table and is then 20 to 60 mm off, often without noticing), a height told wrong (a rim fits just as well farther away: see by), bowls of
which only the steel outside shows (no colour, no answer), a tray that the eye takes for a cube, a cube of the same colour that touches the bin and is not seen as a cube by the eye, coloured things beyond the table, a red finger that looks out
from behind a held cube. Errors of the camera's own place are not in cov, and right is learned from painted pictures."""
import cv2
import numpy as np

N, W, H = 40, 160, 120                                      # points round a rim; the picture in cells of 4 x 4 pixels
_a, _s, _e = 2 * np.pi * np.arange(N) / N, np.arange(N // 4) * 8. / N - 1, np.ones(N // 4)
UNIT = np.stack([[np.cos(_a), np.sin(_a)], [np.r_[_e, -_s, -_e, _s], np.r_[_s, _e, -_s, -_e]]])      # round and square: x and y once round, corners included
NEXT, NX = np.r_[1:N, 0], (np.r_[1:N // 2, 0], np.array([1, 2, 3, 0]))                               # the next point: on a full outline; on the coarse ones of the grid (round, square)
LIP, BASE, TABLE = .0024, (.78, .13), .004                  # m, thickness of a wall; foot / rim and its sd; m, error of the table's height under the hand
PIECE, OFF, WIDER = 12., 1.2, (1., 1.3)                     # cells of border that err as one, and by how much; the errors of round and square bins against what the equations say (dev scenes)
ALPHA = .04                                                 # log chance per cell of evidence on the wrong side
SPAN, STEP, CUT = 8, (1.5, .7, .5), (10., 5., 3.)           # samples to either side of an outline; round by round their distance and the offset from which a border counts little (cells)
CHANCE = np.array([-1.96, 1.80, -.34, .78, .20, .41, -.75])  # log chance of a candidate: always, border that fits, border against it, share of border, size as expected, cells the eye gives the bin, evidence for the bin that is left out
DOUBT, SURE = (.03, .25), 1.8                               # chances of the other shape: from the first on it is tried if the likelier one fits worse than SURE, from the second on always
WEIGH, TELLS = 1.3, 1.2                                     # how much the difference of the two fits counts for the choice; what it says about the shape, per unit by which the better one is over .8
HELD = slice(94, 118), slice(73, 84)                        # cells between the fingertips, where a held cube is seen
SAME, GRID, TURNS, CLOSE, TRY = .5, 9, 4, 10, (4, 2)        # two answers within this many sd^2 are one; places along each side and turns that are tried; how many are looked at with the walls, how many are fitted (first shape, other shape)
INNER = {k: ((np.arange(k, dtype=np.float32) + np.float32(.5)) / np.float32(k))[:, None, None] for k in (1, 2, 4)}                                   # where on a line the evidence is read
OFFS, LEVEL, ROUND, WIDE = np.arange(2 * SPAN, dtype=np.float32) - SPAN + np.float32(.5), np.arange(3, 27) / 100, np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)


def middle(v): return float(np.partition(v, len(v) // 2)[len(v) // 2])


def number(v, lo, hi, other):
    """v as a number between lo and hi; other when it is none"""
    try: v = float(v)
    except (TypeError, ValueError): return other
    return min(max(v, lo), hi) if np.isfinite(v) else other


def told(o, key, n):
    """n numbers from an answer or a belief that may be damaged, or None"""
    try: v = np.asarray(o[key], float).ravel()[:n]
    except (TypeError, ValueError, KeyError, IndexError): return None
    return v if len(v) == n and np.isfinite(v).all() and np.abs(v).max() < 5 else None


def one_each(seg):
    """there is one cube of each colour: when it is between the fingers, whatever else the eye calls so is mostly a part of the bin of that colour"""
    for c in (1, 2, 3):
        if np.count_nonzero(seg[HELD] == c) > 90: _, l = cv2.connectedComponents((seg == c).astype(np.uint8), connectivity=4); held = np.bincount(l[HELD][seg[HELD] == c]).argmax(); seg = np.where((l > 0) & (l != held), c + 3, seg).astype(np.uint8)
    return seg


def evidence(rgb, seg, answers):
    """for every bin: how much each cell speaks for it (-1 .. 1; 0: hidden or unknown) or None when hardly any does, and how many cells the eye gives it"""
    back = rgb.strides[2] < 0; q = cv2.split(cv2.resize(rgb[..., ::-1] if back else rgb, (W, H), interpolation=cv2.INTER_AREA)); q = q[::-1] if back else q          # a mirrored view would be copied first
    thin = [c[1::3, 1::3].astype(np.float32) for c in q]; ts = thin[0] + thin[1] + thin[2] + 30; st = seg[1::3, 1::3]; count = np.bincount(st.ravel(), minlength=9) * 9
    bare = st == 0; seen = bare | (st > 3) & (st != 7); s = hide = None; out = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3; o = told(answers[i], 'here', 1); o = .5 if o is None else min(max(o[0], .003), .997); cube = 1 / (1 + np.exp(.95 + .9 * np.log(o / (1 - o)))) if count[1 + i] else 0.          # chance that what the eye calls a cube of this colour is the bin
        xt = (thin[i] - np.maximum(thin[j], thin[k])) / ts; own = st == 4 + i
        if cube > .4: own = own | (st == 1 + i)
        tab, m = xt[bare][::2], xt[own]; lo = min(middle(tab), .08) if len(tab) > 10 else 0.; m = m[m > lo + .06]; hi = max(middle(m), lo + .1) if len(m) > 6 else lo + .25; t = lo + .45 * (hi - lo); xs = xt[seen | own]
        h = cv2.calcHist([xs], [0], None, [100], [-.4, .6]).ravel().cumsum() if len(xs) else np.zeros(100)
        t = float(LEVEL[((h[45:69] - h[40:64]) / max(len(xs), 1) + 20 * (LEVEL - t)**2).argmin()])                                 # the level near the middle of table and bin with the fewest cells round it
        if np.count_nonzero(xs > t) < 4: out.append((None, 0)); continue
        add, mul, kind = np.zeros(256, np.float32), np.ones(256, np.float32), np.zeros(256, np.uint8); add[0], add[4 + i] = -.3, .3; mul[4:7] = .3; mul[4 + i] = 1; mul[8] = .5; mul[1 + i] = cube; soft = 1 / min(max(.25 * (hi - lo), .03), .07)
        if cube > .15 or hide is None: kind[[1, 2, 3, 7]] = 1; kind[1 + i] = cube <= .15; hidden = cv2.dilate(cv2.LUT(seg, kind), ROUND)
        if cube <= .15: hide = hidden if hide is None else hide; hidden = hide
        if s is None: s = cv2.add(cv2.add(q[0], q[1], dtype=cv2.CV_32F), cv2.add(q[2], 30, dtype=cv2.CV_32F))
        L = cv2.min(cv2.max(cv2.divide(cv2.subtract(q[i], cv2.max(q[j], q[k]), dtype=cv2.CV_32F), s, scale=soft) - np.float32(t * soft), -1), 1); bright = q[i] >= 250
        if bright.any(): L[bright] = np.maximum(L[bright], 0)                                                                      # a colour too bright to be measured says nothing against it
        L = cv2.min(cv2.max(L + cv2.LUT(seg, add), -1), 1) * cv2.LUT(seg, mul); L[hidden > 0] = 0
        if 0 < cube <= .15: L[cv2.dilate(cv2.compare(seg, 1 + i, cv2.CMP_EQ), WIDE) > 0] = 0                                       # cubes of the same colour glow
        out.append((L, int(count[4 + i])))
    return out


def rings(T, sq, C, tz):
    """T (n, 7): x, y, turn, half width at the rim, height, foot / rim, error of the table -> rim and foot (2, n, N): x, y from the middle (m), x, y in the picture (cells), 1 / depth"""
    R, t = C['R'], C['t']; c, s = np.cos(T[:, 2:3]), np.sin(T[:, 2:3]); U, V = UNIT[sq]; r = np.stack([T[:, 3], T[:, 3] * T[:, 5]])[..., None]; X, Y = (c * U - s * V) * r, (s * U + c * V) * r
    z = np.stack([T[:, 4] + T[:, 6], T[:, 6]]) + (tz - t[2]); M = (T[:, :2] - t[:2]) @ R[:2] + z[..., None] * R[2]; w = 1 / np.maximum(X * R[0, 2] + Y * R[1, 2] + M[..., 2:], .03); k = w * (C['f'] / 4)
    return X, Y, (X * R[0, 0] + Y * R[1, 0] + M[..., :1]) * k + W / 2, (X * R[0, 1] + Y * R[1, 1] + M[..., 1:2]) * k + H / 2, w


def shows(x, y, x1, y1):
    """strips of the wall that show their outside (n, N), and which way round the rim runs in the picture. x, y: rim and foot (2, n, N), x1, y1: their next points"""
    ex, ey = x1[0] - x[0], y1[0] - y[0]; way = np.sign((x[0] * ey - y[0] * ex).sum(1))[:, None]; return (ex * (y[1] - y[0]) - ey * (x[1] - x[0])) * way < 0, way


def along(F, x, y, x1, y1, k):
    """what lines (n, m) add to the evidence inside a closed outline (Green: sum of F dy; F: sums of the evidence along the rows), read at k points on each. They may leave the picture"""
    dx, dy = x1 - x, y1 - y; dy = np.where(np.abs(dy) < 1e-5, 1e-5, dy); t0, t1 = np.minimum(np.maximum(-y / dy, 0), 1), np.minimum(np.maximum((H - y) / dy, 0), 1); a, b = np.minimum(t0, t1), np.abs(t1 - t0); t = a + b * INNER[k]; m = x.shape[1]
    X, Y = np.minimum(np.maximum(x + t * dx, 0), W).astype(np.float32), (y + t * dy - .5).astype(np.float32)
    return cv2.remap(F, X.reshape(-1, m), Y.reshape(-1, m), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(X.shape).sum(0) * b * dy / k


def total(F, x, y, k):
    """evidence inside the mouth, and on the outside of the walls as far as it shows: (n,), (n,)"""
    x1, y1 = x[:, :, NEXT], y[:, :, NEXT]; front, way = shows(x, y, x1, y1); way = way[:, 0]
    rim, foot, up = along(F, np.concatenate([x[0], x[1], x[0]]), np.concatenate([y[0], y[1], y[0]]), np.concatenate([x1[0], x1[1], x[1]]), np.concatenate([y1[0], y1[1], y[1]]), k).reshape(3, -1, N)
    return rim.sum(1) * way, -((rim + up[:, NEXT] - foot - up) * front).sum(1) * way


def starts(F, L, C, tz, b, sq, more, most):
    """places worth a closer look: most evidence inside the mouth on a grid over all that could be the bin and at the places in more, then with the walls -> T, whether the outside of the walls has the bin's colour"""
    R, t, f4 = C['R'], C['t'], C['f'] / 4; z = tz + b['h'] - t[2]; y, x = np.nonzero(L[1::3, 1::3] > .4); u, v = (x * 3 + 1.5 - W / 2) / f4, (y * 3 + 1.5 - H / 2) / f4; d = u * R[2, 0] + v * R[2, 1] + R[2, 2]; ok = d < -.15
    if ok.sum() < 8: return None
    s = z / d[ok]; X, Y = (np.sort(t[j] + (u[ok] * R[j, 0] + v[ok] * R[j, 1] + R[j, 2]) * s) for j in (0, 1)); r, k, a = b['r'] + sq * LIP, len(X) // 30, np.linspace(0, 1, GRID)
    X, Y = (q[k] - .9 * r + a * (q[-1 - k] - q[k] + 1.8 * r) for q in (X, Y)); gx, gy = np.r_[np.repeat(X, GRID), more[:, 0]], np.r_[np.tile(Y, GRID), more[:, 1]]
    n = TURNS if sq else 1; turns = np.arange(n) * np.pi / 2 / n; c, s = np.cos(turns)[:, None] * r, np.sin(turns)[:, None] * r; U, V = UNIT[sq][:, ::N // 4 if sq else 2]; X, Y = c * U - s * V, s * U + c * V; nx = NX[sq]
    M = (np.stack([gx, gy], 1) - t[:2]) @ R[:2] + z * R[2]; p = [(X * R[0, j] + Y * R[1, j]).astype(np.float32)[None] + M[:, None, None, j].astype(np.float32) for j in range(3)]; k = np.float32(f4) / np.maximum(p[2], np.float32(.03))
    x, y = (p[0] * k + W / 2).reshape(-1, len(nx)), (p[1] * k + H / 2).reshape(-1, len(nx)); x1, y1 = x[:, nx], y[:, nx]; g = along(F, x, y, x1, y1, 4 if sq else 1).sum(1) * np.sign((x * y1 - x1 * y).sum(1))
    e = g[-len(more) * n:].reshape(-1, n).argmax(1) + len(g) - np.arange(len(more), 0, -1) * n; best = np.r_[np.argpartition(-g, CLOSE)[:CLOSE], e]
    T = np.zeros((len(best), 7)); T[:, 0], T[:, 1], T[:, 2] = gx[best // n], gy[best // n], turns[best % n]; T[:, 3:6] = r, b['h'], BASE[0]
    m, o = total(F, *rings(T, sq, C, tz)[2:4], 2); v = np.r_[m, m + o]; T = np.vstack([T, T]); coat = np.arange(len(v)) >= len(m); pick = []
    while len(pick) < most and v.max() > 10:
        k = int(v.argmax()); pick.append(k); d = np.abs(T - T[k]); v[(d[:, 0] < .015) & (d[:, 1] < .015) & (np.abs((d[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4) < .3) & ((coat == coat[k]) | (np.abs(v - v[k]) < 3))] = -1e9          # the same place again, or with walls that make no difference
    return (T[pick], coat[pick]) if pick else None


def fit(F, L, T, sq, coat, C, tz, W0):
    """robust Gauss-Newton steps for several starts at once; the last round only measures -> T, information (n, 7, 7), length of border that fits and that speaks against it (cells), evidence inside the whole outline"""
    T0, n, f4, R, last = T, len(T), C['f'] / 4, C['R'], len(STEP) - 1
    for it, d in enumerate(STEP):
        X, Y, x, y, w = rings(T, sq, C, tz); x1, y1 = x[:, :, NEXT], y[:, :, NEXT]; front, way = shows(x, y, x1, y1); front &= coat[:, None]; pick = lambda a: np.where(front, a[1], a[0])          # the border is the rim, or the foot where the outside of a coloured wall shows
        if it == last: inside = total(F, x, y, 2)
        x, y, x1, y1, w, X, Y = pick(x), pick(y), pick(x1), pick(y1), pick(w), pick(X), pick(Y); X, Y = (X + X[:, NEXT]) / 2, (Y + Y[:, NEXT]) / 2; ex, ey = x1 - x, y1 - y; ln = np.sqrt(ex * ex + ey * ey) + 1e-6; k = way / ln; nx, ny = ey * k, -ex * k
        mx, my = (x + x1) / 2, (y + y1) / 2; see = (mx > 1) & (mx < W - 1) & (my > 1) & (my < H - 1); o = OFFS * np.float32(d); at = [((m - .5).astype(np.float32)[..., None] + e.astype(np.float32)[..., None] * o).reshape(n, -1) for m, e in ((mx, nx), (my, ny))]
        v = cv2.remap(L, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(n, N, -1); c = np.zeros((n, N, 2 * SPAN + 1), np.float32); np.cumsum(v, 2, out=c[..., 1:]); c *= d; top = c.max(2); good = c >= top[..., None] - .6
        lo, hi = (good.argmax(2) - SPAN) * d, (SPAN - good[..., ::-1].argmax(2)) * d; r = np.maximum(lo, 0) + np.minimum(hi, 0); a = 1 + (r / CUT[it])**2; rob = np.minimum(ln, 30) * see / (PIECE * a * a); g = hi - lo                # the border may run anywhere from lo to hi across the outline
        w_ = np.minimum(np.minimum(top - c[..., 0], top - c[..., -1]) / 3, 1) / (OFF**2 + g * g / 12) * rob
        if it < last: w_ = np.where(r == 0, w_, np.minimum((top - c[..., SPAN]) / 3, 1) * (.7 / OFF**2) * rob)
        k = w * f4; a = ((mx - W / 2) * nx + (my - H / 2) * ny) / f4; g0, g1, g2 = ((nx * R[j, 0] + ny * R[j, 1] - a * R[j, 2]) * k for j in range(3)); rad = g0 * X + g1 * Y; J = np.empty((n, 7, N))
        J[:, 0], J[:, 1], J[:, 2], J[:, 3], J[:, 4], J[:, 5], J[:, 6] = g0, g1, g1 * X - g0 * Y, rad / T[:, 3:4], g2 * ~front, rad / T[:, 5:6] * front, g2; Jw = J * w_[:, None]; A = Jw @ J.swapaxes(1, 2); A[:, range(7), range(7)] += W0
        if it == last: break
        s = np.linalg.solve(A, Jw @ r[..., None] + (W0 * (T0 - T))[..., None])[..., 0]; T = T + s / np.maximum(1, np.maximum(np.abs(s[:, :2]).max(1) / .04, np.abs(s[:, 2]) / .35))[:, None]; T[:, 3:6] = np.minimum(np.maximum(T[:, 3:6], (.02, .004, .45)), (.1, .15, 1.02))
    e = v[..., :SPAN].sum(2) - v[..., SPAN:].sum(2); q = ln * see / (2 * SPAN); return T, A, (q * np.maximum(e, 0)).sum(1), (q * (np.abs(v).sum(2) - e)).sum(1) / 2, inside[0] + inside[1] * coat                      # e: how clearly a border runs here, bin inside and none of it outside


def gauss(d, S):
    a, b, c = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]; D = a * c - b * b; m = (d[..., 0]**2 * c - 2 * d[..., 0] * d[..., 1] * b + d[..., 1]**2 * a) / D; return np.exp(-.5 * m) / (2 * np.pi * np.sqrt(D)), m


def spread(F, T, T0, W0, Q, sq, coat, C, tz):
    """place and its covariance; where one direction is open, how far the bin can be moved along it is looked up in the evidence"""
    xy = T[:2]; S = Q[:2, :2]; cov = S + np.eye(2) * (.002**2 + (.03 * T[4])**2); l, V = np.linalg.eigh(S)
    if l[1] > .008**2:
        e = V[:, 1]; a = np.linspace(-1, 1, 21) * min(2.5 * np.sqrt(l[1]), .12); Z = T + a[:, None] * (Q[:, :2] @ e / l[1]); m, o = total(F, *rings(Z, sq, C, tz)[2:4], 4); u = ALPHA * (m + o * coat) - .5 * ((Z - T0)[:, 3:]**2 * W0[3:]).sum(1)
        u = np.exp(u - u.max()); u /= u.sum(); am = u @ a; xy = xy + am * e; cov = cov + (u @ (a - am)**2 + .003**2 - l[1]) * np.outer(e, e)
    return xy, cov * WIDER[sq]**2


def tries(F, L, C, tz, b, sq, more, mine, most):
    """the best few candidates of one shape -> T, T0, coat, their covariances (n, 7, 7), log chances; None when nothing fits"""
    S = starts(F, L, C, tz, b, sq, more, most)
    if S is None: return None
    T0, coat = S; W0 = 1 / np.array([.5, .5, 3. if sq else .01, b['r_sd'], b['h_sd'], BASE[1], TABLE])**2; T, A, fits, against, inside = fit(F, L, T0, sq, coat, C, tz, W0); size = np.minimum(((T - T0)[:, 3:]**2 * W0[3:]).sum(1), 30); left = np.maximum(np.maximum(L, 0).sum() - inside, 0)
    return T, T0, coat, np.linalg.inv(A), np.stack([np.ones(len(T)), np.log1p(fits / 10), np.log1p(against / 10), fits / (fits + against + 5), -.5 * size, np.full(len(T), np.log1p(mine / 20)), np.log1p(left / 50)], 1) @ CHANCE, W0, sq


def rims(seg, answers, cam, tz, bins, rgb):
    out = {}; answers, bins = [*(answers or []), *[None] * 6][:6], [*(bins or []), *[None] * 3][:3]
    try: C = dict(R=np.asarray(cam['R'], float).reshape(3, 3), t=np.asarray(cam['t'], float).reshape(3), f=float(cam['f'])); tz = float(tz); ok = np.isfinite([*C['R'].ravel(), *C['t'], C['f'], tz]).all() and C['f'] > 0
    except (TypeError, ValueError, KeyError): ok = False
    if not ok or rgb is None or seg is None or np.shape(seg) != (H, W): return out
    seg = one_each(np.asarray(seg, np.uint8))
    for i, (L, mine) in enumerate(evidence(rgb, seg, answers)):
        if L is None or not isinstance(bins[i], dict): continue
        b = bins[i]; r, h = number(b.get('r'), .02, .1, .05), number(b.get('h'), .004, .15, .05); b = dict(b, r=r, h=h, r_sd=number(b.get('r_sd'), .0005, .03, .01), h_sd=number(b.get('h_sd'), .001, .05, .02)); at, P0 = told(b, 'place', 2), told(b, 'cov', 4); eye = told(answers[3 + i], 'place', 2)
        P0 = np.eye(2) * .055**2 if P0 is None or P0[0] <= 0 or P0[0] * P0[3] <= P0[1] * P0[2] else P0.reshape(2, 2); at = C['t'][:2] if at is None else at; I = cv2.integral(L, sdepth=cv2.CV_32F); F = I[1:] - I[:-1]; more = np.stack([at, at if eye is None else eye])
        p = number(b.get('square'), .001, .999, .5); first, o = int(p > .5), min(p, 1 - p); K = tries(F, L, C, tz, b, first, more, mine, TRY[0]); J, square = None, None
        if o > DOUBT[1] or o > DOUBT[0] and (K is None or K[4].max() < SURE): J = tries(F, L, C, tz, b, 1 - first, more, mine, TRY[1])
        if K is None and J is None: continue
        if J is not None:          # what the picture says about the shape, and what was known about it
            a, c = -3. if K is None else K[4].max(), J[4].max(); square = float(1 / (1 + np.exp(TELLS * min(max(a - .8, c - .8, 0), 1.7) * (c - a) * (2 * first - 1)))); J[4][:] += np.log(o / (1 - o)) + (WEIGH - 1) * (c - a)
        S = [q for q in (K, J) if q is not None]; T, T0, Q, z = (np.concatenate([q[j] for q in S]) for j in (0, 1, 3, 4)); coat = np.concatenate([q[2] for q in S]); own = np.repeat(np.arange(len(S)), [len(q[0]) for q in S]); keep = []; cov = Q[:, :2, :2] + np.eye(2) * .003**2
        for k in np.argsort(-z):
            if not keep or gauss(T[k, :2] - T[keep, :2], cov[k] + cov[keep])[1].min() > SAME: keep.append(int(k))
        p = np.exp(np.minimum(z[keep], 30)); none = 1 / (1 + p.sum()); p *= none; d = T[keep, :2] - at; near = .9 * gauss(d, cov[keep] + P0)[0] + .1 * gauss(d, cov[keep] + np.eye(2) * .055**2)[0] + 1e-9; j = int((p * near).argmax()); k = keep[j]
        right = p[j] / (p[j] + none + (p * np.minimum(1, near / near[j])).sum() - p[j])                                            # none: that it is none of the candidates
        if right > .25:
            W0, sq = S[own[k]][5:]; xy, V = spread(F, T[k], T0[k], W0, Q[k], sq, coat[k], C, tz); by = Q[k][:2, [3, 4, 6]] * np.sqrt(W0[[3, 4, 6]])
            if not (np.isfinite(xy).all() and np.isfinite(V).all()): continue
            by = by * min(1, np.sqrt(.95 / max(np.linalg.eigvals(np.linalg.solve(V, by @ by.T)).real.max(), 1e-9))) * np.sqrt(W0[[3, 4, 6]])          # never more than cov itself has: what is left must stay a covariance
            out[i] = dict(xy=xy, cov=V, right=float(min(right, .99)), by=by, square=square)
    return out
