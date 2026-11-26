"""Cao et al. (1992)'s continuum interface and box count, ported for comparison.

This is a LEGACY EMULATION, kept so that the Cao reanalysis (PRF paper,
review issue 10) can run the original pipeline on modern fields and say
which of its two stages produces the early-time D ~ 2 the 1992 paper
reports.  It is not an analyzer of record and nothing should be measured
with it except that comparison.

Source of record: svof/src/master/f77/ftn/{area.f, asurf.f, fracinit.f,
fraccount.f, fraccalc.f}.  The port follows the Fortran statement by
statement, quirks included:

`area_segments` (AREA)
    For every dual cell (cell corners), the F = 0.5 point is placed by a
    gradient step from the four-cell average, clipped to the dual cell.  A
    segment joins the points of two neighbouring dual cells whenever the two
    cells sharing their edge straddle 0.5 (F == 0.5 counts as straddling).
    The domain is assumed to be the unit square, as in Cao's runs.  Ghost
    cells take the value of their interior neighbour (zero-gradient F).

`count` (FRACINIT + FRACCOUNT)
    50 rungs of n x n boxes on the unit square, n = 2*int(b/2) + 1 for b
    stepping from 40 to 150, a single grid anchored at the origin.  Each
    segment marks every box its straight line crosses (a cell walk), and a
    box counts once.  Two quirks are reproduced, not fixed:
      * a segment inside one box column that points DOWN is skipped
        entirely, because the vertical branch is a Fortran 77 DO loop from
        the start row to the end row and runs zero times;
      * a coordinate of exactly 1.0 lands in row/column n + 1, which holds
        zero, so it adds nothing.
    The walk has no termination guarantee in the Fortran; here it stops
    after 4n steps and the number of such stops is returned.

`dimension` (FRACCALC)
    Least-squares slope of log10(count) on log10(n) over all 50 rungs, no
    trim, and the correlation the Fortran prints.
"""
import numpy as np

NBLMIN, NBLMAX, NBLK = 40, 150, 50


def rungs(nblmin=NBLMIN, nblmax=NBLMAX, nblk=NBLK):
    """Box counts per side, as FRACINIT computes them."""
    delbl = float(nblmax - nblmin) / float(nblk - 1)
    out = []
    for iblk in range(1, nblk + 1):
        blkno = nblmin + (iblk - 1) * delbl
        out.append(2 * int(blkno / 2.0) + 1)
    return np.array(out, dtype=int)


def area_segments(f, x_nodes, y_nodes):
    """Cao's F = 0.5 interface -> (M, 4) segments [x1, y1, x2, y2].

    `f` is the (nx, ny) cell volume fraction, `x_nodes`/`y_nodes` the
    nx+1 / ny+1 cell faces.  Index arithmetic mirrors AREA with the ghost
    layer added: Fortran I runs 2..IM1-1 (interior cells but the last),
    J runs 2..JM1 (all interior rows).
    """
    f = np.asarray(f, dtype=np.float64)
    nx, ny = f.shape
    F = np.pad(f, 1, mode='edge')                   # F[i, j], i = Fortran I - 1
    xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    yc = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    dxg = xc[1] - xc[0]
    dyg = yc[1] - yc[0]
    XI = np.concatenate([[xc[0] - dxg], xc, [xc[-1] + dxg]])
    YJ = np.concatenate([[yc[0] - dyg], yc, [yc[-1] + dyg]])
    EP10 = 1.0e10
    FPL = 0.5
    segs = []
    for i in range(1, nx):                          # Fortran I = 2 .. IM1-1
        for j in range(1, ny + 1):                  # Fortran J = 2 .. JM1
            FATR = 0.25 * (F[i, j] + F[i + 1, j] + F[i, j + 1] + F[i + 1, j + 1])
            FXTR = 0.5 * (F[i + 1, j + 1] + F[i + 1, j] - F[i, j + 1] - F[i, j]) / (XI[i + 1] - XI[i])
            FYTR = 0.5 * (F[i, j + 1] + F[i + 1, j + 1] - F[i, j] - F[i + 1, j]) / (YJ[j + 1] - YJ[j])
            FTRS = FXTR ** 2 + FYTR ** 2
            if FTRS == 0.0:
                FTRS = EP10
            XTR = 0.5 * (XI[i + 1] + XI[i]) + (FPL - FATR) * FXTR / FTRS
            XTR = min(max(XTR, XI[i]), XI[i + 1])
            YTR = 0.5 * (YJ[j] + YJ[j + 1]) + (FPL - FATR) * FYTR / FTRS
            YTR = min(max(YTR, YJ[j]), YJ[j + 1])
            if not ((F[i, j] > 0.5 and F[i + 1, j] > 0.5) or (F[i, j] < 0.5 and F[i + 1, j] < 0.5)):
                FABR = 0.25 * (F[i, j] + F[i + 1, j] + F[i, j - 1] + F[i + 1, j - 1])
                FXBR = 0.5 * (F[i + 1, j] + F[i + 1, j - 1] - F[i, j] - F[i, j - 1]) / (XI[i + 1] - XI[i])
                FYBR = 0.5 * (F[i, j] + F[i + 1, j] - F[i, j - 1] - F[i + 1, j - 1]) / (YJ[j] - YJ[j - 1])
                FBRS = FXBR ** 2 + FYBR ** 2
                if FBRS == 0.0:
                    FBRS = EP10
                XBR = 0.5 * (XI[i + 1] + XI[i]) + (FPL - FABR) * FXBR / FBRS
                XBR = min(max(XBR, XI[i]), XI[i + 1])
                YBR = 0.5 * (YJ[j] + YJ[j - 1]) + (FPL - FABR) * FYBR / FBRS
                YBR = min(max(YBR, YJ[j - 1]), YJ[j])
                segs.append((XBR, YBR, XTR, YTR))
            if (F[i, j] > 0.5 and F[i, j + 1] > 0.5) or (F[i, j] < 0.5 and F[i, j + 1] < 0.5):
                continue
            FATL = 0.25 * (F[i, j] + F[i, j + 1] + F[i - 1, j] + F[i - 1, j + 1])
            FXTL = 0.5 * (F[i, j + 1] + F[i, j] - F[i - 1, j + 1] - F[i - 1, j]) / (XI[i] - XI[i - 1])
            FYTL = 0.5 * (F[i - 1, j + 1] + F[i, j + 1] - F[i - 1, j] - F[i, j]) / (YJ[j + 1] - YJ[j])
            FTLS = FXTL ** 2 + FYTL ** 2
            if FTLS == 0.0:
                FTLS = EP10
            XTL = 0.5 * (XI[i - 1] + XI[i]) + (FPL - FATL) * FXTL / FTLS
            XTL = min(max(XTL, XI[i - 1]), XI[i])
            YTL = 0.5 * (YJ[j] + YJ[j + 1]) + (FPL - FATL) * FYTL / FTLS
            YTL = min(max(YTL, YJ[j]), YJ[j + 1])
            segs.append((XTL, YTL, XTR, YTR))
    return np.array(segs, dtype=np.float64).reshape(-1, 4)


def _count_one(segs, n, zero_trip=True):
    """FRACCOUNT for one rung -> (boxes, skipped_down_verticals, walk_stops).

    zero_trip=False counts a downward vertical run as the geometry requires,
    which isolates how much of a result the Fortran quirk is responsible for.
    """
    box = np.zeros((n + 2, n + 2), dtype=np.int8)   # box[row(y), col(x)], 1-based
    box[1:n + 1, 1:n + 1] = 1
    eps = 1.0 / n
    count = skipped = stops = 0

    def take(r, c):
        nonlocal count
        if 0 <= r < n + 2 and 0 <= c < n + 2:
            count += int(box[r, c])
            box[r, c] = 0

    for xst, yst, xfn, yfn in segs:
        if xst <= xfn:
            c0, r0, c1, r1 = int(xst * n) + 1, int(yst * n) + 1, int(xfn * n) + 1, int(yfn * n) + 1
            x1, x2, y1, y2 = xst, xfn, yst, yfn
        else:
            c0, r0, c1, r1 = int(xfn * n) + 1, int(yfn * n) + 1, int(xst * n) + 1, int(yst * n) + 1
            x1, x2, y1, y2 = xfn, xst, yfn, yst
        if r0 == r1:                                 # horizontal run of boxes
            for c in range(c0, c1 + 1):
                take(r0, c)
            continue
        if c0 == c1:                                 # vertical run (zero-trip if downward)
            if r1 < r0:
                skipped += 1
                if not zero_trip:
                    r0, r1 = r1, r0
            for r in range(r0, r1 + 1):
                take(r, c0)
            continue
        slope = (y2 - y1) / (x2 - x1)
        take(r0, c0)
        xpt, ypt, ix, iy = x1, y1, c0, r0
        for _ in range(4 * n):
            left = ix * eps
            if slope > 0.0:
                top = iy * eps
                ynew = ypt + slope * ((x2 if ix == c1 else left) - xpt)
                if ynew < top:
                    ix += 1; xpt = left; ypt = ynew
                elif ynew > top:
                    iy += 1; xpt = xpt + (top - ypt) / slope; ypt = top
                else:
                    ix += 1; iy += 1; xpt = left; ypt = top
            else:
                bottom = (iy - 1) * eps
                ynew = ypt + slope * ((x2 if ix == c1 else left) - xpt)
                if ynew > bottom:
                    ix += 1; xpt = left; ypt = ynew
                elif ynew < bottom:
                    iy -= 1; xpt = xpt + (bottom - ypt) / slope; ypt = bottom
                else:
                    ix += 1; iy -= 1; xpt = left; ypt = bottom
            take(iy, ix)
            if ix == c1 and iy == r1:
                break
        else:
            stops += 1
    return count, skipped, stops


def count(segs, nblmin=NBLMIN, nblmax=NBLMAX, nblk=NBLK, zero_trip=True):
    """-> dict(n, boxes, skipped_down_verticals, walk_stops) over Cao's rungs.

    zero_trip=True (default) reproduces the Fortran exactly; False repairs
    the downward-vertical quirk and nothing else.
    """
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    ns = rungs(nblmin, nblmax, nblk)
    boxes, skipped, stops = [], 0, 0
    for n in ns:
        b, s, w = _count_one(segs, int(n), zero_trip)
        boxes.append(b); skipped += s; stops += w
    return dict(n=ns, boxes=np.array(boxes, dtype=float),
                skipped_down_verticals=skipped, walk_stops=stops)


def dimension(n, boxes):
    """FRACCALC: slope of log10(boxes) on log10(n) over every rung -> (D, corr)."""
    a = np.log10(np.asarray(boxes, dtype=float))
    e = np.log10(np.asarray(n, dtype=float))
    ren = float(len(a))
    asum, asq, esum, esq, aes = a.sum(), (a * a).sum(), e.sum(), (e * e).sum(), (a * e).sum()
    em = (ren * aes - esum * asum) / (ren * esq - esum * esum)
    slidn = ren * asq - asum * asum
    slinv = 0.0 if abs(slidn) <= 1e-4 else (ren * aes - esum * asum) / slidn
    return float(em), float(abs(em * slinv))
