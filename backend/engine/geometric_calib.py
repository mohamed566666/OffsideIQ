"""Paint-feature geometric calibration fallback.

When the learned camera solvers (PnLCalib / YOLO pitch keypoints) cannot recover a
homography — typically on extreme wide tactical frames where most pitch landmarks are
off-screen and only a few arcs/lines are painted — this module fits the camera directly
to the white pitch markings visible in the photo.

It extracts circular arcs (fitted ellipses = projected centre circle / penalty arcs)
and straight painted lines, proposes correspondences to the known 105 x 68 m pitch
markings, solves an initial homography from circle extremes + a line intersection,
and refines it by minimising the distance between all projected markings and the
observed paint (robust chamfer least-squares). Multiple correspondences are tried and
the best candidate passing the painted-line validation is returned.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .calibrate import MAX_LINE_DIST, line_distance
from .pitch import PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M
from .types import CalibStatus, Calibration, Keypoints

_R_CIRCLE = 9.15
_CIRCLES = (
    ("left_pen", 11.0, 34.0),
    ("center", 52.5, 34.0),
    ("right_pen", 94.0, 34.0),
)
# (name, (x0,y0), (x1,y1), direction family: 'x' = parallel to touchline)
_LINES = (
    ("touch_top", (0.0, 0.0), (PITCH_LENGTH_M, 0.0), "x"),
    ("touch_bottom", (0.0, PITCH_WIDTH_M), (PITCH_LENGTH_M, PITCH_WIDTH_M), "x"),
    ("goal_left", (0.0, 0.0), (0.0, PITCH_WIDTH_M), "y"),
    ("goal_right", (PITCH_LENGTH_M, 0.0), (PITCH_LENGTH_M, PITCH_WIDTH_M), "y"),
    ("halfway", (52.5, 0.0), (52.5, PITCH_WIDTH_M), "y"),
    ("box_front_left", (16.5, 13.84), (16.5, 54.16), "y"),
    ("box_front_right", (88.5, 13.84), (88.5, 54.16), "y"),
    ("box_top_left", (0.0, 13.84), (16.5, 13.84), "x"),
    ("box_top_right", (88.5, 13.84), (PITCH_LENGTH_M, 13.84), "x"),
    ("box_bottom_left", (0.0, 54.16), (16.5, 54.16), "x"),
    ("box_bottom_right", (88.5, 54.16), (PITCH_LENGTH_M, 54.16), "x"),
)


@dataclass
class _Arc:
    points: np.ndarray        # observed paint pixels (subsampled)
    ellipse: tuple            # cv2.fitEllipse output
    center: np.ndarray
    area: int

    def extreme(self, side: str) -> np.ndarray:
        (cx, cy), (d1, d2), ang = self.ellipse
        ang = math.radians(ang)
        a, b = d1 / 2.0, d2 / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        phi = math.atan2(b * sa, a * ca)
        t = (0.0 if side == "right" else math.pi) - phi
        return np.array([
            cx + a * ca * math.cos(t) - b * sa * math.sin(t),
            cy + a * sa * math.cos(t) + b * ca * math.sin(t),
        ])

    def visible_side(self) -> str:
        return "right" if float(self.points[:, 0].mean()) >= self.center[0] else "left"


@dataclass
class _Line:
    p: np.ndarray             # a point on the observed line
    d: np.ndarray             # unit direction
    length: float
    cloud: np.ndarray         # observed paint pixels near the line


def _field_white(frame: np.ndarray):
    """Return (field_mask, white_mask, labels, stats, n_labels) for painted lines on grass."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] >= 28) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 35)).astype(np.uint8)
    if grass.mean() < 0.05:
        return None
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(grass, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    field = (lbl == big).astype(np.uint8)
    ff = field.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    filled = (field | (1 - ff)).astype(np.uint8)
    k = max(5, (w // 250) * 2 + 1)
    field_in = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if field_in.mean() < 0.02:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kk = max(7, int(round(w / 170.0)) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)))
    white = ((tophat > 22) & (hsv[..., 1] < 85) & (field_in > 0)).astype(np.uint8)
    n2, labels, stats2, _ = cv2.connectedComponentsWithStats(white, 8)
    return field_in, white, labels, stats2, n2


def _extract_arcs(labels, stats, nlab, frame_shape) -> list[_Arc]:
    h, w = frame_shape[:2]
    min_area = max(120, (w * h) // 9000)
    arcs: list[_Arc] = []
    for cid in range(1, nlab):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.nonzero(labels == cid)
        if len(xs) < 5:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        # Skip straight segments: line residual small.
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        line_dev = np.abs((xs - x0) * vy - (ys - y0) * vx)
        if float(np.mean(line_dev)) <= 1.6:
            continue
        try:
            ell = cv2.fitEllipse(pts)
        except cv2.error:
            continue
        (cx, cy), (d1, d2), ang = ell
        if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(d1) and np.isfinite(d2)):
            continue
        maj, mnr = max(d1, d2), min(d1, d2)
        if mnr < max(25.0, 0.015 * w) or maj > 8.0 * max(h, w) or maj / max(mnr, 1e-6) > 40.0:
            continue
        canvas = np.zeros((h, w), np.uint8)
        cv2.ellipse(canvas, ell, 255, 1)
        dt = cv2.distanceTransform((canvas == 0).astype(np.uint8), cv2.DIST_L2, 3)
        q = pts.astype(int)
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        dev = dt[q[:, 1], q[:, 0]]
        if float(dev.mean()) > 4.5 or float(np.percentile(dev, 90)) > 14.0:
            continue
        if len(pts) > 600:
            sel = np.linspace(0, len(pts) - 1, 600).astype(int)
            pts = pts[sel]
        arcs.append(_Arc(points=pts.astype(np.float64), ellipse=ell,
                         center=np.array([cx, cy], dtype=np.float64), area=area))
    arcs.sort(key=lambda a: -a.area)
    return arcs[:3]


def _extract_lines(frame: np.ndarray, white: np.ndarray, labels, stats, nlab) -> list[_Line]:
    h, w = frame.shape[:2]
    # Keep thin, elongated white components (painted lines / arcs) and drop player blobs.
    line_white = np.zeros_like(white)
    for cid in range(1, nlab):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) < 30:
            continue
        fill = area / float(max(1, bw * bh))
        if fill > 0.32:
            continue
        line_white[labels == cid] = 1
    mask = (line_white > 0).astype(np.uint8) * 255
    min_len = max(55, w // 28)
    segs = cv2.HoughLinesP(
        mask, 1, np.pi / 360.0, threshold=40, minLineLength=min_len,
        maxLineGap=max(8, w // 120),
    )
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(np.float64)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lengths)
    clusters: list[dict] = []
    for idx in order:
        x1, y1, x2, y2 = segs[idx]
        d = np.array([x2 - x1, y2 - y1])
        L = float(np.hypot(*d))
        if L < min_len:
            continue
        d /= L
        if d[0] < 0 or (abs(d[0]) < 1e-6 and d[1] < 0):
            d = -d
        p = np.array([x1, y1])
        merged = False
        for cl in clusters:
            cd = cl["d"]
            ang = abs(float(cd[0] * d[1] - cd[1] * d[0]))  # sin angle
            if ang > math.sin(math.radians(5.0)):
                continue
            normal = np.array([-cd[1], cd[0]])
            dist = max(abs(float((np.array([x1, y1]) - cl["p"]) @ normal)),
                       abs(float((np.array([x2, y2]) - cl["p"]) @ normal)))
            if dist > 7.0:
                continue
            cl["segs"].append((x1, y1, x2, y2))
            merged = True
            break
        if not merged:
            clusters.append({"p": p, "d": d, "segs": [(x1, y1, x2, y2)]})
    out: list[_Line] = []
    ys_all, xs_all = np.nonzero(line_white > 0)
    if len(xs_all) == 0:
        return []
    wpts = np.column_stack([xs_all, ys_all]).astype(np.float64)
    for cl in clusters:
        endpoints = []
        for (x1, y1, x2, y2) in cl["segs"]:
            endpoints.extend([(x1, y1), (x2, y2)])
        ep = np.asarray(endpoints, dtype=np.float64)
        mean = ep.mean(axis=0)
        _, _, vt = np.linalg.svd(ep - mean)
        d = vt[0]
        if d[0] < 0 or (abs(d[0]) < 1e-6 and d[1] < 0):
            d = -d
        p = mean
        normal = np.array([-d[1], d[0]])
        dist = np.abs((wpts - p) @ normal)
        near = wpts[dist <= 3.5]
        if len(near) < 15:
            continue
        along_ep = (ep - p) @ d
        lo, hi = float(along_ep.min()), float(along_ep.max())
        along = (near - p) @ d
        near = near[(along >= lo - 6.0) & (along <= hi + 6.0)]
        span = hi - lo
        if span < min_len or len(near) < 15:
            continue
        if len(near) > 260:
            sel = np.linspace(0, len(near) - 1, 260).astype(int)
            near = near[sel]
        out.append(_Line(p=p, d=d, length=span, cloud=near))
    out.sort(key=lambda l: -l.length)
    return out[:5]


def _pitch_line_samples(seg, n: int = 360) -> np.ndarray:
    a = np.asarray(seg[1], dtype=np.float64)
    b = np.asarray(seg[2], dtype=np.float64)
    return a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]


def _pitch_circle_samples(name: str, cx: float, cy: float, n: int = 720) -> np.ndarray:
    if name == "left_pen":
        ha = math.acos((16.5 - 11.0) / _R_CIRCLE)
        th = np.linspace(-ha, ha, n)
    elif name == "right_pen":
        ha = math.acos((16.5 - 11.0) / _R_CIRCLE)
        th = np.linspace(np.pi - ha, np.pi + ha, n)
    else:
        th = np.linspace(0.0, 2.0 * np.pi, n)
    return np.column_stack([cx + _R_CIRCLE * np.cos(th), cy + _R_CIRCLE * np.sin(th)])


def _line_intersection_2d(p, d, q, e):
    A = np.array([d, -e], dtype=np.float64).T
    det = float(np.linalg.det(A))
    if abs(det) < 1e-8:
        return None
    t, _ = np.linalg.solve(A, q - p)
    return p + t * d


def _pitch_line_intersection(seg_a, seg_b):
    pa, da = np.asarray(seg_a[1], float), np.asarray(seg_a[2], float) - np.asarray(seg_a[1], float)
    pb, db = np.asarray(seg_b[1], float), np.asarray(seg_b[2], float) - np.asarray(seg_b[1], float)
    if abs(da[0] * db[1] - da[1] * db[0]) < 1e-6:
        return None
    X = _line_intersection_2d(pa, da, pb, db)
    if X is None:
        return None
    for seg in (seg_a, seg_b):
        a = np.asarray(seg[1], float)
        b = np.asarray(seg[2], float)
        L = float(np.linalg.norm(b - a))
        u = np.asarray([b[0] - a[0], b[1] - a[1]]) / max(L, 1e-9)
        t = float((X - a) @ u)
        if t < -0.5 or t > L + 0.5:
            return None
    return X


def _homography_from_vx_points(vx: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]]):
    """Solve H = [a*Vx, h2, h3] mapping 3+ pitch->image point pairs."""
    A, B = [], []
    for X, P in pairs:
        x, y = float(X[0]), float(X[1])
        u, v = float(P[0]), float(P[1])
        A.append([vx[0] * x - u * vx[2] * x, y, 0.0, -u * y, 1.0, 0.0])
        B.append(u)
        A.append([vx[1] * x - v * vx[2] * x, 0.0, y, -v * y, 0.0, 1.0])
        B.append(v)
    try:
        sol, *_ = np.linalg.lstsq(np.array(A, dtype=np.float64), np.array(B, dtype=np.float64), rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, e, f, g, c, d = sol
    H = np.array([[a * vx[0], e, c], [a * vx[1], f, d], [a * vx[2], g, 1.0]], dtype=np.float64)
    if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        return None
    return H


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    hs = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    w = hs[:, 2] * (1.0 if H[2, 2] >= 0 else -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = hs[:, :2] / hs[:, 2:3]
    ok = (w > 1e-7) & np.isfinite(out).all(axis=1)
    return out, ok


def _cloud_cost(H: np.ndarray, cloud: np.ndarray, model_pts: np.ndarray, cap: float = 40.0) -> np.ndarray:
    mp, ok = _project(H, model_pts)
    if int(ok.sum()) < 5:
        return np.full(len(cloud), cap)
    tree = cKDTree(mp[ok])
    d, _ = tree.query(cloud, k=1)
    return np.minimum(d, cap)


def _jacobian_det(H: np.ndarray, x: float, y: float) -> float:
    h = H @ np.array([x, y, 1.0])
    w = h[2]
    if abs(w) < 1e-9:
        return 0.0
    u, v = h[0] / w, h[1] / w
    j00 = H[0, 0] / w - u * H[2, 0] / w
    j01 = H[0, 1] / w - u * H[2, 1] / w
    j10 = H[1, 0] / w - v * H[2, 0] / w
    j11 = H[1, 1] / w - v * H[2, 1] / w
    return float(j00 * j11 - j01 * j10)


def _valid_homography(H: np.ndarray, shape) -> bool:
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return False
    H = H / H[2, 2]
    if np.linalg.matrix_rank(H) < 3:
        return False
    det = _jacobian_det(H, 52.5, 34.0)
    if not np.isfinite(det) or det <= 1e-6:
        return False
    # A plausible camera sees a reasonable part of the pitch inside the image.
    p, ok = _project(H, VERTICES_M)
    h, w = shape[:2]
    if int(ok.sum()) < 6:
        return False
    inside = ok & (p[:, 0] > -0.5 * w) & (p[:, 0] < 1.5 * w) & (p[:, 1] > -0.5 * h) & (p[:, 1] < 1.5 * h)
    return int(inside.sum()) >= 5


def _dist_points_to_segment(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    L2 = float(d @ d)
    if L2 < 1e-9:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ d) / L2, 0.0, 1.0)
    proj = a + t[:, None] * d
    return np.linalg.norm(pts - proj, axis=1)


def _refine(frame, H0, assignments, arcs, lines, circles_model, lines_model):
    """Refine H0 by minimising chamfer distance between model markings and observed clouds."""
    obs = []
    for kind, idx, key in assignments:
        if kind == "arc":
            pts = arcs[idx].points
            if len(pts) > 160:
                pts = pts[np.linspace(0, len(pts) - 1, 160).astype(int)]
            model = circles_model[key][::3]
            obs.append(("circle", pts, model))
        else:
            pts = lines[idx].cloud
            if len(pts) > 130:
                pts = pts[np.linspace(0, len(pts) - 1, 130).astype(int)]
            seg = next(s for s in _LINES if s[0] == key)
            obs.append(("line", pts, (np.asarray(seg[1], float), np.asarray(seg[2], float))))
    total_len = sum(len(o[1]) for o in obs)

    def residuals(p):
        H = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=np.float64)
        if not np.all(np.isfinite(H)):
            return np.full(total_len, 40.0)
        parts = []
        for kind, pts, model in obs:
            if kind == "circle":
                mp, ok = _project(H, model)
                if int(ok.sum()) < 5:
                    parts.append(np.full(len(pts), 40.0))
                    continue
                d, _ = cKDTree(mp[ok]).query(pts, k=1)
                parts.append(np.minimum(d, 40.0))
            else:
                ends, ok = _project(H, np.vstack(model))
                if not ok.all():
                    parts.append(np.full(len(pts), 40.0))
                else:
                    parts.append(np.minimum(_dist_points_to_segment(pts, ends[0], ends[1]), 40.0))
        return np.concatenate(parts)

    Hn = H0 / H0[2, 2]
    p0 = np.array([Hn[0, 0], Hn[0, 1], Hn[0, 2], Hn[1, 0], Hn[1, 1], Hn[1, 2], Hn[2, 0], Hn[2, 1]])
    try:
        res = least_squares(residuals, p0, loss="soft_l1", f_scale=5.0, max_nfev=90, x_scale="jac")
    except Exception:
        return None, float("inf")
    H = np.array([[res.x[0], res.x[1], res.x[2]], [res.x[3], res.x[4], res.x[5]],
                  [res.x[6], res.x[7], 1.0]], dtype=np.float64)
    H = H / H[2, 2]
    if not _valid_homography(H, frame.shape):
        return None, float("inf")
    r = residuals(res.x)
    return H, float(np.mean(np.minimum(r, 40.0)))


def calibrate_geometric(frame: np.ndarray) -> Calibration | None:
    """Try to recover a validated camera homography directly from painted markings."""
    extracted = _field_white(frame)
    if extracted is None:
        return None
    field_in, white, labels, stats, nlab = extracted
    if int(white.sum()) < 250:
        return None
    arcs = _extract_arcs(labels, stats, nlab, frame.shape)
    lines = _extract_lines(frame, white, labels, stats, nlab)
    if len(arcs) < 2 or len(lines) < 2:
        return None

    circles_model = {name: _pitch_circle_samples(name, cx, cy) for name, cx, cy in _CIRCLES}
    lines_model = {seg[0]: _pitch_line_samples(seg) for seg in _LINES}
    circle_by_name = {name: (cx, cy) for name, cx, cy in _CIRCLES}
    line_by_name = {seg[0]: seg for seg in _LINES}

    # Observed arc extreme -> pitch circle extreme point on y=34.
    arc_pairs = []
    for arc in arcs[:2]:
        side = arc.visible_side()
        P = arc.extreme(side)
        arc_pairs.append((arc, P, side))

    # Precompute valid template line pairs (non-parallel supporting lines whose
    # intersection lies on both painted segments).
    template_pairs = []
    for ti, tj in itertools.permutations(range(len(_LINES)), 2):
        seg_a, seg_b = _LINES[ti], _LINES[tj]
        if seg_a[3] == seg_b[3]:
            continue
        X_C = _pitch_line_intersection(seg_a, seg_b)
        if X_C is None:
            continue
        template_pairs.append((seg_a, seg_b, X_C))

    h, w = frame.shape[:2]
    candidates: list[tuple[float, np.ndarray, tuple]] = []
    arc_choices = list(itertools.permutations(circles_model.keys(), 2))
    # Use the two longest observed lines first; they are the reliable paint lines.
    obs_line_pairs = list(itertools.permutations(range(min(len(lines), 2)), 2))
    for arc_names in arc_choices:
        arc_pairs_now = []
        for (arc, P, side), name in zip(arc_pairs, arc_names):
            cx, cy = circle_by_name[name]
            X = np.array([cx + _R_CIRCLE if side == "right" else cx - _R_CIRCLE, 34.0])
            arc_pairs_now.append((X, P, name))
        P1, P2 = arc_pairs_now[0][1], arc_pairs_now[1][1]
        d34 = P2 - P1
        if np.linalg.norm(d34) < 20.0:
            continue
        # Subsampled observed clouds for the cheap pre-score.
        obs_arc = [arcs[0].points[::max(1, len(arcs[0].points) // 60)],
                   arcs[1].points[::max(1, len(arcs[1].points) // 60)]]
        for oi, oj in obs_line_pairs:
            la, lb = lines[oi], lines[oj]
            C_obs = _line_intersection_2d(la.p, la.d, lb.p, lb.d)
            if C_obs is None:
                continue
            if not (np.isfinite(C_obs).all() and -1.0 * w <= C_obs[0] <= 2.0 * w and -1.0 * h <= C_obs[1] <= 2.0 * h):
                continue
            if abs(la.d[0] * lb.d[1] - la.d[1] * lb.d[0]) < math.sin(math.radians(8.0)):
                continue
            obs_line = [la.cloud[::max(1, len(la.cloud) // 60)], lb.cloud[::max(1, len(lb.cloud) // 60)]]
            for seg_a, seg_b, X_C in template_pairs:
                x_obs_line = la if seg_a[3] == "x" else (lb if seg_b[3] == "x" else None)
                if x_obs_line is None:
                    continue
                Vx = _line_intersection_2d(P1, d34, x_obs_line.p, x_obs_line.d)
                if Vx is None:
                    continue
                if not (np.isfinite(Vx).all() and np.max(np.abs(Vx)) < 5.0e5):
                    continue
                pairs = [(arc_pairs_now[0][0], P1), (arc_pairs_now[1][0], P2), (X_C, C_obs)]
                H0 = _homography_from_vx_points(np.array([Vx[0], Vx[1], 1.0]), pairs)
                if H0 is None or not _valid_homography(H0, frame.shape):
                    continue
                # Cheap vectorised chamfer pre-score on subsampled clouds.
                q = 0.0
                ok_all = True
                for cloud, model in (
                    (obs_arc[0], circles_model[arc_names[0]]),
                    (obs_arc[1], circles_model[arc_names[1]]),
                    (obs_line[0], lines_model[seg_a[0]]),
                    (obs_line[1], lines_model[seg_b[0]]),
                ):
                    mp, okp = _project(H0, model[::6])
                    if int(okp.sum()) < 5:
                        ok_all = False
                        break
                    mp = mp[okp]
                    d2 = ((cloud[:, None, :] - mp[None, :, :]) ** 2).sum(axis=2)
                    q += float(np.sqrt(np.minimum(d2.min(axis=1), 1600.0)).mean())
                if not ok_all:
                    continue
                q /= 4.0
                if q > 32.0:
                    continue
                seg_a_name, seg_b_name = seg_a[0], seg_b[0]
                assignments = (
                    ("arc", 0, arc_names[0]),
                    ("arc", 1, arc_names[1]),
                    ("line", oi, seg_a_name),
                    ("line", oj, seg_b_name),
                )
                candidates.append((q, H0, assignments))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    # Refine a handful of the best distinct candidates.
    refined = []
    seen = set()
    for q, H0, assignments in candidates:
        if assignments in seen:
            continue
        seen.add(assignments)
        H, cost = _refine(frame, H0, assignments, arcs, lines, circles_model, lines_model)
        if H is None:
            continue
        score = line_distance(frame, H)
        if not np.isfinite(score) or score > MAX_LINE_DIST:
            continue
        refined.append((cost, score, H))
        if len(refined) >= 3 and len(seen) >= 5:
            break
    if not refined:
        return None
    refined.sort(key=lambda x: x[0])
    cost, score, H = refined[0]
    H = H / H[2, 2]
    try:
        H_i2p = np.linalg.inv(H)
        H_i2p = H_i2p / H_i2p[2, 2]
    except np.linalg.LinAlgError:
        return None
    from .pnlcalib import homography_to_keypoints

    kps = homography_to_keypoints(H, frame.shape)
    inliers = kps.conf >= 0.5
    cal = Calibration(
        H_p2i=H, H_i2p=H_i2p, status=CalibStatus.OK, flags=(), keypoints=kps,
        inlier_mask=inliers, reproj_error_px=0.0, line_score=float(score), line_ok=True,
    )
    return cal
