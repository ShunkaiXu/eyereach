"""The room: one wide picture built from the gimbal's sweep, plus a map of what is where.

No 3D. Every pixel of the room picture is a direction (pan, tilt) as seen from the gimbal,
which sits beside the patient's head, so the picture matches the patient's own view:
    x = (pan + 180) * px_per_deg        y = (tilt_top - tilt) * px_per_deg

Two layers of objects:
    fixed   window, door, TV, light... named once by a caregiver in setup. Never rescanned.
    moving  cup, phone, glasses... found by YOLO; re-checked at the usual spots, full scan if lost.
"""
import json
import math
import os
import threading
import time

import cv2
import numpy as np


def angdiff(a, b):
    return (a - b + 180) % 360 - 180


def warp_frame(img, pan, tilt, hfov, ppd, tilt_min, tilt_max, W, H):
    """Project a camera photo aimed at (pan, tilt) into room-picture pixels.
    Returns (row_start, row_end, column_indices, sample_bgr_float, centre_weight 0..1) or None."""
    fh, fw = img.shape[:2]
    f = (fw / 2) / math.tan(math.radians(hfov / 2))
    cx, cy = (fw - 1) / 2, (fh - 1) / 2
    vfov = 2 * math.degrees(math.atan((fh / 2) / f))
    t_hi = min(tilt_max, tilt + vfov / 2 + 4)
    t_lo = max(tilt_min, tilt - vfov / 2 - 4)
    worst = math.radians(min(80.0, max(abs(t_hi), abs(t_lo))))
    half = min(89.0, (hfov / 2 + 4) / max(0.25, math.cos(worst)))
    xs = np.arange(int(math.floor((pan - half + 180) * ppd)), int(math.ceil((pan + half + 180) * ppd)))
    ya = max(0, int(math.floor((tilt_max - t_hi) * ppd)))
    yb = min(H, int(math.ceil((tilt_max - t_lo) * ppd)))
    if yb <= ya or not len(xs):
        return None
    P = np.radians(xs / ppd - 180 - pan)[None, :]
    T = np.radians(tilt_max - np.arange(ya, yb) / ppd)[:, None]
    X, Y, Z = np.cos(T) * np.sin(P), np.sin(T) * np.ones_like(P), np.cos(T) * np.cos(P)
    c = math.radians(tilt)
    Yc = Y * math.cos(c) - Z * math.sin(c)
    Zc = Y * math.sin(c) + Z * math.cos(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (cx + f * X / Zc).astype(np.float32)
        v = (cy - f * Yc / Zc).astype(np.float32)
    valid = (Zc > 0.05) & (u >= 0) & (u <= fw - 1) & (v >= 0) & (v <= fh - 1)
    u[~valid], v[~valid] = -1, -1
    sample = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
    wu = np.clip(1 - np.abs(2 * u / (fw - 1) - 1), 0, 1)
    wv = np.clip(1 - np.abs(2 * v / (fh - 1) - 1), 0, 1)
    return ya, yb, xs % W, sample, (wu * wv * valid).astype(np.float32)


def fill_edges(img, covered):
    """Fill the uncovered top/bottom of each column by stretching its first/last real pixel, then soften."""
    out = img.copy()
    rows = np.arange(img.shape[0])[:, None]
    any_col = covered.any(axis=0)
    first = np.where(any_col, covered.argmax(axis=0), 0)
    last = np.where(any_col, img.shape[0] - 1 - covered[::-1].argmax(axis=0), img.shape[0] - 1)
    cols = np.arange(img.shape[1])
    top = rows < first[None, :]
    bot = rows > last[None, :]
    out[top] = np.broadcast_to(img[first, cols][None], img.shape)[top]
    out[bot] = np.broadcast_to(img[last, cols][None], img.shape)[bot]
    blurred = cv2.GaussianBlur(out, (0, 0), 6)
    fill = (top | bot)[..., None]
    return np.where(fill, blurred, out).astype(np.uint8)



# ====================================================================== high-quality stitch (after a scan)
# Camera model: pinhole, rotation only. A photo is (pan, tilt, roll, f). World direction of a pixel:
#   camera ray (x, y, 1) -> roll about the optical axis -> tilt about the horizontal axis -> pan about vertical.
# World axes: X right (pan +90), Y up, Z forward (pan 0).  pan = atan2(X, Z), tilt = asin(Y).

def cam_to_world(u, v, pan, tilt, roll, f, cx, cy):
    """Camera pixels -> unit world directions (..., 3). All angle args in degrees; arrays broadcast."""
    x = (np.asarray(u, np.float64) - cx) / f
    y = -(np.asarray(v, np.float64) - cy) / f
    z = np.ones_like(x)
    r, t, p = np.radians(roll), np.radians(tilt), np.radians(pan)
    x, y = x * np.cos(r) - y * np.sin(r), x * np.sin(r) + y * np.cos(r)
    y, z = y * np.cos(t) + z * np.sin(t), -y * np.sin(t) + z * np.cos(t)
    X, Z = x * np.cos(p) + z * np.sin(p), -x * np.sin(p) + z * np.cos(p)
    d = np.stack([X, y, Z], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def world_to_cam(X, Y, Z, pan, tilt, roll, f, cx, cy):
    """Unit world directions -> camera pixels (u, v, in_front)."""
    r, t, p = math.radians(roll), math.radians(tilt), math.radians(pan)
    x, z = X * math.cos(p) - Z * math.sin(p), X * math.sin(p) + Z * math.cos(p)
    y, z = Y * math.cos(t) - z * math.sin(t), Y * math.sin(t) + z * math.cos(t)
    x, y = x * math.cos(r) + y * math.sin(r), -x * math.sin(r) + y * math.cos(r)
    front = z > 0.05
    zs = np.where(front, z, 1.0)
    return cx + f * x / zs, cy - f * y / zs, front


def dir_to_angles(d):
    return np.degrees(np.arctan2(d[..., 0], d[..., 2])), np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))


class Rig:
    """Global camera/gimbal corrections shared by all photos of a scan:
    fs  focal scale (real field of view vs the nominal one)
    s, o  real tilt = s * commanded tilt + o  (servo scale / offset)
    r0  camera roll on its mount.
    The room picture stays in COMMANDED coordinates (x = (pan+180)*ppd, y = (tilt_max - tilt)*ppd), so
    clicking a pixel and sending its (pan, tilt) to the gimbal centres that pixel; the rig maps a picture
    row to the real elevation it shows."""
    def __init__(self):
        self.fs, self.s, self.o, self.r0 = 1.0, 1.0, 0.0, 0.0

    def true_tilt(self, c):
        return self.s * c + self.o

    def cmd_tilt(self, t):
        return (t - self.o) / self.s


class _Cam:
    def __init__(self, img, pan, tilt, hfov, rig=None):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.pan0, self.tilt0 = float(pan), float(tilt)        # commanded
        self.f0, self.cx, self.cy = Room.intrinsics(hfov, self.w, self.h)
        self.dpan = self.dtilt = self.roll = 0.0               # per-photo residual corrections
        self.rig = rig or Rig()

    @property
    def fs(self):
        return self.rig.fs

    @property
    def pose(self):
        """Real (pan, tilt, roll, f) of this photo."""
        g = self.rig
        return self.pan0 + self.dpan, g.true_tilt(self.tilt0) + self.dtilt, g.r0 + self.roll, self.f0 * g.fs

    def rays(self, u, v):
        p, t, r, f = self.pose
        return cam_to_world(u, v, p, t, r, f, self.cx, self.cy)

    def pixel_to_cmd(self, u, v):
        """Photo pixel -> room-picture (pan, tilt) in commanded coordinates."""
        P, T = dir_to_angles(self.rays(u, v))
        return P, self.rig.cmd_tilt(T)

    def project(self, d, margin=0.0):
        p, t, r, f = self.pose
        u, v, fr = world_to_cam(d[..., 0], d[..., 1], d[..., 2], p, t, r, f, self.cx, self.cy)
        ok = fr & (u >= -margin) & (u <= self.w - 1 + margin) & (v >= -margin) & (v <= self.h - 1 + margin)
        return u, v, ok

    def footprint(self):
        """(pan_lo, pan_hi, tilt_lo, tilt_hi) of the photo in picture coordinates, pan unwrapped round its centre."""
        n = 40
        s = np.linspace(0, 1, n)
        u = np.concatenate([s * (self.w - 1), s * (self.w - 1), np.zeros(n), np.full(n, self.w - 1.0)])
        v = np.concatenate([np.zeros(n), np.full(n, self.h - 1.0), s * (self.h - 1), s * (self.h - 1)])
        P, T = self.pixel_to_cmd(u, v)
        pc = self.pose[0]
        rel = (P - pc + 180) % 360 - 180
        return pc + rel.min(), pc + rel.max(), T.min(), T.max()


def _features(cams):
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
    feats = []
    for c in cams:
        g = cv2.cvtColor(c.img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(g, None)
        pts = np.float64([k.pt for k in kp]).reshape(-1, 2)
        feats.append((pts, des if des is not None else np.zeros((0, 128), np.float32)))
    return feats


def _match_pairs(cams, feats, max_per_pair=120, thresh_deg=1.0, min_inliers=12, seed=0, keep=None):
    """Feature matches between every overlapping pair, filtered by ratio test + RANSAC on the
    panorama displacement. Returns list of (i, j, pts_i, pts_j)."""
    rng = np.random.default_rng(seed)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    rays = [c.rays(p[:, 0], p[:, 1]) if len(p) else np.zeros((0, 3)) for c, (p, _) in zip(cams, feats)]
    pairs = []
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            if keep is not None and (i, j) not in keep:
                continue
            ai, aj = cams[i].pose, cams[j].pose
            di = cam_to_world(cams[i].cx, cams[i].cy, *ai, cams[i].cx, cams[i].cy)
            dj = cam_to_world(cams[j].cx, cams[j].cy, *aj, cams[j].cx, cams[j].cy)
            if math.degrees(math.acos(np.clip(np.dot(di, dj), -1, 1))) > 70:
                continue
            si = cams[j].project(rays[i], margin=30)[2]
            sj = cams[i].project(rays[j], margin=30)[2]
            if si.sum() < 10 or sj.sum() < 10:
                continue
            ii, jj = np.nonzero(si)[0], np.nonzero(sj)[0]
            knn = bf.knnMatch(feats[i][1][ii], feats[j][1][jj], k=2)
            good = [(ii[m[0].queryIdx], jj[m[0].trainIdx]) for m in knn
                    if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < min_inliers:
                continue
            gi, gj = np.array(good).T
            Pi, Ti = dir_to_angles(rays[i][gi])
            Pj, Tj = dir_to_angles(rays[j][gj])
            dx = ((Pi - Pj + 180) % 360 - 180) * np.cos(np.radians((Ti + Tj) / 2))
            dy = Ti - Tj
            best = None
            for k in rng.integers(0, len(dx), min(len(dx), 300)):
                inl = np.hypot(dx - dx[k], dy - dy[k]) < thresh_deg
                if best is None or inl.sum() > best.sum():
                    best = inl
            mx, my = np.median(dx[best]), np.median(dy[best])
            inl = np.hypot(dx - mx, dy - my) < thresh_deg
            if inl.sum() < min_inliers or inl.sum() < 0.2 * len(dx) or math.hypot(mx, my) > 8:
                continue
            sel = np.nonzero(inl)[0]
            if len(sel) > max_per_pair:
                sel = rng.choice(sel, max_per_pair, replace=False)
            pairs.append((i, j, feats[i][0][gi[sel]], feats[j][0][gj[sel]]))
    return pairs


def _bundle_adjust(cams, pairs, anchor, sigma_pan=1.5, sigma_tilt=1.5, sigma_roll=0.5,
                   sigma_f=0.2, sigma_s=0.2, sigma_o=4.0, sigma_r0=5.0, cap_deg=15.0, iters=15, init=None, center=None):
    """ONE least-squares problem over all matched pairs: per photo (dpan, dtilt, droll) + the rig
    (focal scale, tilt scale, tilt offset, mount roll). The anchor photo's pan/tilt are pinned; priors pull
    every correction towards 0 so errors can't accumulate round the 360. Huber-robust (parallax, people).
    init: (focal scale, tilt scale, tilt offset, roll) to start from; center: where the rig prior is centred
    (default nominal: 1, 1, 0, 0).
    Returns (rms_before_deg, rms_after_deg, median_before, median_after, truncated_cost)."""
    n = len(cams)
    rig = cams[0].rig
    ia = np.concatenate([np.full(len(a), i) for i, j, a, b in pairs])
    ib = np.concatenate([np.full(len(a), j) for i, j, a, b in pairs])
    ua = np.concatenate([a for i, j, a, b in pairs])
    ub = np.concatenate([b for i, j, a, b in pairs])
    pw = np.concatenate([np.full(len(a), math.sqrt(30.0 / max(30, len(a)))) for i, j, a, b in pairs])
    pan0 = np.array([c.pan0 for c in cams]); tilt0 = np.array([c.tilt0 for c in cams])
    f0 = np.array([c.f0 for c in cams]); cxs = np.array([c.cx for c in cams]); cys = np.array([c.cy for c in cams])
    NG = 4                                                   # log fs, s - 1, o, r0
    npar = 3 * n + NG
    sig_m = 0.1                                              # degrees: expected match accuracy

    def rays(th, ids, uv):
        q = th[:3 * n].reshape(n, 3)
        lf, ds, o, r0 = th[3 * n:]
        return cam_to_world(uv[:, 0], uv[:, 1], pan0[ids] + q[ids, 0], (1 + ds) * tilt0[ids] + o + q[ids, 1],
                            r0 + q[ids, 2], f0[ids] * math.exp(lf), cxs[ids], cys[ids])

    def errs(th):
        return np.degrees(np.linalg.norm(rays(th, ia, ua) - rays(th, ib, ub), axis=1))

    th = np.zeros(npar)
    e0 = errs(th)                                            # nominal geometry
    to_th = lambda r_: [math.log(r_[0]), r_[1] - 1, r_[2], r_[3]]
    if init is not None:
        th[3 * n:] = to_th(init)
    mu = np.zeros(npar)
    if center is not None:
        mu[3 * n:] = to_th(center)
    sig = np.concatenate([np.tile([sigma_pan, sigma_tilt, sigma_roll], n),
                          [sigma_f, sigma_s, sigma_o, sigma_r0]]).astype(np.float64)
    sig[3 * anchor:3 * anchor + 2] = 1e-4
    M = len(ia)
    rows = np.arange(M)
    eps = 1e-4
    for it in range(iters):
        RA, RB = rays(th, ia, ua), rays(th, ib, ub)
        r = (np.degrees(RA - RB) / sig_m).reshape(-1)
        J = np.zeros((3 * M, npar))
        for p in range(3 + NG):
            t2 = th.copy()
            if p < 3:
                t2[p:3 * n:3] += eps
            else:
                t2[3 * n + p - 3] += eps
            dA = np.degrees(rays(t2, ia, ua) - RA) / sig_m / eps
            dB = np.degrees(rays(t2, ib, ub) - RB) / sig_m / eps
            if p < 3:
                for c in range(3):
                    J[3 * rows + c, 3 * ia + p] = dA[:, c]
                    J[3 * rows + c, 3 * ib + p] = -dB[:, c]
            else:
                J[:, 3 * n + p - 3] = (dA - dB).reshape(-1)
        e = np.linalg.norm(r.reshape(M, 3), axis=1)        # in sigma units
        k = 3.0
        w = pw * np.where(e < k, 1.0, k / np.maximum(e, 1e-9))   # Huber
        W = np.repeat(w, 3)
        A = J.T @ (J * W[:, None]) + np.diag(1.0 / sig ** 2)
        g = J.T @ (W * r) + (th - mu) / sig ** 2
        step = -np.linalg.solve(A, g)
        th = th + step
        if np.abs(step).max() < 1e-5:
            break
    q = th[:3 * n].reshape(n, 3)
    q[:, :2] = np.clip(q[:, :2], -cap_deg, cap_deg)
    q[:, 2] = np.clip(q[:, 2], -3.0, 3.0)
    lf, ds, o, r0 = th[3 * n:]
    rig.fs = float(np.clip(math.exp(lf), 0.75, 1.35))
    rig.s = float(np.clip(1 + ds, 0.6, 1.3))
    rig.o = float(np.clip(o, -cap_deg, cap_deg))
    rig.r0 = float(np.clip(r0, -8, 8))
    th[3 * n:] = [math.log(rig.fs), rig.s - 1, rig.o, rig.r0]
    th[:3 * n] = q.reshape(-1)
    for c, (dp, dt, rl) in zip(cams, q):
        c.dpan, c.dtilt, c.roll = float(dp), float(dt), float(rl)
    e1 = errs(th)
    rms = lambda e: float(np.sqrt(np.mean(np.minimum(e, 3.0) ** 2)))
    return rms(e0), rms(e1), float(np.median(e0)), float(np.median(e1)), float(np.mean(np.minimum(e1, 1.0) ** 2))


def _overlap_score(cams, tilt_min, tilt_max, ppd=4):
    """Mean correlation of gradient magnitudes between every overlapping pair of photos, as placed."""
    W, H = int(360 * ppd), int(round((tilt_max - tilt_min) * ppd))
    G = []
    for c in cams:
        if not hasattr(c, "_g4"):
            g = cv2.GaussianBlur(cv2.cvtColor(c.img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.0)
            c._g4 = g
        lo, hi, _, _ = c.footprint()
        x0, x1 = int(math.floor((lo + 180) * ppd)), int(math.ceil((hi + 180) * ppd)) + 1
        w, ok, _, _ = _warp(c, c._g4, ppd, tilt_max, x0, x1, 0, H, 0)
        gm = np.hypot(cv2.Sobel(w, cv2.CV_32F, 1, 0), cv2.Sobel(w, cv2.CV_32F, 0, 1))
        cols = np.arange(x0, x1) % W
        G.append((cols, gm, cv2.erode(ok, np.ones((5, 5), np.uint8)) > 0))
    vals = []
    for i in range(len(cams)):
        ci, gi, vi = G[i]
        pos_i = np.full(W, -1); pos_i[ci] = np.arange(len(ci))
        for j in range(i + 1, len(cams)):
            cj, gj, vj = G[j]
            common = cj[pos_i[cj] >= 0]
            if len(common) < 4:
                continue
            pos_j = np.full(W, -1); pos_j[cj] = np.arange(len(cj))
            a, b = gi[:, pos_i[common]], gj[:, pos_j[common]]
            m = vi[:, pos_i[common]] & vj[:, pos_j[common]]
            if m.sum() < 200:
                continue
            a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
            vals.append(float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-9)))
    return float(np.mean(vals)) if vals else -1.0


def _warp(cam, img, ppd, tilt_max, x0, x1, y0, y1, x_origin, interp=cv2.INTER_LINEAR):
    """Warp a photo onto canvas columns x0..x1 (canvas x -> pan = (x - x_origin)/ppd - 180), rows y0..y1.
    Returns (warped, valid_mask uint8)."""
    P = (np.arange(x0, x1) - x_origin) / ppd - 180.0
    T = cam.rig.true_tilt(tilt_max - np.arange(y0, y1) / ppd)
    Pr, Tr = np.radians(P)[None, :], np.radians(T)[:, None]
    X, Y, Z = np.cos(Tr) * np.sin(Pr), np.sin(Tr) * np.ones_like(Pr), np.cos(Tr) * np.cos(Pr)
    u, v, ok = cam.project(np.stack(np.broadcast_arrays(X, Y, Z), -1))
    u = np.where(ok, u, -1).astype(np.float32)
    v = np.where(ok, v, -1).astype(np.float32)
    out = cv2.remap(img, u, v, interp, borderMode=cv2.BORDER_REFLECT)
    return out, ok.astype(np.uint8) * 255, u, v


def _exposure(cams, ppd, tilt_min, tilt_max, grid=(3, 5), per_pair=600, sigma_n=6.0, sigma_g=0.3,
              sigma_c=12.0, sigma_s=0.03, sigma_cs=4.0, seed=0):
    """Exposure model per photo: out = gain(x, y) * in + offset.
    gain: one luminance gain per block of the photo (in the photo's own coordinates, so it also absorbs
    vignetting), kept smooth; offset: a smooth additive term per block (lens glare / black level lifts the
    darks when the camera sees something bright). Same for all three channels, so no colour tints.
    Solved as one robust least-squares problem over sampled overlapping pixels, on a coarse 360-degree
    canvas with wrap-around. Returns (gain maps, offset maps (h, w) float32, block gains, block offsets)."""
    rng = np.random.default_rng(seed)
    W, H = int(360 * ppd), int(round((tilt_max - tilt_min) * ppd))
    gy, gx = grid
    nb = gy * gx
    n = len(cams)
    lum, bid, valid = [], [], []
    for k, c in enumerate(cams):
        g = cv2.cvtColor(c.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 2.0)                        # coarse canvas: avoid aliasing
        blk = (np.minimum(np.arange(c.h) * gy // c.h, gy - 1)[:, None] * gx +
               np.minimum(np.arange(c.w) * gx // c.w, gx - 1)[None, :]).astype(np.float32) + k * nb
        lo, hi, _, _ = c.footprint()
        x0, x1 = int(math.floor((lo + 180) * ppd)), int(math.ceil((hi + 180) * ppd))
        wl, ok, _, _ = _warp(c, g, ppd, tilt_max, x0, x1, 0, H, 0)
        wb, _, _, _ = _warp(c, blk, ppd, tilt_max, x0, x1, 0, H, 0, cv2.INTER_NEAREST)
        ok = cv2.erode(ok, np.ones((3, 3), np.uint8))
        L = np.zeros((H, W), np.float32); B = np.full((H, W), -1, np.int64); V = np.zeros((H, W), bool)
        cols = np.arange(x0, x1) % W
        L[:, cols], B[:, cols], V[:, cols] = wl, wb.astype(np.int64), ok > 0
        # skip edges (tiny misalignments there matter most) and clipped pixels
        gm = cv2.morphologyEx(L, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        lum.append(L); bid.append(B); valid.append(V & (L > 3) & (L < 245) & (gm < 25))
    nbt = n * nb
    nu = 2 * nbt                                  # block gains, then block offsets
    I, J_, XI, XJ = [], [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            m = valid[i] & valid[j]
            idx = np.flatnonzero(m)
            if len(idx) < 30:
                continue
            if len(idx) > per_pair:
                idx = rng.choice(idx, per_pair, replace=False)
            I.append(bid[i].flat[idx]); J_.append(bid[j].flat[idx])
            XI.append(lum[i].flat[idx]); XJ.append(lum[j].flat[idx])
    if not I:
        one = [np.ones((c.h, c.w), np.float32) for c in cams]
        return one, [o * 0 for o in one], np.ones((n, gy, gx)), np.zeros((n, gy, gx))
    I, J_, XI, XJ = map(np.concatenate, (I, J_, XI, XJ))
    S = len(I)
    # each sample row has 4 non-zeros: g_bi * x_i - g_bj * x_j + c_bi - c_bj = 0
    cols = np.stack([I, J_, nbt + I, nbt + J_])
    vals = np.stack([XI, -XJ, np.ones(S), -np.ones(S)]) / sigma_n
    # priors (gain -> 1, offset -> 0) and smoothness between neighbouring blocks of a photo
    wref = math.sqrt(max(1.0, S / nbt))
    P, prhs = [], []
    for a in range(nbt):
        r = np.zeros(nu); r[a] = wref / sigma_g; P.append(r); prhs.append(wref / sigma_g)
    for a in range(nbt):
        r = np.zeros(nu); r[nbt + a] = wref / sigma_c; P.append(r); prhs.append(0.0)
    for k in range(n):
        for y in range(gy):
            for x in range(gx):
                a = k * nb + y * gx + x
                for b in ([a + 1] if x + 1 < gx else []) + ([a + gx] if y + 1 < gy else []):
                    r = np.zeros(nu); r[a] = wref / sigma_s; r[b] = -wref / sigma_s; P.append(r); prhs.append(0.0)
                    r = np.zeros(nu); r[nbt + a] = wref / sigma_cs; r[nbt + b] = -wref / sigma_cs
                    P.append(r); prhs.append(0.0)
    P, prhs = np.array(P), np.array(prhs)
    w = np.ones(S)
    PtP, Ptr = P.T @ P, P.T @ prhs
    for it in range(4):                           # IRLS (Huber) against people / parallax / glare spots
        AtA = np.zeros(nu * nu)
        for p_ in range(4):
            for q_ in range(4):
                AtA += np.bincount(cols[p_] * nu + cols[q_], w ** 2 * vals[p_] * vals[q_], minlength=nu * nu)
        sol = np.linalg.solve(AtA.reshape(nu, nu) + PtP + 1e-9 * np.eye(nu), Ptr)
        e = np.abs((vals * sol[cols]).sum(0))
        w = np.where(e < 2.0, 1.0, np.sqrt(2.0 / np.maximum(e, 1e-9)))
    gains = np.clip(sol[:nbt], 0.5, 2.0).reshape(n, gy, gx).astype(np.float32)
    offs = np.clip(sol[nbt:], -60, 40).reshape(n, gy, gx).astype(np.float32)
    smooth = lambda grid_, c: cv2.GaussianBlur(cv2.resize(grid_, (c.w, c.h), interpolation=cv2.INTER_LINEAR),
                                               (0, 0), min(c.w, c.h) / 12)
    return [smooth(gains[k], c) for k, c in enumerate(cams)], [smooth(offs[k], c) for k, c in enumerate(cams)], gains, offs


def _apply_exposure(img, gain, off):
    """out = gain * in + offset (same for B, G, R: no tints). Near-white pixels are never pulled down to
    grey (a clipped highlight is at least as bright as it looks), brightened ones roll off softly."""
    x = cv2.GaussianBlur(img, (0, 0), 0.5).astype(np.float32)
    base = x * gain[..., None] + off[..., None]
    t = np.clip((x.max(axis=2, keepdims=True) - 200.0) / 55.0, 0, 1) ** 1.5
    return _soft_clip(base + t * np.maximum(x - base, 0))


def _soft_clip(x, knee=205.0):
    """Brightened highlights roll off smoothly towards 255 instead of clipping flat (never wraps)."""
    room_ = 255.0 - knee
    y = np.where(x > knee, knee + room_ * (1 - np.exp(-(x - knee) / room_)), x)
    return np.clip(y, 0, 255).astype(np.uint8)


def push_pull_fill(img, covered, wrap_x=True):
    """Fill uncovered pixels smoothly from their surroundings (pyramid push-pull). Covered pixels are kept."""
    pad = 64 if wrap_x else 0
    im = img.astype(np.float32)
    m = covered.astype(np.float32)
    if pad:
        im = np.concatenate([im[:, -pad:], im, im[:, :pad]], 1)
        m = np.concatenate([m[:, -pad:], m, m[:, :pad]], 1)
    levels = [(im * m[..., None], m)]
    while min(levels[-1][1].shape) > 8:
        a, b = levels[-1]
        levels.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    a, b = levels[-1]
    filled = a / np.maximum(b, 1e-6)[..., None]
    filled[b < 1e-6] = (a.reshape(-1, 3).sum(0) / max(b.sum(), 1e-6))
    for a, b in reversed(levels[:-1]):
        up = cv2.pyrUp(filled, dstsize=(b.shape[1], b.shape[0]))
        alpha = np.clip(b, 0, 1)[..., None]
        filled = a / np.maximum(b, 1e-6)[..., None] * alpha + up * (1 - alpha)
    if pad:
        filled = filled[:, pad:-pad]
    out = np.where(covered[..., None], img.astype(np.float32), filled)
    return np.clip(out, 0, 255).astype(np.uint8)


def stitch_hq(photos, ppd, tilt_min, tilt_max, refine=True, seam_scale=0.5, bands=7, log=print, prior_rig=None):
    """Professional-style stitch of [(img, pan, tilt, hfov), ...] into the fixed room canvas.
    1) global pose refinement from feature matches (bundle adjustment of small pan/tilt/roll + focal scale)
    2) block gain compensation  3) graph-cut seams  4) multi-band blending  5) push-pull fill of gaps.
    The pixel <-> direction mapping of the canvas is unchanged (x = (pan+180)*ppd, y = (tilt_max-tilt)*ppd).
    Returns (image uint8 HxWx3, cams, info)."""
    t0 = time.time()
    W, H = int(360 * ppd), int(round((tilt_max - tilt_min) * ppd))
    rig = Rig()
    cams = [_Cam(img, p, t, hf, rig) for img, p, t, hf in photos]
    info = {"n": len(cams)}
    if refine and len(cams) > 1:
        anchor = min(range(len(cams)), key=lambda k: (abs(cams[k].tilt0), abs(angdiff(cams[k].pan0, 0))))
        feats = _features(cams)
        pairs = _match_pairs(cams, feats)
        info["pairs"] = len(pairs)
        info["matches"] = int(sum(len(a) for _, _, a, _ in pairs))
        if len(pairs) >= len(cams) - 1:
            # The focal scale and the pan spacing trade off, and near people/objects can pull the fit into a
            # wrong valley, so solve from several starts (incl. the camera model of earlier scans) and keep the
            # one whose overlaps agree best photometrically (dense gradient correlation, not the matches).
            starts = [(f_, 1.0, 0.0, 0.0) for f_ in (1.0, 1.08, 1.16, 1.24)]
            soft = {}
            if prior_rig is not None:     # the rig is physical: lean (gently) on what earlier scans measured
                starts.insert(0, tuple(prior_rig))
                soft = dict(center=tuple(prior_rig), sigma_f=0.05, sigma_s=0.05, sigma_o=2.0, sigma_r0=1.0)
            best = None
            for st in starts:
                for c in cams:
                    c.dpan = c.dtilt = c.roll = 0.0
                res = _bundle_adjust(cams, pairs, anchor, init=st, **soft)
                st1 = (rig.fs, rig.s, rig.o, rig.r0)
                pairs2 = _match_pairs(cams, feats, thresh_deg=0.6)       # re-match with the refined poses
                n_p = len(pairs)
                if len(pairs2) >= len(cams) - 1:
                    for c in cams:
                        c.dpan = c.dtilt = c.roll = 0.0
                    res2 = _bundle_adjust(cams, pairs2, anchor, init=st1, **soft)
                    res, n_p = (res[0], res2[1], res[2], res2[3], res2[4]), len(pairs2)
                score = _overlap_score(cams, tilt_min, tilt_max)
                if best is None or score > best[0]:
                    best = (score, res, (rig.fs, rig.s, rig.o, rig.r0), [(c.dpan, c.dtilt, c.roll) for c in cams], n_p, st)
            score, res, st, q, n_p, st0 = best
            rig.fs, rig.s, rig.o, rig.r0 = st
            for c, q_ in zip(cams, q):
                c.dpan, c.dtilt, c.roll = q_
            info.update(pairs=n_p, overlap_score=round(score, 3), start=st0)
            info.update(rms_before=res[0], rms_after=res[1], med_before=res[2], med_after=res[3])
        info["t_geom"] = time.time() - t0
    # ---- exposure
    t1 = time.time()
    gmaps, omaps, gains, offs = _exposure(cams, 2.5, tilt_min, tilt_max)
    info["gain_range"] = (round(float(gains.min()), 3), round(float(gains.max()), 3))
    info["offset_range"] = (round(float(offs.min()), 1), round(float(offs.max()), 1))
    comp = [_apply_exposure(c.img, g, o) for c, g, o in zip(cams, gmaps, omaps)]
    info["t_gain"] = time.time() - t1
    # ---- warp onto an extended canvas (30 deg extra each side), duplicating photos across the wrap
    t1 = time.time()
    m = int(30 * ppd)
    Wx = W + 2 * m
    copies = []                                  # (photo index, x0, y0, warped, mask, centre weight)
    for k, c in enumerate(cams):
        lo, hi, tlo, thi = c.footprint()
        y0 = max(0, int(math.floor((tilt_max - thi) * ppd)))
        y1 = min(H, int(math.ceil((tilt_max - tlo) * ppd)) + 1)
        if y1 <= y0:
            continue
        for off in (-360, 0, 360):
            x0 = max(0, int(math.floor((lo + off + 180) * ppd)) + m)
            x1 = min(Wx, int(math.ceil((hi + off + 180) * ppd)) + m + 1)
            if x1 - x0 < 8:
                continue
            wimg, ok, u, v = _warp(c, comp[k], ppd, tilt_max, x0, x1, y0, y1, m)
            ok = cv2.erode(ok, np.ones((3, 3), np.uint8))
            if ok.sum() < 50 * 255:
                continue
            wc = (np.clip(1 - np.abs(2 * u / (c.w - 1) - 1), 0, 1) * np.clip(1 - np.abs(2 * v / (c.h - 1) - 1), 0, 1))
            copies.append((k, x0, y0, wimg, ok, wc * (ok > 0)))
    info["t_warp"] = time.time() - t1
    # ---- seams: graph cut on colour + gradient (at reduced scale for speed)
    t1 = time.time()
    s = seam_scale
    small = [cv2.resize(w, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32) for *_, w, _, _ in copies]
    smask = [cv2.UMat(cv2.resize(ok, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST)) for (*_, ok, _), sm in zip(copies, small)]
    corners = [(int(round(x0 * s)), int(round(y0 * s))) for _, x0, y0, *_ in copies]
    try:
        sf = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        smask = sf.find(small, corners, smask)
    except Exception as e:                       # fall back to the default seam finder
        log(f"[room] graph-cut seams failed ({e}); using Voronoi")
        smask = cv2.detail.VoronoiSeamFinder().find(small, corners, smask) if hasattr(cv2.detail, "VoronoiSeamFinder") else smask
    info["t_seam"] = time.time() - t1
    # label map on the extended canvas, then made periodic so both ends of the 360 deg picture agree
    t1 = time.time()
    label = np.full((H, Wx), -1, np.int32)
    bestw = np.zeros((H, Wx), np.float32)
    lab_seam = np.full((H, Wx), -1, np.int32)
    for ci, ((k, x0, y0, wimg, ok, wc), sm) in enumerate(zip(copies, smask)):
        h, w = ok.shape
        mk = cv2.resize(sm.get() if isinstance(sm, cv2.UMat) else sm, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        mk &= ok > 0
        reg = lab_seam[y0:y0 + h, x0:x0 + w]
        reg[mk & (reg < 0)] = k
        better = wc > bestw[y0:y0 + h, x0:x0 + w]
        label[y0:y0 + h, x0:x0 + w][better] = k
        bestw[y0:y0 + h, x0:x0 + w][better] = wc[better]
    covered_any = bestw > 0
    lab = np.where(lab_seam >= 0, lab_seam, label)
    lab[~covered_any] = -1
    # periodic: the cut for the labels goes through the middle of the level photo nearest pan -180
    lvl = [c for c in cams if abs(c.tilt0) < 5] or cams
    pc = min((c.pose[0] for c in lvl), key=lambda p: abs(angdiff(p, -180)))
    xa = int(round((((pc + 180) % 360 + 180) % 360 - 180) * ppd)) + m      # canvas x of that pan, in [m-W/2, m+W/2)
    xa = min(max(xa, 0), 2 * m)
    per = lab[:, xa:xa + W]
    idx = (np.arange(Wx) - xa) % W
    lab = per[:, idx]
    # ---- multi-band blending
    blender = cv2.detail_MultiBandBlender(0, bands)
    blender.prepare((0, 0, Wx, H))
    fed = np.zeros((H, Wx), bool)
    for k, x0, y0, wimg, ok, wc in copies:
        h, w = ok.shape
        mk = (lab[y0:y0 + h, x0:x0 + w] == k) & (ok > 0)
        if not mk.any():
            continue
        fed[y0:y0 + h, x0:x0 + w] |= mk
        blender.feed(wimg.astype(np.int16), mk.astype(np.uint8) * 255, (x0, y0))
    # anything covered but left unassigned (label pointed at a photo that doesn't reach here): best photo
    hole = covered_any & ~fed
    if hole.any():
        for k, x0, y0, wimg, ok, wc in copies:
            h, w = ok.shape
            mk = hole[y0:y0 + h, x0:x0 + w] & (label[y0:y0 + h, x0:x0 + w] == k) & (ok > 0)
            if mk.any():
                blender.feed(wimg.astype(np.int16), mk.astype(np.uint8) * 255, (x0, y0))
                fed[y0:y0 + h, x0:x0 + w] |= mk
    res, rmask = blender.blend(None, None)
    res = res.get() if isinstance(res, cv2.UMat) else res
    rmask = rmask.get() if isinstance(rmask, cv2.UMat) else rmask
    pano = np.clip(res[:, m:m + W].astype(np.float32), 0, 255)
    covered = (rmask[:, m:m + W] > 0) & fed[:, m:m + W]
    info["uncovered_pct"] = float(100 * (1 - covered.mean()))
    out = push_pull_fill(pano, covered)
    info["t_blend"] = time.time() - t1
    info["seam_label"] = lab[:, m:m + W]
    info["t_total"] = time.time() - t0
    return out, cams, info


class Room:
    def __init__(self, folder, px_per_deg=10, tilt_range=(-45, 20)):
        self.json_path = os.path.join(folder, "room.json")
        self.img_path = os.path.join(folder, "room.jpg")
        self.ppd = px_per_deg
        self.tilt_min, self.tilt_max = tilt_range
        self.W = int(360 * self.ppd)
        self.H = int((self.tilt_max - self.tilt_min) * self.ppd)
        self.fixed, self.moving, self.spots, self.phrases = [], [], [], []
        self.version, self.scanned_at = 0, None
        # Measured corrections for this camera (from calibrate_stitch.py) and seam sharpness
        self.cal = {"hfov": None, "tilt_scale": 1.0, "tilt_offset": 0.0}
        self.blend_power = 3.0
        # Camera/gimbal model measured by the last high-quality stitch (focal scale, tilt servo scale/offset,
        # mount roll). Used to map camera pixels to room-picture coordinates (see camera_to_room).
        self.rig = Rig()
        self.lock = threading.Lock()
        self._acc = self._wsum = None
        self._found = []
        self.load()

    # ------------------------------------------------------------ geometry
    def to_px(self, pan, tilt):
        return ((pan + 180) % 360) * self.ppd, (self.tilt_max - tilt) * self.ppd

    def to_angle(self, x, y):
        return x / self.ppd - 180, self.tilt_max - y / self.ppd

    # ------------------------------------------------------------ persistence
    def load(self):
        if not os.path.exists(self.json_path):
            return
        try:
            d = json.load(open(self.json_path))
            self.fixed = d.get("fixed", [])
            self.moving = d.get("moving", [])
            self.spots = d.get("spots", [])
            self.phrases = d.get("phrases", [])
            self.scanned_at = d.get("scanned_at")
            self.version = d.get("version", 0)
            r = d.get("camera_rig") or {}
            self.rig.fs, self.rig.s = float(r.get("focal_scale", 1.0)), float(r.get("tilt_scale", 1.0))
            self.rig.o, self.rig.r0 = float(r.get("tilt_offset", 0.0)), float(r.get("roll", 0.0))
        except Exception as e:
            print("[room] could not load room.json:", e)

    def save(self):
        d = {"version": self.version, "scanned_at": self.scanned_at, "px_per_deg": self.ppd,
             "pan_range": [-180, 180], "tilt_range": [self.tilt_min, self.tilt_max],
             "size": [self.W, self.H], "fixed": self.fixed, "moving": self.moving, "spots": self.spots,
             "phrases": self.phrases,
             "camera_rig": {"focal_scale": round(self.rig.fs, 4), "tilt_scale": round(self.rig.s, 4),
                            "tilt_offset": round(self.rig.o, 3), "roll": round(self.rig.r0, 3)}}
        tmp = self.json_path + ".tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        os.replace(tmp, self.json_path)

    def summary(self):
        return {"version": self.version, "scanned_at": self.scanned_at, "has_image": os.path.exists(self.img_path),
                "size": [self.W, self.H], "px_per_deg": self.ppd, "tilt_range": [self.tilt_min, self.tilt_max],
                "fixed": self.fixed, "moving": self.moving, "spots": self.spots, "phrases": self.phrases}

    # ------------------------------------------------------------ scanning
    def begin_scan(self, save_dir=None):
        """save_dir: keep every raw photo + its direction, so the picture can be rebuilt offline."""
        with self.lock:
            self._acc = np.zeros((self.H, self.W, 3), np.float32)
            self._wsum = np.zeros((self.H, self.W), np.float32)
            self._found = []
        self._save_dir, self._frames = save_dir, []
        self._imgs = []                       # (img, pan, tilt, hfov) for the aligned rebuild at the end
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    def corrected(self, hfov, tilt):
        """Apply the measured camera calibration: real field of view and real tilt angle."""
        return (self.cal.get("hfov") or hfov), tilt * self.cal.get("tilt_scale", 1.0) + self.cal.get("tilt_offset", 0.0)

    # ------------------------------------------------------------ camera model (pinhole, rotation only)
    def camera_to_room(self, u, v, pan, tilt, hfov, fw, fh):
        """Camera pixel (u, v) of a frame taken at commanded (pan, tilt) -> room-picture (pan, tilt), using the
        camera model measured by the last stitch (real field of view, tilt servo scale/offset, mount roll).
        Matches the picture exactly; pixel_to_angle is the plain nominal pinhole."""
        f0, cx, cy = self.intrinsics(hfov, fw, fh)
        g = self.rig
        d = cam_to_world(u, v, pan, g.true_tilt(tilt), g.r0, f0 * g.fs, cx, cy)
        P, T = dir_to_angles(d)
        return float(angdiff(P, 0)), float(g.cmd_tilt(T))

    @staticmethod
    def intrinsics(hfov, fw, fh):
        f = (fw / 2) / math.tan(math.radians(hfov / 2))
        return f, (fw - 1) / 2, (fh - 1) / 2

    @staticmethod
    def pixel_to_angle(u, v, pan, tilt, f, cx, cy):
        """Camera pixel -> room direction (pan, tilt) in degrees, for a camera aimed at (pan, tilt)."""
        xc, yc, zc = (u - cx) / f, -(v - cy) / f, 1.0
        c = math.radians(tilt)
        y = yc * math.cos(c) + zc * math.sin(c)
        z = -yc * math.sin(c) + zc * math.cos(c)
        return pan + math.degrees(math.atan2(xc, z)), math.degrees(math.atan2(y, math.hypot(xc, z)))

    def add_frame(self, jpeg_bytes, pan, tilt, hfov, frame_w, frame_h, items, friendly=lambda c: c, img=None):
        """Project one camera frame into the room picture (exact per-pixel directions) and collect its objects."""
        if img is None and jpeg_bytes:
            img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if getattr(self, "_save_dir", None) and jpeg_bytes:
            name = f"{len(self._frames):02d}_pan{pan:+.0f}_tilt{tilt:+.0f}.jpg"
            open(os.path.join(self._save_dir, name), "wb").write(jpeg_bytes)
            self._frames.append({"file": name, "pan": pan, "tilt": tilt, "hfov": hfov, "items": items})
        if img is not None:
            frame_h, frame_w = img.shape[:2]
            if self._acc is not None:
                self._imgs.append((img, pan, tilt, hfov))
        hfov, tilt = self.corrected(hfov, tilt)
        f, cx, cy = self.intrinsics(hfov, frame_w, frame_h)
        if img is not None and self._acc is not None:
            got = warp_frame(img, pan, tilt, hfov, self.ppd, self.tilt_min, self.tilt_max, self.W, self.H)
            if got is not None:
                ya, yb, cols, sample, wbase = got
                # Nearest-to-centre photo wins, with a narrow soft seam (high power = sharper seams, no ghosting)
                w = (wbase ** self.blend_power).astype(np.float32)
                with self.lock:
                    acc, ws = self._acc[ya:yb, cols], self._wsum[ya:yb, cols]
                    # match exposure to what's already there (the camera's auto-exposure changes per stop)
                    ov = (ws > 1e-3) & (w > 1e-3)
                    if ov.sum() > 400:
                        have = (acc[ov] / ws[ov, None]).mean()
                        new = sample[ov].mean() + 1e-3
                        sample = np.minimum(sample * float(np.clip(have / new, 0.85, 1.15) ** 0.5), 255)  # gentle, brightness only
                    self._acc[ya:yb, cols] = acc + sample * w[..., None]
                    self._wsum[ya:yb, cols] = ws + w
        for it in items:
            x1, y1, x2, y2 = it["box"]
            p1, t1 = self.pixel_to_angle(x1, y1, pan, tilt, f, cx, cy)
            p2, t2 = self.pixel_to_angle(x2, y2, pan, tilt, f, cx, cy)
            pc, tc = self.pixel_to_angle((x1 + x2) / 2, (y1 + y2) / 2, pan, tilt, f, cx, cy)
            fd = {"cls": it["cls"], "name": it.get("name") or friendly(it["cls"]), "conf": it.get("conf", 0),
                  "pan": round(pc, 1), "tilt": round(tc, 1),
                  "w": round(abs(p2 - p1), 1), "h": round(abs(t1 - t2), 1),
                  "center_dist": it.get("center_dist", 1.0),
                  # which scan photo + pixel box, so the pin can follow the refined photo pose later
                  "_frame": len(self._imgs) - 1 if (img is not None and self._acc is not None) else None,
                  "_box": (float(x1), float(y1), float(x2), float(y2))}
            if it.get("personal") or it.get("cls") == "personal":
                fd["personal"] = True
            self._found.append(fd)

    def rebuild_aligned(self, max_shift_deg=6.0):
        """High-quality rebuild of the room picture from the scan photos (see stitch_hq): global pose
        refinement from feature matches, block gain compensation, graph-cut seams, multi-band blending.
        Falls back to the simple greedy alignment if anything goes wrong.
        Returns the per-photo corrections [(dpan, dtilt), ...] in degrees."""
        if not getattr(self, "_imgs", None):
            return 0
        photos = [(img, pan) + tuple(reversed(self.corrected(hfov, tilt))) for img, pan, tilt, hfov in self._imgs]
        try:
            prev = self.rig
            prior = (prev.fs, prev.s, prev.o, prev.r0) if (prev.fs, prev.s, prev.o, prev.r0) != (1.0, 1.0, 0.0, 0.0) else None
            out, cams, info = stitch_hq(photos, self.ppd, self.tilt_min, self.tilt_max, prior_rig=prior)
        except Exception as e:
            print("[room] high-quality stitch failed, using the simple one:", e)
            self._cams = None
            return self._rebuild_simple(max_shift_deg)
        self._cams = cams
        self.rig = cams[0].rig
        self.stitch_info = {k: v for k, v in info.items() if k != "seam_label"}
        if "rms_before" in info:
            print(f"[room] stitched {info['n']} photos in {info['t_total']:.1f}s: {info['pairs']} pairs, "
                  f"match error {info['med_before']:.2f} -> {info['med_after']:.2f} deg (median), "
                  f"focal x{cams[0].fs:.3f}")
        with self.lock:
            self._acc = out.astype(np.float32)
            self._wsum = np.ones((self.H, self.W), np.float32)
        return [(round(c.dpan, 2), round(c.dtilt, 2)) for c in cams]

    def _rebuild_simple(self, max_shift_deg=8.0):
        """Rebuild the room picture from the scan photos, nudging each photo so its overlap with the
        photos already placed lines up (phase correlation). Level row first, then the rows above/below."""
        if not getattr(self, "_imgs", None):
            return 0
        order = sorted(range(len(self._imgs)), key=lambda i: (abs(self._imgs[i][2]), self._imgs[i][1]))
        acc = np.zeros((self.H, self.W, 3), np.float32)
        wsum = np.zeros((self.H, self.W), np.float32)
        lim = max_shift_deg * self.ppd
        shifts = []
        for k, i in enumerate(order):
            img, pan, tilt, hfov = self._imgs[i]
            hfov_c, tilt_c = self.corrected(hfov, tilt)
            got = warp_frame(img, pan, tilt_c, hfov_c, self.ppd, self.tilt_min, self.tilt_max, self.W, self.H)
            if got is None:
                continue
            ya, yb, cols, sample, wbase = got
            if k > 0:
                ws = wsum[ya:yb, cols]
                m = (ws > 1e-6) & (wbase > 0.05)
                if m.sum() > 1500:
                    ys, xs = np.nonzero(m)
                    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                    if y1 - y0 >= 16 and x1 - x0 >= 16:
                        have = acc[ya:yb, cols][y0:y1, x0:x1] / np.maximum(ws[y0:y1, x0:x1, None], 1e-6)
                        new = sample[y0:y1, x0:x1]
                        g1 = cv2.cvtColor(have.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        g2 = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        mm = m[y0:y1, x0:x1]
                        g1[~mm], g2[~mm] = g1[mm].mean(), g2[mm].mean()
                        win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
                        (dx, dy), resp = cv2.phaseCorrelate(g1, g2, win)
                        if resp > 0.03 and abs(dx) <= lim and abs(dy) <= lim and (abs(dx) > 0.5 or abs(dy) > 0.5):
                            # content of the new photo sits (dx, dy) px away from where it should: move it back
                            pan2, tilt2 = pan - dx / self.ppd, tilt_c + dy / self.ppd
                            got2 = warp_frame(img, pan2, tilt2, hfov_c, self.ppd, self.tilt_min, self.tilt_max,
                                              self.W, self.H)
                            # keep the nudge only if the overlap really matches better afterwards
                            if got2 is not None and self._overlap_ncc(acc, wsum, got2) > self._overlap_ncc(acc, wsum, got) + 0.02:
                                ya, yb, cols, sample, wbase = got2
                                shifts.append((round(dx / self.ppd, 2), round(dy / self.ppd, 2)))
            w = (wbase ** self.blend_power).astype(np.float32)
            a_, ws_ = acc[ya:yb, cols], wsum[ya:yb, cols]
            ov = (ws_ > 1e-6) & (w > 1e-3)
            if ov.sum() > 400:
                have_c = (a_[ov] / ws_[ov, None]).mean()
                new_c = sample[ov].mean() + 1e-3
                sample = np.minimum(sample * float(np.clip(have_c / new_c, 0.85, 1.15) ** 0.5), 255)
            acc[ya:yb, cols] = a_ + sample * w[..., None]
            wsum[ya:yb, cols] = ws_ + w
        with self.lock:
            self._acc, self._wsum = acc, wsum
        return shifts

    @staticmethod
    def _overlap_ncc(acc, wsum, got):
        ya, yb, cols, sample, wbase = got
        ws = wsum[ya:yb, cols]
        m = (ws > 1e-6) & (wbase > 0.05)
        if m.sum() < 500:
            return -1.0
        have = (acc[ya:yb, cols][m] / ws[m, None]).mean(axis=1)
        new = sample[m].mean(axis=1)
        a, b = have - have.mean(), new - new.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))

    def render(self):
        """Write the current room picture to room.jpg (works mid-scan, so the picture fills in live)."""
        with self.lock:
            if self._acc is None:
                return False
            ws = self._wsum[..., None]
            img = np.where(ws > 1e-9, self._acc / np.maximum(ws, 1e-12), 0)
        img = np.clip(img, 0, 255).astype(np.uint8)          # never wrap bright pixels round to dark
        img[self._wsum <= 1e-9] = (24, 21, 19)
        tmp = self.img_path + ".tmp.jpg"
        cv2.imwrite(tmp, img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        os.replace(tmp, self.img_path)
        self.version += 1
        return True

    def update_live(self, items, min_conf=0.55):
        """Keep the 'moving' layer up to date from live YOLO results. Returns True if anything changed."""
        changed, now = False, time.time()
        for it in items:
            if it.get("conf", 0) < min_conf:
                continue
            match = [o for o in self.moving if o["name"] == it["name"] and abs(angdiff(o["pan"], it["pan"])) < 15
                     and abs(o["tilt"] - it["tilt"]) < 15]
            if match:
                o = match[0]
                if abs(angdiff(o["pan"], it["pan"])) > 1.5 or abs(o["tilt"] - it["tilt"]) > 1.5:
                    o["pan"], o["tilt"], changed = it["pan"], it["tilt"], True
                o["seen"] = now
            else:   # something new appeared (or moved further than 15 degrees)
                self.moving.append({"id": f"m{int(now * 1000) % 10**8}", "name": it["name"], "cls": it["cls"],
                                    "pan": it["pan"], "tilt": it["tilt"], "w": 8, "h": 8, "conf": it["conf"], "seen": now})
                changed = True
        return changed

    def check_missing(self, pan, tilt, hfov, vfov, seen, now, after_s=4.0):
        """Age out moving objects: if the camera has been looking at where an object should be for
        `after_s` seconds without seeing it, it's gone. `seen` = list of (name, pan, tilt) seen now.
        Returns the names removed."""
        gone = []
        keep = []
        for o in self.moving:
            in_view = abs(angdiff(o["pan"], pan)) < hfov * 0.4 and abs(o["tilt"] - tilt) < vfov * 0.4
            here = any(n == o["name"] and abs(angdiff(p, o["pan"])) < 15 and abs(t - o["tilt"]) < 15 for n, p, t in seen)
            if in_view and not here:
                o.setdefault("missing_since", now)
                if now - o["missing_since"] >= after_s:
                    gone.append(o["name"])
                    continue
            else:
                o.pop("missing_since", None)
            keep.append(o)
        self.moving = keep
        return gone

    def clear_moving(self):
        n = len(self.moving)
        self.moving = []
        self.save()
        return n

    def add_spot(self, name, pan, tilt):
        sid = f"s{int(time.time() * 1000) % 10**9}"
        self.spots.append({"id": sid, "name": name, "pan": round(pan, 1), "tilt": round(tilt, 1)})
        self.save()
        return sid

    def remove_spot(self, sid):
        self.spots = [s for s in self.spots if s["id"] != sid]
        self.save()

    def finish_scan(self):
        """Merge what the sweep saw into the moving layer. The fixed layer is never touched."""
        try:
            shifts = self.rebuild_aligned()
        except Exception as e:
            shifts = None
            print("[room] alignment skipped:", e)
        cams = getattr(self, "_cams", None)
        if cams:   # move each pin with its photo's refined pose (same pixel, corrected direction)
            for fd in self._found:
                k = fd.get("_frame")
                if k is None or k >= len(cams):
                    continue
                x1, y1, x2, y2 = fd["_box"]
                d = cams[k].rays(np.array([(x1 + x2) / 2, x1, x2]), np.array([(y1 + y2) / 2, y1, y2]))
                P, T = dir_to_angles(d)
                T = cams[k].rig.cmd_tilt(T)
                fd["pan"], fd["tilt"] = round(float(angdiff(P[0], 0)), 1), round(float(T[0]), 1)
                fd["w"] = round(abs(float(angdiff(P[2], P[1]))), 1)
                fd["h"] = round(abs(float(T[1] - T[2])), 1)
        merged = []
        for f in sorted(self._found, key=lambda d: d["center_dist"]):   # most central view wins
            if not any(m["name"] == f["name"] and abs(angdiff(m["pan"], f["pan"])) < 12
                       and abs(m["tilt"] - f["tilt"]) < 12 for m in merged):
                merged.append(f)
        now = time.time()
        self.moving = [{"id": f"m{i + 1}", "name": f["name"], "cls": f["cls"], "pan": f["pan"],
                        "tilt": f["tilt"], "w": f["w"], "h": f["h"], "conf": round(f["conf"], 2), "seen": now,
                        **({"personal": True} if f.get("personal") else {})}
                       for i, f in enumerate(sorted(merged, key=lambda d: d["pan"]))]
        self.scanned_at = now
        if shifts:
            print(f"[room] aligned {len(shifts)} photos (typical nudge {np.median([abs(a) + abs(b) for a, b in shifts]):.1f} deg)")
        self.render()
        self.save()
        if getattr(self, "_save_dir", None):
            json.dump(self._frames, open(os.path.join(self._save_dir, "frames.json"), "w"), indent=1)
        return self.moving


def restitch(scan_dir, folder=None):
    """Rebuild room.jpg from a saved scan folder (no Pi needed). Keeps the object map as it is."""
    import yaml
    here = folder or os.path.dirname(os.path.abspath(__file__))
    rc = (yaml.safe_load(open(os.path.join(here, "config.yaml"))) or {}).get("room", {})
    room = Room(here, rc.get("px_per_deg", 10), tuple(rc.get("tilt_range", [-34, 34])))
    room.cal.update(rc.get("calibration") or {})
    room.begin_scan()
    for fr in json.load(open(os.path.join(scan_dir, "frames.json"))):
        img = cv2.imread(os.path.join(scan_dir, fr["file"]))
        room.add_frame(None, fr["pan"], fr["tilt"], fr["hfov"], 0, 0, [], img=img)
    shifts = room.rebuild_aligned()
    room.render()
    room.save()
    print(f"rebuilt {room.img_path} ({len(shifts)} photos nudged into line)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "restitch":
        restitch(sys.argv[2])
    else:
        print("usage: python room.py restitch scans/<folder>")
