"""Anti-cooldown visual descriptor & vectorized icon matching engine."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def load_image_unicode(path: str | Path) -> Optional[np.ndarray]:
    """Read an image safely from a Windows path that may contain Chinese characters."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def compute_icon_descriptor(
    img_bgr: np.ndarray,
    inner_crop: float = 0.08,
    aspect: str = "square",
) -> np.ndarray:
    """Compute a 416-dim L2-normalized descriptor robust to cooldown darkening & compression.

    Components:
      1. 16x16 zero-mean normalized grayscale layout (256 dims)
      2. 4x4 spatial cell x 8-bin Sobel gradient orientation histogram (128 dims)
         -> strongly invariant to brightness drop & grayscale cooldown overlays
      3. 4x4 spatial Lab chromaticity (a*, b*) layout (32 dims)
         -> preserves color composition under dimming
    """
    h, w = img_bgr.shape[:2]
    if inner_crop > 0 and h >= 16 and w >= 16:
        dy = int(round(h * inner_crop))
        dx = int(round(w * inner_crop))
        if h - 2 * dy >= 8 and w - 2 * dx >= 8:
            img_bgr = img_bgr[dy : h - dy, dx : w - dx]

    if aspect == "wide":
        size = (48, 28)
    else:
        size = (32, 32)

    resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)

    # 1. Normalized grayscale pattern (16x16 = 256)
    gray_full = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_small = cv2.resize(gray_full, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
    g_mean = float(gray_small.mean())
    g_std = float(gray_small.std()) + 1e-5
    gray_feat = (gray_small - g_mean) / g_std
    gray_norm = float(np.linalg.norm(gray_feat)) + 1e-6
    gray_feat = (gray_feat / gray_norm) * 0.48

    # 2. Spatial Sobel gradient orientation histogram (4x4 cells x 8 bins = 128)
    gx = cv2.Sobel(gray_full, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_full, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    bin_idx = np.clip(ang.astype(np.int32), 0, 7)

    gh, gw = gray_full.shape
    cell_h = gh // 4
    cell_w = gw // 4
    hog_parts = []
    for r in range(4):
        y0 = r * cell_h
        y1 = gh if r == 3 else (r + 1) * cell_h
        for c in range(4):
            x0 = c * cell_w
            x1 = gw if c == 3 else (c + 1) * cell_w
            cell_mag = mag[y0:y1, x0:x1].reshape(-1)
            cell_bin = bin_idx[y0:y1, x0:x1].reshape(-1)
            hist = np.bincount(cell_bin, weights=cell_mag, minlength=8).astype(np.float32)
            hog_parts.append(hist)
    hog_feat = np.concatenate(hog_parts)
    hog_norm = float(np.linalg.norm(hog_feat)) + 1e-6
    hog_feat = (hog_feat / hog_norm) * 0.56

    # 3. Spatial Lab chromaticity (a*, b*) (4x4 x 2 = 32)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab_small = cv2.resize(lab[:, :, 1:3], (4, 4), interpolation=cv2.INTER_AREA)
    ab_feat = (ab_small - 128.0).reshape(-1)
    ab_norm = float(np.linalg.norm(ab_feat)) + 1e-6
    # If patch is almost grayscale (e.g. cooldown / dead portrait), down-weight chroma softly
    chroma_strength = min(1.0, ab_norm / 40.0)
    ab_feat = (ab_feat / ab_norm) * (0.30 * chroma_strength)

    vec = np.concatenate([gray_feat, hog_feat, ab_feat]).astype(np.float32)
    norm = float(np.linalg.norm(vec)) + 1e-6
    return vec / norm


def compute_ability_zncc_descriptor(img_bgr: np.ndarray) -> np.ndarray:
    """Compute inner-75% BGR ZNCC descriptor for square Dota 2 ability icons.

    Trims 12.5% on every edge to exclude hotkey letters (top-left), mana costs (bottom-right),
    and golden/level-up frames, giving clean 1-to-1 ordered skill-bar matching.
    """
    resized = cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    inner = resized[4:28, 4:28].reshape(-1)
    inner = inner - float(inner.mean())
    norm = float(np.linalg.norm(inner)) + 1e-6
    return (inner / norm).astype(np.float32)


def compute_hero_face_zncc(img_bgr: np.ndarray) -> np.ndarray:
    """Compute face-focused BGR ZNCC descriptor for Dota 2 TopBar & hero portraits.

    Trims the top 12.5% (team player color bar) and bottom 25% (ult dot / shard / buyback badges)
    so recognition focuses strictly on the hero's face.
    """
    resized = cv2.resize(img_bgr, (36, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    inner = resized[3:18, 3:33].reshape(-1)
    inner = inner - float(inner.mean())
    norm = float(np.linalg.norm(inner)) + 1e-6
    return (inner / norm).astype(np.float32)


def compute_item_zncc_descriptor(img_bgr: np.ndarray, inner_crop: float = 0.10) -> np.ndarray:
    """Compute inner-cropped BGR zero-mean L2-normalized descriptor for 4:3 Dota 2 item icons.

    Significantly outperforms edge histograms on small 32x24 inventory slots and stays
    highly accurate even under hotkey/mana corner overlays and cooldown darkening.
    """
    resized = cv2.resize(img_bgr, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    dy = max(1, int(round(24 * inner_crop)))
    dx = max(1, int(round(32 * inner_crop)))
    inner = resized[dy : 24 - dy, dx : 32 - dx].reshape(-1)
    inner = inner - float(inner.mean())
    norm = float(np.linalg.norm(inner)) + 1e-6
    return (inner / norm).astype(np.float32)


def compute_cooldown_variant(img_bgr: np.ndarray) -> np.ndarray:
    """Synthesize a darkened/desaturated cooldown version of a clean icon for dual-indexing."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.25  # Desaturate
    hsv[:, :, 2] *= 0.45  # Darken
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class FeatureIndex:
    """Fast vectorized cosine-similarity index supporting multiple variants per item."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.matrix: Optional[np.ndarray] = None  # shape (N, D), unit-normalized float32

    @property
    def size(self) -> int:
        return len(self.keys)

    def build(self, entries: list[tuple[str, np.ndarray]]) -> None:
        if not entries:
            self.keys = []
            self.matrix = None
            return
        self.keys = [k for k, _ in entries]
        self.matrix = np.vstack([v for _, v in entries]).astype(np.float32)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        allowed_keys: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        """Return best unique (key, cosine_score) pairs sorted descending."""
        if self.matrix is None or len(self.keys) == 0:
            return []
        scores = self.matrix @ query_vec
        best_per_key: dict[str, float] = {}
        for idx, score in enumerate(scores.tolist()):
            k = self.keys[idx]
            if allowed_keys is not None and k not in allowed_keys:
                continue
            prev = best_per_key.get(k)
            if prev is None or score > prev:
                best_per_key[k] = score
        ranked = sorted(best_per_key.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def save_npz(self, path: str | Path, use_fp16: bool = False) -> None:
        if self.matrix is None:
            return
        mat = self.matrix.astype(np.float16) if use_fp16 else self.matrix
        np.savez_compressed(
            str(path),
            keys=np.asarray(self.keys),
            matrix=mat,
        )

    def load_npz(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        try:
            data = np.load(str(p), allow_pickle=True)
            self.keys = [str(k) for k in data["keys"].tolist()]
            self.matrix = data["matrix"].astype(np.float32)
            return True
        except Exception:
            return False


def build_cd_occlusion_mask(
    qr_bgr: np.ndarray,
    *,
    mask_blue_sweep: bool = True,
    mask_dark_sweep: bool = False,
    mask_bottom_right: bool = False,
    mask_top_left: bool = False,
    diamond_mask: bool = False,
) -> np.ndarray:
    """Return boolean mask `bad` (True = occluded pixel to ignore) for cooldown radial-sweep & countdown digits.

    Masks out:
      1. Bright white countdown digits (e.g. '95', '133', '18') + their 5x5 black outline halo
      2. LoL cyan-blue radial clock-sweep pie sector + 3x3 clock-hand boundary (when covering 8%..82% of icon)
      3. Dota 2 / DBD dark shadow radial clock-sweep pie sector + 3x3 boundary (when bimodal dark/bright wedge exists)
      4. Outer 2px border + optional charge/hotkey corners / DBD diamond exterior
    """
    h, w = qr_bgr.shape[:2]
    qhsv = cv2.cvtColor(qr_bgr, cv2.COLOR_BGR2HSV)
    v_ch = qhsv[:, :, 2]
    s_ch = qhsv[:, :, 1]
    h_ch = qhsv[:, :, 0]

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)

    # 1. White countdown digits inside core interior + thick black outline halo
    y_m1, y_m2 = max(2, int(round(h * 0.12))), min(h - 2, int(round(h * 0.88)))
    x_m1, x_m2 = max(2, int(round(w * 0.10))), min(w - 2, int(round(w * 0.90)))
    white_core = np.zeros((h, w), dtype=bool)
    white_core[y_m1:y_m2, x_m1:x_m2] = (v_ch[y_m1:y_m2, x_m1:x_m2] > 140) & (s_ch[y_m1:y_m2, x_m1:x_m2] < 65)
    has_digits = int(white_core.sum()) >= max(6, int(round(h * w * 0.012)))
    bad = (cv2.dilate(white_core.astype(np.uint8), k5) > 0) if has_digits else np.zeros((h, w), dtype=bool)

    # 2. LoL cyan-blue radial clock-sweep sector (e.g. Summoner Spells D/F, Active Items, QWER on CD)
    if mask_blue_sweep:
        blue_cd = (h_ch >= 94) & (h_ch <= 118) & (s_ch >= 95) & (v_ch >= 55)
        blue_frac = float(blue_cd.mean())
        if 0.08 <= blue_frac <= 0.82:
            bad |= cv2.dilate(blue_cd.astype(np.uint8), k3) > 0

    # 3. Dark shadow radial clock-sweep sector (Dota 2 items/skills, DBD perks on radial cooldown)
    if mask_dark_sweep:
        dark_px = v_ch < 34
        bright_px = v_ch >= 68
        dark_frac = float(dark_px.mean())
        bright_frac = float(bright_px.mean())
        if 0.15 <= dark_frac <= 0.72 and (bright_frac >= 0.16 or has_digits):
            bad |= cv2.dilate(dark_px.astype(np.uint8), k3) > 0

    # 4. Outer frame + optional charge / hotkey / diamond corners
    bad[0:2, :] = True
    bad[-2:, :] = True
    bad[:, 0:2] = True
    bad[:, -2:] = True
    if mask_bottom_right:
        bad[int(round(h * 0.62)) :, int(round(w * 0.58)) :] = True
    if mask_top_left:
        bad[: int(round(h * 0.24)), : int(round(w * 0.24))] = True
    if diamond_mask:
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        bad |= (np.abs(xx - cx) / max(1.0, w * 0.44) + np.abs(yy - cy) / max(1.0, h * 0.44)) > 1.0

    return bad


class MaskedCooldownBank:
    """Fast vectorized Visible-Pixel Masked RGB/Gray-ZNCC + Sobel matcher for heavily occluded cooldown icons.

    Recovers accurate identity even when 65%..85% of an icon is covered by a blue/dark radial clock-sweep
    and large white countdown numbers (e.g. LoL D/F Summoner Spells, Active Items, Dota 2 CD Items, DBD Perks).
    """

    def __init__(self, width: int = 32, height: int = 32) -> None:
        self.width = width
        self.height = height
        self.keys: list[str] = []
        self._key_to_idx: dict[str, int] = {}
        self.t_bgr: Optional[np.ndarray] = None   # (N, H, W, 3) float32
        self.t_gray: Optional[np.ndarray] = None  # (N, H, W) float32
        self.t_gx: Optional[np.ndarray] = None    # (N, H, W) float32
        self.t_gy: Optional[np.ndarray] = None    # (N, H, W) float32

    @property
    def size(self) -> int:
        return len(self.keys)

    def build_from_paths(self, entries: list[tuple[str, str | Path]]) -> None:
        keys: list[str] = []
        bgrs: list[np.ndarray] = []
        grays: list[np.ndarray] = []
        gxs: list[np.ndarray] = []
        gys: list[np.ndarray] = []
        for k, path in entries:
            ic = load_image_unicode(path)
            if ic is None:
                continue
            tr = cv2.resize(ic, (self.width, self.height), interpolation=cv2.INTER_AREA)
            tg = cv2.cvtColor(tr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            keys.append(str(k))
            bgrs.append(tr.astype(np.float32))
            grays.append(tg)
            gxs.append(cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3))
            gys.append(cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3))
        self.keys = keys
        self._key_to_idx = {k: i for i, k in enumerate(keys)}
        if keys:
            self.t_bgr = np.stack(bgrs, axis=0)
            self.t_gray = np.stack(grays, axis=0)
            self.t_gx = np.stack(gxs, axis=0)
            self.t_gy = np.stack(gys, axis=0)
        else:
            self.t_bgr = None
            self.t_gray = None
            self.t_gx = None
            self.t_gy = None

    def match_padded(
        self,
        padded_bgr: np.ndarray,
        pad_px: int,
        *,
        allowed_keys: Optional[set[str]] = None,
        preferred_key: Optional[str] = None,
        mask_blue_sweep: bool = True,
        mask_dark_sweep: bool = False,
        mask_bottom_right: bool = False,
        mask_top_left: bool = False,
        diamond_mask: bool = False,
        use_gray_only: bool = False,
        min_visible: int = 55,
        min_grad_norm: float = 80.0,
    ) -> tuple[str, float, float]:
        """Return (best_key, best_score, second_score) across micro-shifts using only unoccluded visible pixels."""
        if self.t_bgr is None or self.t_gray is None or self.t_gx is None or self.t_gy is None or not self.keys:
            return "", 0.0, 0.0

        ph, pw = padded_bgr.shape[:2]
        bw = pw - 2 * pad_px
        bh = ph - 2 * pad_px
        if bw < 10 or bh < 8:
            return "", 0.0, 0.0

        if allowed_keys is not None:
            row_idx = [i for i, k in enumerate(self.keys) if k in allowed_keys]
            if not row_idx:
                return "", 0.0, 0.0
            sel = np.array(row_idx, dtype=np.int32)
            T_BGR = self.t_bgr[sel]
            T_GRY = self.t_gray[sel]
            T_GX = self.t_gx[sel]
            T_GY = self.t_gy[sel]
            sub_keys = [self.keys[i] for i in row_idx]
        else:
            T_BGR = self.t_bgr
            T_GRY = self.t_gray
            T_GX = self.t_gx
            T_GY = self.t_gy
            sub_keys = self.keys

        n_cand = len(sub_keys)
        best_by_row = np.full(n_cand, -1.0, dtype=np.float32)

        if pad_px >= 2:
            s1 = max(1, pad_px // 2)
            shift_pairs = [
                (0, 0),
                (-s1, 0), (s1, 0), (0, -s1), (0, s1),
                (-s1, -s1), (s1, -s1), (-s1, s1), (s1, s1),
                (-pad_px, 0), (pad_px, 0), (0, -pad_px), (0, pad_px),
            ]
        elif pad_px == 1:
            shift_pairs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            shift_pairs = [(0, 0)]

        for dy, dx in shift_pairs:
            y1, x1 = pad_px + dy, pad_px + dx
            if y1 < 0 or x1 < 0 or y1 + bh > ph or x1 + bw > pw:
                continue
            sub = padded_bgr[y1 : y1 + bh, x1 : x1 + bw]
            qr = cv2.resize(sub, (self.width, self.height), interpolation=cv2.INTER_AREA)
            bad = build_cd_occlusion_mask(
                qr,
                mask_blue_sweep=mask_blue_sweep,
                mask_dark_sweep=mask_dark_sweep,
                mask_bottom_right=mask_bottom_right,
                mask_top_left=mask_top_left,
                diamond_mask=diamond_mask,
            )
            vm = ~bad
            n_vis = int(vm.sum())
            if n_vis < min_visible:
                continue

            qg = cv2.cvtColor(qr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            qgx = cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3)
            qgy = cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3)

            q_ed = np.concatenate([qgx[vm], qgy[vm]])
            q_ed_n = float(np.linalg.norm(q_ed))
            if q_ed_n < min_grad_norm:
                continue
            q_ed = q_ed / q_ed_n

            T_ed = np.concatenate([T_GX[:, vm], T_GY[:, vm]], axis=1)
            t_ed_n = np.linalg.norm(T_ed, axis=1) + 1e-6
            s_ed = (T_ed @ q_ed) / t_ed_n

            if use_gray_only:
                q_val = qg[vm]
                if float(q_val.std()) < 8.0:
                    continue
                q_val = q_val - float(q_val.mean())
                q_val = q_val / (float(np.linalg.norm(q_val)) + 1e-6)
                T_sub = T_GRY[:, vm]
                T_sub = T_sub - T_sub.mean(axis=1, keepdims=True)
                T_sub = T_sub / (np.linalg.norm(T_sub, axis=1, keepdims=True) + 1e-6)
                s_app = T_sub @ q_val
                sc = 0.50 * s_app + 0.50 * s_ed
            else:
                q_rgb = qr.astype(np.float32)[vm].ravel()
                if float(q_rgb.std()) < 8.0:
                    continue
                q_rgb = q_rgb - float(q_rgb.mean())
                q_rgb = q_rgb / (float(np.linalg.norm(q_rgb)) + 1e-6)
                T_sub = T_BGR[:, vm, :].reshape(n_cand, -1)
                T_sub = T_sub - T_sub.mean(axis=1, keepdims=True)
                T_sub = T_sub / (np.linalg.norm(T_sub, axis=1, keepdims=True) + 1e-6)
                s_app = T_sub @ q_rgb
                sc = 0.55 * s_app + 0.45 * s_ed

            best_by_row = np.maximum(best_by_row, sc)

        if preferred_key:
            for idx, k in enumerate(sub_keys):
                if k == preferred_key and best_by_row[idx] >= 0.28:
                    best_by_row[idx] += 0.12

        if n_cand == 0:
            return "", 0.0, 0.0
        best_idx = int(np.argmax(best_by_row))
        best_sc = float(best_by_row[best_idx])
        if best_sc <= 0.0:
            return "", 0.0, 0.0
        second_sc = 0.0
        if n_cand > 1:
            tmp = best_by_row.copy()
            tmp[best_idx] = -1.0
            second_sc = max(0.0, float(tmp.max()))
        return sub_keys[best_idx], min(0.99, best_sc), min(0.99, second_sc)


def upscale_sharpen_icon(
    patch_bgr: np.ndarray,
    min_side: int = 64,
    amount: float = 0.42,
) -> np.ndarray:
    """Hue-preserving Lanczos4 upscale + gentle Unsharp Mask clarity boost for small/blurry stream icons.

    Unlike aggressive CLAHE (which alters brightness curves vs unenhanced template indices), gentle
    Lanczos4 + Unsharp Mask restores crisp edge details on compressed 24..56px HUD icons while staying
    100% compatible with standard RGB+Sobel / ZNCC template libraries!
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return patch_bgr
    h, w = patch_bgr.shape[:2]
    if h < 10 or w < 10:
        return patch_bgr
    small = min(h, w)
    if small < min_side:
        sc = float(min_side) / float(small)
        img = cv2.resize(
            patch_bgr,
            (max(12, int(round(w * sc))), max(12, int(round(h * sc)))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        img = patch_bgr
    if amount <= 0.0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


class SlotDeltaCache:
    """Ultra-fast per-slot dirty-region cache (~0.04ms/slot) for 250ms real-time HUD recognition.

    For each anchored HUD slot (item, ability, topbar hero, perk, trait, augment, card, weapon):
    - Strips the outer 8% bezel/background rim and computes a compact 16x16 BGR fingerprint
    - If pixels have NOT meaningfully changed (low MAD + high zero-mean cosine) AND the cached result
      had solid confidence (or was a confirmed empty slot), returns the cached result in ~0.04ms with
      ZERO vector search / template matching / OCR!
    - If ANY slot changes (new item, cooldown sweep, hero swap, D-roll, weapon switch), ONLY that dirty
      slot is re-matched immediately on the current 250ms tick!
    - Automatically guards against stale locks with a safety TTL (`max_hits`, default 40 ticks ~ 10s)
      and full `clear()` on viewport / anchor / mode changes.
    """

    def __init__(self, fp_size: int = 16, inner_crop: float = 0.08, max_hits: int = 40) -> None:
        self._fp_size = fp_size
        self._inner_crop = inner_crop
        self._max_hits = max_hits
        # key -> (fp_raw_f32, fp_norm_f32, rect_tuple, value, conf, hit_count)
        self._entries: dict[str, tuple[np.ndarray, np.ndarray, Optional[tuple[int, int, int, int]], object, float, int]] = {}

    def clear(self) -> None:
        self._entries.clear()

    def invalidate(self, key: str) -> None:
        self._entries.pop(key, None)

    def invalidate_prefix(self, prefix: str) -> None:
        for k in [k for k in self._entries if k.startswith(prefix)]:
            self._entries.pop(k, None)

    def _fingerprint(self, patch_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = patch_bgr.shape[:2]
        if self._inner_crop > 0.0 and h >= 14 and w >= 14:
            dy = int(round(h * self._inner_crop))
            dx = int(round(w * self._inner_crop))
            if h - 2 * dy >= 8 and w - 2 * dx >= 8:
                patch_bgr = patch_bgr[dy : h - dy, dx : w - dx]
        raw = cv2.resize(
            patch_bgr, (self._fp_size, self._fp_size), interpolation=cv2.INTER_AREA
        ).astype(np.float32).ravel()
        zm = raw - float(raw.mean())
        n = float(np.linalg.norm(zm))
        norm = (zm / n) if n > 1e-4 else np.zeros_like(zm)
        return raw, norm

    @staticmethod
    def _rect_tuple(rect: object) -> Optional[tuple[int, int, int, int]]:
        if rect is None:
            return None
        return (int(rect.x), int(rect.y), int(rect.w), int(rect.h))

    @staticmethod
    def _same_rect(
        a: Optional[tuple[int, int, int, int]],
        b: Optional[tuple[int, int, int, int]],
        tol: int = 2,
    ) -> bool:
        if a is None or b is None:
            return a == b
        return (
            abs(a[0] - b[0]) <= tol
            and abs(a[1] - b[1]) <= tol
            and abs(a[2] - b[2]) <= tol
            and abs(a[3] - b[3]) <= tol
        )

    def get(
        self,
        key: str,
        patch_bgr: Optional[np.ndarray],
        rect: object = None,
        *,
        mad_thr: float = 6.5,
        cos_thr: float = 0.965,
        min_lock_conf: float = 0.56,
        allow_none_lock: bool = True,
    ) -> tuple[bool, object]:
        """Check whether slot `key` is unchanged. Returns `(is_hit, cached_value)`."""
        if patch_bgr is None or patch_bgr.size == 0:
            return False, None
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        prev_raw, prev_norm, prev_rect, val, conf, hits = entry
        # Cap cached replay to at most 8 ticks (~2s) so every slot periodically gets a clean fresh re-verification!
        if hits >= min(self._max_hits, 8):
            return False, None
        if val is None and not allow_none_lock:
            return False, None
        # Only cache-lock genuinely high-confidence matches (>= 0.72); uncertain/occluded slots always re-verify fresh!
        if val is not None and conf < max(min_lock_conf, 0.72):
            return False, None
        cur_rect = self._rect_tuple(rect)
        if not self._same_rect(prev_rect, cur_rect):
            return False, None

        cur_raw, cur_norm = self._fingerprint(patch_bgr)
        # Never lock `None` onto a textured icon patch (only genuinely flat dark empty slots std < 12.0!)
        if val is None and float(cur_raw.std()) >= 12.0:
            return False, None
        mad = float(np.abs(cur_raw - prev_raw).mean())
        if mad > mad_thr:
            return False, None
        # For non-flat slots (real icons), also verify structural cosine similarity so icon swaps NEVER collide!
        if float(cur_raw.std()) >= 10.0 and float(prev_raw.std()) >= 10.0:
            cos = float(np.dot(cur_norm, prev_norm))
            if cos < cos_thr:
                return False, None
        self._entries[key] = (prev_raw, prev_norm, prev_rect, val, conf, hits + 1)
        return True, val

    def put(
        self,
        key: str,
        patch_bgr: Optional[np.ndarray],
        value: object,
        confidence: float = 1.0,
        rect: object = None,
    ) -> None:
        if patch_bgr is None or patch_bgr.size == 0:
            return
        raw, norm = self._fingerprint(patch_bgr)
        self._entries[key] = (raw, norm, self._rect_tuple(rect), value, float(confidence), 0)
