"""Procedural car-dust texture generator and real-time optical compositor.

Project: Dusty
Designed & Developed by Kunal Sengar
"""

from __future__ import annotations

import time
import cv2
import numpy as np


DUST_BGR = (158.0, 171.0, 181.0)
DUST_OPACITY = 0.83
HAZE_STRENGTH = 0.68
GRAIN_AMOUNT = 0.22
STREAK_AMOUNT = 0.28
VIGNETTE_BOOST = 0.14


def _fractal_noise_2d(
    height: int,
    width: int,
    rng: np.random.Generator,
    octaves: tuple[tuple[int, float], ...] = ((6, 0.45), (14, 0.30), (32, 0.17), (72, 0.08)),
) -> np.ndarray:
    """Generate smooth multi-octave 2D noise in [0, 1] using bicubic upsampling."""
    acc = np.zeros((height, width), dtype=np.float32)
    weight_sum = 0.0
    for grid_res, weight in octaves:
        gh = max(2, grid_res)
        gw = max(2, int(round(grid_res * (width / max(1, height)))))
        low = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
        acc += up * weight
        weight_sum += weight
    acc /= max(weight_sum, 1e-6)
    min_v = float(acc.min())
    max_v = float(acc.max())
    if max_v - min_v > 1e-6:
        acc = (acc - min_v) / (max_v - min_v)
    return np.clip(acc, 0.0, 1.0)


def _rain_streaks_2d(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Create subtle vertical gravity/rain-drip streaks typical of dusty car windows."""
    cols_fine = rng.random((12, width), dtype=np.float32)
    cols_fine = cv2.GaussianBlur(cols_fine, (3, 1), 0)
    fine = cv2.resize(cols_fine, (width, height), interpolation=cv2.INTER_LINEAR)

    cols_broad = rng.random((4, max(4, width // 6)), dtype=np.float32)
    broad = cv2.resize(cols_broad, (width, height), interpolation=cv2.INTER_CUBIC)

    y_grad = np.linspace(0.75, 1.0, height, dtype=np.float32)[:, None]
    streaks = (0.65 * fine + 0.35 * broad) * y_grad
    return np.power(np.clip(streaks, 0.0, 1.0), 1.45)


class DustCanvas:
    """Manages the procedural dust layer, finger-wipe strokes, and wipe-and-redust sweep."""

    def __init__(self, height: int, width: int, seed: int | None = None) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"Canvas dimensions must be positive, got {width}x{height}.")

        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)

        # wipe_mask: 1.0 = untouched dust, 0.0 = wiped clean
        self.wipe_mask = np.ones((height, width), dtype=np.float32)
        self.ridge_map = np.zeros((height, width), dtype=np.float32)

        self._brush_noise = self._build_brush_noise()

        # Preallocated compositing buffers to avoid per-frame float allocations
        self._cam_f = np.empty((height, width, 3), dtype=np.float32)
        self._blur_f = np.empty((height, width, 3), dtype=np.float32)
        self._alpha_buf = np.empty((height, width), dtype=np.float32)
        self._haze_buf = np.empty((height, width), dtype=np.float32)
        self._inv_buf = np.empty((height, width), dtype=np.float32)

        # Wipe-and-redust sweep state
        self._sweep_active = False
        self._sweep_start = 0.0
        self._sweep_duration = 0.55
        self._sweep_last_x = 0
        self._next_dust_rgb: np.ndarray | None = None
        self._next_base_density: np.ndarray | None = None

        self.dust_rgb, self.base_density = self._generate_dust_textures()

    def _build_brush_noise(self) -> np.ndarray:
        n = self.rng.normal(1.0, 0.14, (128, 128)).astype(np.float32)
        n = cv2.GaussianBlur(n, (3, 3), 0)
        return np.clip(n, 0.65, 1.25)

    def _generate_dust_textures(self) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.height, self.width
        cloudy = _fractal_noise_2d(h, w, self.rng)
        streaks = _rain_streaks_2d(h, w, self.rng)

        grit = np.clip(self.rng.normal(0.5, 0.18, (h, w)).astype(np.float32), 0.0, 1.0)
        speckles = (self.rng.random((h, w), dtype=np.float32) > 0.988).astype(np.float32)
        speckles = cv2.GaussianBlur(speckles, (3, 3), 0)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(1, w - 1)) * 2.0 - 1.0
        ny = (yy / max(1, h - 1)) * 2.0 - 1.0
        radial = np.clip(np.sqrt(nx * nx * 0.75 + ny * ny * 0.95), 0.0, 1.3)
        vignette = np.clip((radial - 0.35) * VIGNETTE_BOOST, 0.0, 0.25)

        density = (
            0.70
            + 0.24 * (cloudy - 0.5)
            + STREAK_AMOUNT * (streaks - 0.35)
            + GRAIN_AMOUNT * (grit - 0.5)
            + 0.16 * speckles
            + vignette
        )
        base_density = np.clip(density * DUST_OPACITY, 0.18, 0.96).astype(np.float32)

        base_color = np.array(DUST_BGR, dtype=np.float32).reshape(1, 1, 3)
        tone_shift = (
            (cloudy - 0.5) * 26.0
            + (grit - 0.5) * 22.0
            - (streaks - 0.3) * 18.0
            + speckles * 35.0
        )[..., None]
        chroma_jitter = self.rng.normal(0.0, 5.5, (h, w, 3)).astype(np.float32)
        dust_rgb = np.clip(base_color + tone_shift + chroma_jitter, 25.0, 238.0)
        return dust_rgb, base_density

    @property
    def is_redusting(self) -> bool:
        return self._sweep_active

    def trigger_wipe_and_redust(self) -> None:
        """Start a left-to-right wipe sweep that clears existing art and lays fresh dust."""
        if self._sweep_active:
            return
        self._next_dust_rgb, self._next_base_density = self._generate_dust_textures()
        self._sweep_active = True
        self._sweep_start = time.perf_counter()
        self._sweep_last_x = 0

    def update_redust(self) -> None:
        """Advance the active wipe-and-redust sweep."""
        if not self._sweep_active:
            return

        t = (time.perf_counter() - self._sweep_start) / self._sweep_duration
        # Smooth ease-in-out progress across the full width
        clamped = min(1.0, max(0.0, t))
        eased = clamped * clamped * (3.0 - 2.0 * clamped)
        curr_x = int(round(eased * self.width))

        if curr_x > self._sweep_last_x and self._next_dust_rgb is not None and self._next_base_density is not None:
            x0 = self._sweep_last_x
            x1 = min(self.width, curr_x)
            self.wipe_mask[:, x0:x1] = 1.0
            self.ridge_map[:, x0:x1] = 0.0
            self.dust_rgb[:, x0:x1] = self._next_dust_rgb[:, x0:x1]
            self.base_density[:, x0:x1] = self._next_base_density[:, x0:x1]
            self._sweep_last_x = x1

        if t >= 1.0:
            self._sweep_active = False
            self._next_dust_rgb = None
            self._next_base_density = None

    def _stamp_circle(self, cx: int, cy: int, radius: int, strength: float) -> None:
        """Apply a soft organic finger-wipe stamp inside its bounding box."""
        r_outer = int(radius * 1.45) + 2
        x0 = max(0, cx - r_outer)
        y0 = max(0, cy - r_outer)
        x1 = min(self.width, cx + r_outer + 1)
        y1 = min(self.height, cy + r_outer + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
        norm_r = dist / max(1.0, float(radius))

        ny = np.arange(y0, y1) % 128
        nx = np.arange(x0, x1) % 128
        noise_patch = self._brush_noise[np.ix_(ny, nx)]
        noisy_r = norm_r / noise_patch

        wipe_profile = np.clip((noisy_r - 0.45) / 0.60, 0.0, 1.0)
        wipe_profile = wipe_profile * wipe_profile * (3.0 - 2.0 * wipe_profile)
        target_mask = 1.0 - strength * (1.0 - wipe_profile)

        roi_mask = self.wipe_mask[y0:y1, x0:x1]
        new_mask = np.minimum(roi_mask, target_mask)
        self.wipe_mask[y0:y1, x0:x1] = new_mask

        ridge_band = np.exp(-((norm_r - 1.12) ** 2) / (2.0 * 0.16 * 0.16)) * 0.20 * strength
        roi_ridge = self.ridge_map[y0:y1, x0:x1]
        updated_ridge = np.maximum(roi_ridge, ridge_band) * np.clip(new_mask * 1.25, 0.0, 1.0)
        self.ridge_map[y0:y1, x0:x1] = np.clip(updated_ridge, 0.0, 0.24)

    def wipe_stroke(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int],
        radius: int = 19,
        strength: float = 0.96,
    ) -> None:
        """Interpolate smooth stamps along p1 -> p2 so fast movement leaves continuous lines."""
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1
        dist = float(np.hypot(dx, dy))
        if dist < 1e-3:
            self._stamp_circle(x2, y2, radius=radius, strength=strength)
            return

        step = max(2.0, radius * 0.28)
        steps = max(1, int(np.ceil(dist / step)))
        for i in range(steps + 1):
            t = i / steps
            cx = int(round(x1 + dx * t))
            cy = int(round(y1 + dy * t))
            self._stamp_circle(cx, cy, radius=radius, strength=strength)

    def composite(self, cam_bgr: np.ndarray) -> np.ndarray:
        """Blend the live camera frame with frosted haze and the dust layer."""
        if cam_bgr.shape[0] != self.height or cam_bgr.shape[1] != self.width:
            cam_bgr = cv2.resize(cam_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        small = cv2.resize(cam_bgr, (max(1, self.width // 6), max(1, self.height // 6)), interpolation=cv2.INTER_AREA)
        small_blur = cv2.GaussianBlur(small, (9, 9), 0)
        blurred_bgr = cv2.resize(small_blur, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        np.multiply(self.base_density, self.wipe_mask, out=self._alpha_buf)
        self._alpha_buf += self.ridge_map
        np.clip(self._alpha_buf, 0.0, 0.97, out=self._alpha_buf)

        np.multiply(self.wipe_mask, HAZE_STRENGTH, out=self._haze_buf)
        np.clip(self._haze_buf, 0.0, 1.0, out=self._haze_buf)

        np.copyto(self._cam_f, cam_bgr, casting="unsafe")
        np.copyto(self._blur_f, blurred_bgr, casting="unsafe")

        self._blur_f -= self._cam_f
        self._blur_f *= self._haze_buf[..., None]
        self._cam_f += self._blur_f

        np.subtract(1.0, self._alpha_buf, out=self._inv_buf)
        self._cam_f *= self._inv_buf[..., None]
        np.multiply(self.dust_rgb, self._alpha_buf[..., None], out=self._blur_f)
        self._cam_f += self._blur_f
        np.clip(self._cam_f, 0.0, 255.0, out=self._cam_f)
        out = self._cam_f.astype(np.uint8)

        # Subtle clean-glass wipe band during active wipe-and-redust sweep
        if self._sweep_active and 0 < self._sweep_last_x < self.width:
            sx = self._sweep_last_x
            x0 = max(0, sx - 12)
            x1 = min(self.width, sx + 12)
            out[:, x0:x1] = cam_bgr[:, x0:x1]

        return out
