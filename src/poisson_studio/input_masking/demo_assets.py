"""Self-contained procedural high-contrast demo pairs for Module 1 & Poisson demos."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from poisson_studio.contracts import ImageAsset, PlacementTransform
from poisson_studio.input_masking.compositor import compute_default_center_transform
from poisson_studio.input_masking.io_utils import load_image_rgb


@dataclass(frozen=True)
class DemoPair:
    """Bundled source/target test pair with a pre-computed starter mask."""

    id: str
    title: str
    subtitle: str
    description: str
    source_asset: ImageAsset
    target_asset: ImageAsset
    starter_mask: np.ndarray
    default_transform: PlacementTransform


_DEMO_META: list[dict[str, str]] = [
    {
        "id": "sunset_balloon",
        "title": "Sunset balloon -> twilight lake",
        "subtitle": "Warm amber sky onto cool indigo alpine twilight",
        "description": (
            "A crimson-and-gold hot-air balloon shot against a warm sunset, positioned over "
            "a deep blue twilight mountain lake. Highlights dramatic illumination mismatch."
        ),
    },
    {
        "id": "golden_emblem",
        "title": "Golden medallion -> cyan blueprint",
        "subtitle": "Embossed parchment seal onto technical dark grid",
        "description": (
            "An embossed brass medallion on warm cream parchment placed onto a cool slate "
            "architectural blueprint—ideal for inspecting sharp boundary continuity."
        ),
    },
    {
        "id": "coral_lighthouse",
        "title": "Sunlit lighthouse -> misty coast",
        "subtitle": "Bright sunlit tower onto overcast emerald horizon",
        "description": (
            "A warm coral-and-ivory lighthouse tower against golden daylight skies placed "
            "onto a misty teal coastline to test vertical structure blending."
        ),
    },
]


def list_demo_pairs() -> list[dict[str, str]]:
    """Return metadata for all bundled demo pairs."""
    return [dict(item) for item in _DEMO_META]


def _make_vertical_gradient(
    height: int,
    width: int,
    stops: list[tuple[float, tuple[int, int, int]]],
) -> np.ndarray:
    """Generate a smooth multi-stop vertical RGB gradient."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    img = np.zeros((height, width, 3), dtype=np.float32)
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        band = (y >= t0) & (y <= t1)
        if not np.any(band):
            continue
        alpha = (y[band] - t0) / max(1e-6, (t1 - t0))
        color = (1.0 - alpha[:, None]) * np.array(c0, dtype=np.float32) + alpha[:, None] * np.array(
            c1, dtype=np.float32
        )
        img[band, :, :] = color[:, None, :]
    return np.clip(img, 0, 255).astype(np.uint8)


def _generate_sunset_balloon() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    # --- Source: Warm sunset sky + striped hot-air balloon (420x420) ---
    sh, sw = 420, 420
    src = _make_vertical_gradient(
        sh,
        sw,
        [
            (0.0, (255, 134, 66)),
            (0.5, (255, 186, 102)),
            (1.0, (254, 224, 152)),
        ],
    )
    # Soft warm sunlit clouds
    for cx, cy, rx, ry, intensity in [
        (90, 110, 85, 22, 0.25),
        (330, 145, 95, 26, 0.22),
        (170, 340, 120, 24, 0.18),
    ]:
        overlay = src.copy()
        cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (255, 242, 214), -1, cv2.LINE_AA)
        src = cv2.addWeighted(overlay, intensity, src, 1.0 - intensity, 0)

    # Draw balloon envelope + gores + specular shading
    cx, cy = 210, 175
    rx, ry = 104, 118
    mask_u8 = np.zeros((sh, sw), dtype=np.uint8)

    # Envelope base + tapered neck
    cv2.ellipse(mask_u8, (cx, cy), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    neck_pts = np.array(
        [[cx - 56, cy + 72], [cx + 56, cy + 72], [cx + 26, cy + 128], [cx - 26, cy + 128]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask_u8, [neck_pts], 255, cv2.LINE_AA)

    envelope_mask = mask_u8 > 127
    yy, xx = np.mgrid[:sh, :sw]
    nx = (xx - cx) / float(rx)
    ny = (yy - cy) / float(ry)

    # Curved vertical stripe bands + spherical lighting
    stripe_phase = np.sin(nx * 10.5)
    base_col = np.zeros((sh, sw, 3), dtype=np.float32)
    red_band = stripe_phase >= 0
    base_col[red_band] = np.array([214, 48, 49], dtype=np.float32)
    base_col[~red_band] = np.array([249, 202, 36], dtype=np.float32)

    # Equatorial navy decorative chevron band
    eq_band = np.abs(ny - 0.08 + 0.08 * np.sin(nx * 18.0)) < 0.14
    base_col[eq_band] = np.array([34, 47, 92], dtype=np.float32)

    # Spherical shading (sun from upper-left)
    r2 = np.clip(nx**2 + ny**2, 0.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - 0.85 * r2, 0.05, 1.0))
    light = np.clip(0.55 + 0.55 * (-0.45 * nx - 0.35 * ny + 0.82 * nz), 0.32, 1.18)
    shaded = np.clip(base_col * light[:, :, None], 0, 255).astype(np.uint8)
    src[envelope_mask] = shaded[envelope_mask]

    # Suspension cables & wicker basket
    cv2.line(src, (cx - 22, cy + 126), (cx - 16, cy + 162), (72, 48, 30), 2, cv2.LINE_AA)
    cv2.line(src, (cx + 22, cy + 126), (cx + 16, cy + 162), (72, 48, 30), 2, cv2.LINE_AA)
    cv2.line(src, (cx, cy + 128), (cx, cy + 162), (72, 48, 30), 2, cv2.LINE_AA)
    cv2.rectangle(src, (cx - 22, cy + 160), (cx + 22, cy + 194), (138, 86, 42), -1)
    cv2.rectangle(src, (cx - 24, cy + 157), (cx + 24, cy + 165), (104, 62, 28), -1)
    for gy in range(cy + 168, cy + 194, 6):
        cv2.line(src, (cx - 21, gy), (cx + 21, gy), (96, 58, 28), 1)

    # Starter mask covers balloon + slight natural halo margin (great for Poisson blending)
    cv2.line(mask_u8, (cx - 22, cy + 126), (cx - 16, cy + 162), 255, 8)
    cv2.line(mask_u8, (cx + 22, cy + 126), (cx + 16, cy + 162), 255, 8)
    cv2.rectangle(mask_u8, (cx - 26, cy + 155), (cx + 26, cy + 196), 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
    starter_mask = mask_u8 > 127

    # --- Target: Cool twilight alpine sky & reflective lake (560x390) ---
    th, tw = 390, 560
    tgt = _make_vertical_gradient(
        th,
        tw,
        [
            (0.0, (12, 24, 58)),
            (0.45, (28, 56, 108)),
            (0.66, (66, 108, 152)),
            (0.68, (22, 44, 78)),
            (1.0, (10, 22, 48)),
        ],
    )
    # Subtle stars in upper twilight sky
    for _ in range(55):
        sx = int(rng.integers(10, tw - 10))
        sy = int(rng.integers(8, int(th * 0.42)))
        b = int(rng.integers(170, 255))
        cv2.circle(tgt, (sx, sy), int(rng.choice([1, 1, 1, 2])), (b, b, 255), -1)

    # Distant cool mountain silhouettes
    far_ridge = np.array(
        [
            [0, 265],
            [70, 198],
            [140, 232],
            [225, 172],
            [315, 224],
            [410, 165],
            [495, 212],
            [tw, 188],
            [tw, 268],
            [0, 268],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(tgt, [far_ridge], (26, 46, 84), cv2.LINE_AA)
    near_ridge = np.array(
        [
            [0, 268],
            [95, 225],
            [195, 248],
            [290, 206],
            [380, 244],
            [470, 214],
            [tw, 246],
            [tw, 270],
            [0, 270],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(tgt, [near_ridge], (16, 30, 58), cv2.LINE_AA)

    # Gentle water ripples on the lake
    for ry_pos in range(274, th, 7):
        ripple_len = int(rng.integers(25, 95))
        rx_pos = int(rng.integers(0, tw - ripple_len))
        cv2.line(tgt, (rx_pos, ry_pos), (rx_pos + ripple_len, ry_pos), (52, 86, 128), 1)

    # Soft crescent moon on upper right
    cv2.circle(tgt, (476, 68), 22, (230, 238, 252), -1, cv2.LINE_AA)
    cv2.circle(tgt, (466, 63), 19, (18, 35, 76), -1, cv2.LINE_AA)

    return src, tgt, starter_mask


def _generate_golden_emblem() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(108)
    # --- Source: Warm parchment with embossed golden circular seal (380x380) ---
    sh, sw = 380, 380
    src = _make_vertical_gradient(
        sh,
        sw,
        [(0.0, (245, 232, 204)), (1.0, (226, 206, 168))],
    )
    grain = rng.normal(0, 4.5, size=(sh, sw, 1)).astype(np.float32)
    src = np.clip(src.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    cx, cy = 190, 190
    outer_r = 108
    # Metallic brass disc with radial specular sheen
    yy, xx = np.mgrid[:sh, :sw]
    dx = (xx - cx) / float(outer_r)
    dy = (yy - cy) / float(outer_r)
    dist = np.sqrt(dx**2 + dy**2)

    disc = dist <= 1.0
    sheen = 0.72 + 0.35 * np.cos((dx + dy) * 2.1) - 0.18 * dist
    gold = np.stack(
        [
            np.clip(218 * sheen, 0, 255),
            np.clip(168 * sheen, 0, 255),
            np.clip(58 * sheen, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    src[disc] = gold[disc]

    # Embossed concentric rings & 8-point compass star
    cv2.circle(src, (cx, cy), outer_r, (142, 98, 24), 4, cv2.LINE_AA)
    cv2.circle(src, (cx, cy), outer_r - 14, (248, 214, 118), 3, cv2.LINE_AA)
    cv2.circle(src, (cx, cy), outer_r - 22, (132, 88, 20), 2, cv2.LINE_AA)

    star_pts = []
    for i in range(16):
        angle = i * np.pi / 8.0 - np.pi / 2.0
        r = 68 if i % 2 == 0 else 28
        star_pts.append([int(round(cx + r * np.cos(angle))), int(round(cy + r * np.sin(angle)))])
    cv2.fillPoly(src, [np.array(star_pts, dtype=np.int32)], (250, 224, 134), cv2.LINE_AA)
    cv2.polylines(src, [np.array(star_pts, dtype=np.int32)], True, (124, 82, 18), 2, cv2.LINE_AA)
    cv2.circle(src, (cx, cy), 14, (176, 122, 34), -1, cv2.LINE_AA)
    cv2.circle(src, (cx, cy), 8, (252, 232, 162), -1, cv2.LINE_AA)

    starter_mask = dist <= 1.12

    # --- Target: Cool dark cyan architectural blueprint (560x390) ---
    th, tw = 390, 560
    tgt = _make_vertical_gradient(
        th,
        tw,
        [(0.0, (14, 38, 62)), (0.5, (18, 52, 82)), (1.0, (12, 34, 56))],
    )
    # Fine & major blueprint grid
    for gx in range(0, tw, 20):
        col = (34, 88, 128) if gx % 100 == 0 else (24, 66, 98)
        cv2.line(tgt, (gx, 0), (gx, th), col, 1)
    for gy in range(0, th, 20):
        col = (34, 88, 128) if gy % 100 == 0 else (24, 66, 98)
        cv2.line(tgt, (0, gy), (tw, gy), col, 1)

    # Drafting border & technical circles
    cv2.rectangle(tgt, (18, 18), (tw - 18, th - 18), (82, 164, 214), 2)
    cv2.circle(tgt, (145, 195), 76, (62, 138, 184), 1, cv2.LINE_AA)
    cv2.circle(tgt, (425, 195), 92, (62, 138, 184), 1, cv2.LINE_AA)
    cv2.line(tgt, (40, 195), (tw - 40, 195), (48, 114, 156), 1)

    return src, tgt, starter_mask


def _generate_coral_lighthouse() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # --- Source: Bright warm sunlit lighthouse tower (380x420) ---
    sh, sw = 420, 380
    src = _make_vertical_gradient(
        sh,
        sw,
        [(0.0, (246, 206, 154)), (0.65, (254, 232, 194)), (1.0, (228, 196, 152))],
    )
    mask_u8 = np.zeros((sh, sw), dtype=np.uint8)
    cx = 190

    # Tapered tower stripes (white & coral red)
    bands = [
        (135, 182, 26, 32, (244, 240, 234)),
        (182, 232, 32, 38, (216, 76, 62)),
        (232, 282, 38, 44, (244, 240, 234)),
        (282, 336, 44, 52, (216, 76, 62)),
    ]
    for y0, y1, w0, w1, color in bands:
        poly = np.array(
            [[cx - w0, y0], [cx + w0, y0], [cx + w1, y1], [cx - w1, y1]],
            dtype=np.int32,
        )
        cv2.fillPoly(src, [poly], color, cv2.LINE_AA)
        cv2.fillPoly(mask_u8, [poly], 255, cv2.LINE_AA)

    # Lantern room, gallery deck, and dome
    cv2.rectangle(src, (cx - 34, 128), (cx + 34, 138), (58, 62, 72), -1)
    cv2.rectangle(src, (cx - 22, 96), (cx + 22, 128), (255, 244, 178), -1)
    cv2.rectangle(src, (cx - 22, 96), (cx + 22, 128), (52, 56, 66), 2)
    cv2.ellipse(src, (cx, 96), (25, 22), 0, 180, 360, (192, 58, 48), -1, cv2.LINE_AA)
    cv2.circle(src, (cx, 72), 4, (58, 62, 72), -1, cv2.LINE_AA)

    # Windows on tower
    cv2.rectangle(src, (cx - 7, 198), (cx + 7, 218), (48, 56, 68), -1)
    cv2.rectangle(src, (cx - 8, 250), (cx + 8, 270), (48, 56, 68), -1)

    # Include lantern + dome + soft margin in starter mask
    cv2.rectangle(mask_u8, (cx - 36, 94), (cx + 36, 138), 255, -1)
    cv2.ellipse(mask_u8, (cx, 96), (28, 26), 0, 180, 360, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    starter_mask = cv2.dilate(mask_u8, kernel, iterations=1) > 127

    # --- Target: Overcast misty emerald coastline (560x390) ---
    th, tw = 390, 560
    tgt = _make_vertical_gradient(
        th,
        tw,
        [
            (0.0, (74, 102, 108)),
            (0.55, (124, 152, 154)),
            (0.64, (148, 170, 168)),
            (0.65, (42, 82, 88)),
            (1.0, (24, 54, 62)),
        ],
    )
    # Rocky headland on the left & right
    headland = np.array(
        [[0, 290], [115, 246], [235, 258], [310, 294], [0, 315]],
        dtype=np.int32,
    )
    cv2.fillPoly(tgt, [headland], (38, 56, 54), cv2.LINE_AA)
    far_cliff = np.array(
        [[370, 255], [450, 232], [tw, 244], [tw, 264], [360, 264]],
        dtype=np.int32,
    )
    cv2.fillPoly(tgt, [far_cliff], (54, 78, 78), cv2.LINE_AA)

    # Misty horizontal sea bands
    for gy in range(268, th, 9):
        cv2.line(tgt, (0, gy), (tw, gy), (58, 102, 106), 1)

    return src, tgt, starter_mask


def load_demo_pair(pair_id: str, *, max_edge: int | None = 768) -> DemoPair:
    """Build and return one of the 3 bundled high-contrast demo pairs."""
    meta_map = {item["id"]: item for item in _DEMO_META}
    if pair_id not in meta_map:
        raise ValueError(f"Unknown demo pair id: {pair_id!r}. Valid ids: {list(meta_map)}")

    if pair_id == "sunset_balloon":
        src_rgb, tgt_rgb, starter_mask = _generate_sunset_balloon()
        default_scale = 0.65
    elif pair_id == "golden_emblem":
        src_rgb, tgt_rgb, starter_mask = _generate_golden_emblem()
        default_scale = 0.68
    else:
        src_rgb, tgt_rgb, starter_mask = _generate_coral_lighthouse()
        default_scale = 0.72

    source_asset = load_image_rgb(src_rgb, name=f"{pair_id}_source.png", max_edge=max_edge)
    target_asset = load_image_rgb(tgt_rgb, name=f"{pair_id}_target.png", max_edge=max_edge)

    # Rescale starter mask if source was downscaled
    if starter_mask.shape != (source_asset.height, source_asset.width):
        starter_mask = (
            cv2.resize(
                starter_mask.astype(np.uint8) * 255,
                (source_asset.width, source_asset.height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 127
        )

    default_transform = compute_default_center_transform(
        starter_mask,
        (target_asset.height, target_asset.width),
        scale=default_scale,
    )
    # Slightly lift balloon / lighthouse toward sky for aesthetic framing
    if pair_id == "sunset_balloon":
        default_transform = PlacementTransform(
            offset_x=default_transform.offset_x - 35,
            offset_y=max(-20, default_transform.offset_y - 42),
            scale=default_scale,
        )
    elif pair_id == "coral_lighthouse":
        default_transform = PlacementTransform(
            offset_x=default_transform.offset_x - 75,
            offset_y=default_transform.offset_y - 18,
            scale=default_scale,
        )

    meta = meta_map[pair_id]
    return DemoPair(
        id=meta["id"],
        title=meta["title"],
        subtitle=meta["subtitle"],
        description=meta["description"],
        source_asset=source_asset,
        target_asset=target_asset,
        starter_mask=starter_mask,
        default_transform=default_transform,
    )
