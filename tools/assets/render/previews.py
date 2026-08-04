"""Render lightweight stills, turntable GIFs, and SimReady thumbnails.

The renderer uses composed OpenUSD mesh points and a deterministic CPU
z-buffer, so it works without RTX, Hydra, or a display server. It is intended
for documentation and asset-browser previews, not photorealistic evaluation.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.common.paths import ASSET_MEDIA_ROOT  # noqa: E402


@dataclass(frozen=True)
class PreviewAsset:
    name: str
    label: str
    relative_path: str
    thumbnail_names: tuple[str, ...]
    default_color: tuple[int, int, int]


ASSETS = (
    PreviewAsset(
        "excavator",
        "MathWorks Excavator",
        "mathscavator9000/mathscavator9000_runtime.usd",
        ("mathscavator9000.usd.png", "mathscavator9000_runtime.usd.png"),
        (232, 176, 38),
    ),
    PreviewAsset(
        "haul_truck",
        "Rigged Komatsu Haul Truck",
        "komatsu_hd785/haul_truck_rigged.usda",
        ("haul_truck_kinematic.usd.png", "haul_truck_rigged.usda.png"),
        (236, 167, 31),
    ),
    PreviewAsset(
        "stone",
        "Training Stone",
        "props/stone_unit.usda",
        ("stone_unit.usda.png",),
        (112, 82, 60),
    ),
)

MATERIAL_COLORS = {
    "mainmat": (232, 164, 29),
    "ladlemat": (224, 151, 24),
    "suspensionmat": (64, 66, 69),
    "detailsmat": (95, 98, 101),
    "stairsmat": (48, 50, 52),
    "wheelsmat": (39, 41, 43),
    "cabinmat": (226, 157, 27),
    "dashboardmat": (52, 55, 58),
    "glassmat": (82, 124, 145),
    "intermat": (72, 75, 78),
    "mirrormat": (163, 171, 176),
    "enginemat": (71, 73, 75),
    "headlightmat": (218, 224, 211),
    "hlfmat": (243, 224, 154),
    "hlfrmat": (226, 77, 56),
    "hlbmat": (213, 66, 48),
    "stonematerial": (112, 82, 60),
}


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _material_color(prim: Usd.Prim, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        return fallback
    name = material.GetPrim().GetName().lower()
    if name in MATERIAL_COLORS:
        return MATERIAL_COLORS[name]

    for shader_prim in Usd.PrimRange(material.GetPrim()):
        if not shader_prim.IsA(UsdShade.Shader):
            continue
        for input_name in ("diffuseColor", "diffuse_color_constant", "base_color"):
            attr = shader_prim.GetAttribute(f"inputs:{input_name}")
            value = attr.Get() if attr and attr.HasAuthoredValueOpinion() else None
            if value is not None and len(value) >= 3:
                rgb = np.clip(np.asarray(value[:3], dtype=float), 0.0, 1.0)
                return tuple(int(round(channel * 255.0)) for channel in rgb)
    return fallback


def _world_points(points, matrix) -> np.ndarray:
    local = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((local, np.ones(len(local), dtype=np.float64)))
    transform = np.asarray([[matrix[row][column] for column in range(4)] for row in range(4)])
    return (homogeneous @ transform)[:, :3]


def _sample_small_mesh_surface(mesh: UsdGeom.Mesh, points: np.ndarray, count: int, seed: int) -> np.ndarray:
    counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
    triangles: list[tuple[int, int, int]] = []
    offset = 0
    for face_count in counts:
        face = indices[offset : offset + face_count]
        offset += face_count
        for index in range(1, face_count - 1):
            triangles.append((face[0], face[index], face[index + 1]))
    if not triangles:
        return points
    triangle_points = points[np.asarray(triangles, dtype=np.int64)]
    cross = np.cross(triangle_points[:, 1] - triangle_points[:, 0], triangle_points[:, 2] - triangle_points[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    probabilities = areas / max(float(areas.sum()), 1e-12)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(triangle_points), size=count, p=probabilities)
    selected = triangle_points[chosen]
    uv = rng.random((count, 2))
    reflected = uv.sum(axis=1) > 1.0
    uv[reflected] = 1.0 - uv[reflected]
    return (
        selected[:, 0] + uv[:, :1] * (selected[:, 1] - selected[:, 0]) + uv[:, 1:] * (selected[:, 2] - selected[:, 0])
    )


def load_point_cloud(path: Path, fallback: tuple[int, int, int], max_points: int) -> tuple[np.ndarray, np.ndarray]:
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Could not open {path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    batches: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path_string = str(prim.GetPath()).lower()
        if "/collisions/" in path_string or path_string.endswith("/collisions"):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable and imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        purpose = imageable.GetPurposeAttr().Get() if imageable else UsdGeom.Tokens.default_
        if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        mesh = UsdGeom.Mesh(prim)
        local = mesh.GetPointsAttr().Get()
        if not local:
            continue
        world = _world_points(local, cache.GetLocalToWorldTransform(prim))
        if len(world) < 50:
            world = _sample_small_mesh_surface(mesh, world, 24_000, seed=len(batches) + 17)
        elif len(world) < 5_000:
            sample_count = min(20_000, max(2_000, len(world) * 4))
            world = _sample_small_mesh_surface(mesh, world, sample_count, seed=len(batches) + 17)
        batches.append((world, _material_color(prim, fallback)))
    if not batches:
        raise RuntimeError(f"No renderable mesh points found in {path}")

    total = sum(len(points) for points, _ in batches)
    sampled_points: list[np.ndarray] = []
    sampled_colors: list[np.ndarray] = []
    for points, color in batches:
        allocation = min(len(points), max(500, int(round(max_points * len(points) / total))))
        if allocation < len(points):
            indices = np.linspace(0, len(points) - 1, allocation, dtype=np.int64)
            points = points[indices]
        sampled_points.append(points)
        sampled_colors.append(np.tile(np.asarray(color, dtype=np.uint8), (len(points), 1)))
    points = np.concatenate(sampled_points, axis=0)
    colors = np.concatenate(sampled_colors, axis=0)
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
        colors = colors[indices]
    return points, colors


def _camera_basis(azimuth_degrees: float, elevation_degrees: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    forward = np.asarray(
        [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    )
    right = np.cross(np.asarray([0.0, 0.0, 1.0]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return right, up, forward


def render_frame(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    label: str,
    azimuth: float,
    width: int,
    height: int,
    title: bool,
) -> np.ndarray:
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    centered = points - center
    right, up, forward = _camera_basis(azimuth, 24.0)
    x = centered @ right
    y = centered @ up
    depth = centered @ forward
    span_x = max(float(np.ptp(x)), 1e-6)
    span_y = max(float(np.ptp(y)), 1e-6)
    header = 86 if title else 18
    usable_height = height - header - 34
    scale = min((width - 70) / span_x, usable_height / span_y) * 0.93
    pixel_x = np.rint(width * 0.5 + x * scale).astype(np.int32)
    pixel_y = np.rint(header + usable_height * 0.52 - y * scale).astype(np.int32)

    vertical = (centered[:, 2] - centered[:, 2].min()) / max(float(np.ptp(centered[:, 2])), 1e-6)
    shade = (0.70 + 0.30 * vertical)[:, None]
    shaded = np.clip(colors.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    top = np.asarray([246, 248, 250], dtype=np.float32)
    bottom = np.asarray([218, 224, 229], dtype=np.float32)
    gradient = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    image = np.broadcast_to(top, (height, width, 3)).copy()
    image = image * (1.0 - gradient) + bottom * gradient
    image = image.astype(np.uint8)

    shadow_y = min(height - 20, int(header + usable_height * 0.52 - y.min() * scale + 10))
    shadow_width = max(32, int(span_x * scale * 0.38))
    cv2.ellipse(
        image,
        (width // 2, shadow_y),
        (shadow_width, max(8, shadow_width // 12)),
        0,
        0,
        360,
        (174, 181, 187),
        -1,
    )
    image = cv2.GaussianBlur(image, (0, 0), 0.45)

    valid = (pixel_x >= 1) & (pixel_x < width - 1) & (pixel_y >= header) & (pixel_y < height - 1)
    pixel_x, pixel_y, depth, shaded = pixel_x[valid], pixel_y[valid], depth[valid], shaded[valid]
    flat_image = image.reshape(-1, 3)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            flat = (pixel_y + dy) * width + (pixel_x + dx)
            order = np.argsort(depth)
            sorted_flat = flat[order]
            reverse_flat = sorted_flat[::-1]
            unique_flat, first_reverse = np.unique(reverse_flat, return_index=True)
            point_indices = order[::-1][first_reverse]
            flat_image[unique_flat] = shaded[point_indices]

    if title:
        pil = Image.fromarray(image)
        draw = ImageDraw.Draw(pil)
        draw.text((28, 18), label, fill=(25, 31, 36), font=_font(31))
        draw.text((30, 57), "SimReady USD  •  deterministic local preview", fill=(78, 88, 96), font=_font(15))
        image = np.asarray(pil)
    return image


def _write_thumbnail(source: Image.Image, destination: Path) -> None:
    canvas = Image.new("RGB", (256, 256), (238, 241, 244))
    copy = source.copy()
    copy.thumbnail((244, 244), Image.Resampling.LANCZOS)
    canvas.paste(copy, ((256 - copy.width) // 2, (256 - copy.height) // 2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def render_asset(
    asset: PreviewAsset,
    assets_root: Path,
    output_dir: Path,
    frames: int,
    max_points: int,
    *,
    publish_thumbnails: bool,
) -> Path:
    points, colors = load_point_cloud(assets_root / asset.relative_path, asset.default_color, max_points)
    still_array = render_frame(points, colors, label=asset.label, azimuth=42.0, width=1024, height=768, title=True)
    still = Image.fromarray(still_array)
    still_path = output_dir / f"{asset.name}.png"
    still.save(still_path, optimize=True)

    if publish_thumbnails:
        thumbnail_dir = assets_root / Path(asset.relative_path).parent / ".thumbs" / "256x256"
        for thumbnail_name in asset.thumbnail_names:
            _write_thumbnail(still, thumbnail_dir / thumbnail_name)

    gif_frames = [
        render_frame(
            points,
            colors,
            label=asset.label,
            azimuth=42.0 + index * 360.0 / frames,
            width=720,
            height=540,
            title=True,
        )
        for index in range(frames)
    ]
    gif_path = output_dir / f"{asset.name}_turntable.gif"
    imageio.mimsave(gif_path, gif_frames, duration=90, loop=0, palettesize=128, subrectangles=True)
    return still_path


def _contact_sheet(paths: list[Path], output: Path) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    tile_width, tile_height = 640, 480
    canvas = Image.new("RGB", (tile_width * len(images), tile_height), (239, 242, 245))
    for index, image in enumerate(images):
        image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
        canvas.paste(image, (index * tile_width + (tile_width - image.width) // 2, (tile_height - image.height) // 2))
    canvas.save(output, quality=92, optimize=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=ROOT / "assets")
    parser.add_argument("--output-dir", type=Path, default=ASSET_MEDIA_ROOT / "previews")
    parser.add_argument("--frames", type=int, default=18)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument(
        "--publish-thumbnails",
        action="store_true",
        help="Replace tracked 256x256 thumbnails inside the asset packages.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stills = [
        render_asset(
            asset,
            args.assets_root.resolve(),
            args.output_dir.resolve(),
            args.frames,
            args.max_points,
            publish_thumbnails=bool(args.publish_thumbnails),
        )
        for asset in ASSETS
    ]
    _contact_sheet(stills, args.output_dir.resolve() / "asset_overview.jpg")
    for path in stills:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
