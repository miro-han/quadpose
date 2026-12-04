"""Synthetic camera and observation fixtures for the Studio pose benchmark."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

# Limit native numerical threads in this process before importing NumPy.
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENCV_FOR_THREADS_NUM")
for variable in THREAD_LIMITS:
    os.environ[variable] = "1"

import numpy as np

from pose.fusion import (
    EDGES, SIGNS, BoxModel, Camera, Detections, Pose, project, rotation_vector, visible,
)


HALF_SIDE = 0.65
BOX = BoxModel((0.19, 0.12, 0.085))
INTRINSIC = np.array([[900., 0., 480.], [0., 900., 360.], [0., 0., 1.]])
IMAGE_SIZE = (960, 720)
VIEWS = ("front", "side", "top", "diagonal")
AXIS_DIRECTIONS = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
HAND_DIRECTIONS = np.concatenate((AXIS_DIRECTIONS, -AXIS_DIRECTIONS, SIGNS / np.sqrt(3)))
HAND_RADIUS = 0.085
FRAME_SAMPLES = 17


@dataclass(frozen=True)
class Noise:
    corner_pixels: np.ndarray
    edge_pixels: np.ndarray
    keep_corners: np.ndarray
    keep_edges: np.ndarray
    trim_edges: np.ndarray
    reverse_edges: np.ndarray
    corner_clutter: np.ndarray
    edge_clutter: np.ndarray
    corner_clutter_ids: np.ndarray
    edge_clutter_ids: np.ndarray
    corner_order: np.ndarray
    edge_order: np.ndarray


@dataclass(frozen=True)
class Geometry:
    corner_ids: np.ndarray
    corners: np.ndarray
    edge_ids: np.ndarray
    edges: np.ndarray
    usable_corners: np.ndarray
    usable_edges: np.ndarray
    edge_fragments: np.ndarray


@dataclass(frozen=True)
class Sample:
    detections: Detections
    corner_labels: np.ndarray
    edge_labels: np.ndarray


def look_at(name, center):
    forward = -center / np.linalg.norm(center)
    world_up = np.array([0., 1., 0.]) if name == "top" else np.array([0., 0., 1.])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return Camera(name, INTRINSIC, np.stack((right, down, forward)), center, IMAGE_SIZE)


def camera_rig(mode, signs):
    diagonal = HALF_SIDE * np.asarray(signs, dtype=float)
    if mode == "equal_radius":
        diagonal /= np.sqrt(3)
    elif mode != "cube_vertex":
        raise ValueError(f"Unknown distance mode: {mode}")
    centers = np.vstack((HALF_SIDE * AXIS_DIRECTIONS, diagonal))
    return tuple(look_at(name, center) for name, center in zip(VIEWS, centers, strict=True))


def trajectory(seed, count):
    seeds = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(seeds[0])
    phase = rng.uniform(-np.pi, np.pi, size=3)
    phase_step = rng.uniform(0.14, 0.20)
    translation_amplitude = rng.uniform([0.025, 0.021, 0.015], [0.047, 0.042, 0.033])
    base_rotation = rng.uniform(-0.18, 0.18, size=3)
    rotation_amplitude = rng.uniform([0.12, 0.15, 0.18], [0.26, 0.31, 0.36])
    poses = []
    for index in range(count):
        progress = index * phase_step
        if seed % 3 == 0:
            progress += 0.46 * np.sin(progress * 1.7)
        wave = progress * np.array([1., 0.83, 0.62]) + phase
        position = translation_amplitude * np.sin(wave)
        if seed % 3 == 1:
            position *= np.cos(progress * 0.32)
        rotation = base_rotation + rotation_amplitude * np.cos(wave[::-1] + progress * 0.18)
        poses.append(Pose(rotation_vector(rotation), position))
    first = poses[0]
    prior_rng = np.random.default_rng(seeds[1])
    prior = Pose(rotation_vector(prior_rng.normal(0, 0.031, 3)) @ first.rotation,
                 first.translation + prior_rng.normal(0, 0.005, 3))
    return poses, prior


def noise_for(seed, frame, camera):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 420, frame, camera]))
    return Noise(
        rng.normal(size=(8, 2)), rng.normal(size=(12, 2, 2)), rng.random(8), rng.random(12),
        rng.uniform(0.04, 0.27, (12, 2, 1)), rng.random(12) < 0.5, rng.normal(0, 16, (3, 2)),
        rng.normal(0, 13, (3, 2, 2)), rng.permutation(8), rng.permutation(12), rng.random(11), rng.random(15),
    )


def sphere_blocks(camera_center, points_world, sphere_center, radius=HAND_RADIUS):
    """Test whether each finite camera-to-feature segment intersects a real sphere."""
    ray = points_world - camera_center
    center_offset = sphere_center - camera_center
    fraction = np.clip((ray @ center_offset) / np.maximum(np.einsum("...i,...i->...", ray, ray), 1e-12), 0, 1)
    closest = camera_center + fraction[..., None] * ray
    return np.linalg.norm(closest - sphere_center, axis=-1) < radius


def hand_for(pose, seed, frame):
    direction = HAND_DIRECTIONS[(frame // 2 + seed % len(HAND_DIRECTIONS)) % len(HAND_DIRECTIONS)]
    reach = float(np.max((BOX.vertices @ pose.rotation.T) @ direction))
    gap = 0.008 + 0.037 * (1 + np.sin(0.73 * frame + seed)) / 2
    center = pose.translation + (HAND_RADIUS + reach + gap) * direction
    return center, direction


def longest_visible_run(mask):
    transitions = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    if not len(starts):
        return None
    at = int(np.argmax(stops - starts))
    return int(starts[at]), int(stops[at] - 1)


def geometry(camera, pose, sphere_center):
    corner_ids, corners, edge_ids, edges = visible(BOX, pose, camera)
    vertices = BOX.vertices
    world_corners = vertices[corner_ids] @ pose.rotation.T + pose.translation
    usable_corners = ~sphere_blocks(camera.center, world_corners, sphere_center)
    edge_points = vertices[EDGES[edge_ids]]
    along = np.linspace(0, 1, FRAME_SAMPLES)[None, :, None]
    samples = edge_points[:, :1] * (1 - along) + edge_points[:, 1:] * along
    world_samples = samples @ pose.rotation.T + pose.translation
    blocked = sphere_blocks(camera.center, world_samples, sphere_center)
    usable_edges = np.ones(len(edge_ids), dtype=bool)
    fragments = edges.copy()
    for row in np.flatnonzero(np.any(blocked, axis=1)):
        run = longest_visible_run(~blocked[row])
        if run is None or run[0] == run[1]:
            usable_edges[row] = False
            continue
        fragments[row] = project(samples[row, list(run)], pose, camera)[0]
        usable_edges[row] = np.linalg.norm(fragments[row, 1] - fragments[row, 0]) >= 8
    return Geometry(corner_ids, corners, edge_ids, edges, usable_corners, usable_edges, fragments)


def shuffled_features(values, labels, order):
    permutation = np.argsort(order, kind="stable")
    return values[permutation], labels[permutation]


def sample_view(data, draw, condition):
    hand = condition == "hand"
    clean = condition == "clean"
    point_keep = draw.keep_corners[data.corner_ids] >= (0.025 if clean else 0.16)
    edge_keep = draw.keep_edges[data.edge_ids] >= (0.05 if clean else 0.23)
    if hand:
        point_keep &= data.usable_corners
        edge_keep &= data.usable_edges
    point_ids = data.corner_ids[point_keep]
    edge_ids = data.edge_ids[edge_keep]
    corners = data.corners[point_keep] + (0.6 if clean else 1.25) * draw.corner_pixels[point_ids]
    edges = (data.edge_fragments if hand else data.edges)[edge_keep]
    edges = edges + draw.trim_edges[edge_ids] * (edges[:, ::-1] - edges)
    edges += (0.5 if clean else 0.95) * draw.edge_pixels[edge_ids]
    reverse = draw.reverse_edges[edge_ids]
    edges[reverse] = edges[reverse, ::-1]
    point_order = draw.corner_order[point_ids]
    edge_order = draw.edge_order[edge_ids]
    if not clean:
        point_lookup = {ident: px for ident, px in zip(data.corner_ids, data.corners, strict=True)}
        edge_lookup = {ident: px for ident, px in zip(data.edge_ids, data.edges, strict=True)}
        point_clutter_ids = [ident for ident in draw.corner_clutter_ids if ident in point_lookup][:3]
        edge_clutter_ids = [ident for ident in draw.edge_clutter_ids if ident in edge_lookup][:3]
        if point_clutter_ids:
            count = len(point_clutter_ids)
            corners = np.concatenate((corners, np.stack([point_lookup[ident] for ident in point_clutter_ids])
                                      + draw.corner_clutter[:count]))
            point_ids = np.r_[point_ids, np.full(count, -1)]
            point_order = np.r_[point_order, draw.corner_order[8:8 + count]]
        if edge_clutter_ids:
            count = len(edge_clutter_ids)
            clutter = np.stack([edge_lookup[ident] for ident in edge_clutter_ids])
            clutter += 0.18 * (clutter[:, ::-1] - clutter)
            edges = np.concatenate((edges, clutter + draw.edge_clutter[:count]))
            edge_ids = np.r_[edge_ids, np.full(count, -1)]
            edge_order = np.r_[edge_order, draw.edge_order[12:12 + count]]
    corners, point_ids = shuffled_features(corners, point_ids, point_order)
    edges, edge_ids = shuffled_features(edges, edge_ids, edge_order)
    return Sample(Detections(corners, edges), point_ids, edge_ids)


EMPTY = Sample(Detections(np.empty((0, 2)), np.empty((0, 2, 2))), np.empty(0, int), np.empty(0, int))


def errors(estimated, truth):
    mm = 1000 * np.linalg.norm(estimated.translation - truth.translation)
    cosine = (np.trace(estimated.rotation @ truth.rotation.T) - 1) / 2
    return float(mm), float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
