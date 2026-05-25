#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Client that loads a mesh or point cloud, sends it to the GraspGen ZMQ
server, and prints (and optionally visualizes) the returned grasps.

Usage:
    # From a mesh file:
    python client-server/graspgen_client.py \
        --mesh_file /path/to/box.obj --mesh_scale 1.0 \
        --host localhost --port 5556

    # From a PCD file:
    python client-server/graspgen_client.py \
        --pcd_file assets/objects/example_object.pcd \
        --host localhost --port 5556

    # With visualization:
    python client-server/graspgen_client.py \
        --mesh_file /path/to/box.obj --mesh_scale 1.0 \
        --host localhost --port 5556 --visualize
"""

import argparse
import logging
import sys
import time

import numpy as np
import trimesh

from grasp_gen.serving.zmq_client import GraspGenClient

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Send a mesh or point cloud to the GraspGen ZMQ server and print grasp results",
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--mesh_file", type=str, help="Path to a mesh file (.obj / .stl)"
    )
    input_group.add_argument(
        "--pcd_file", type=str, help="Path to a point cloud file (.pcd / .ply / .xyz / .npy)"
    )

    parser.add_argument(
        "--mesh_scale", type=float, default=1.0, help="Scale factor for the mesh (only used with --mesh_file)"
    )
    parser.add_argument(
        "--num_sample_points",
        type=int,
        default=2000,
        help="Number of points to sample from the mesh surface (only used with --mesh_file)",
    )
    parser.add_argument(
        "--num_grasps", type=int, default=200, help="Number of grasps to request"
    )
    parser.add_argument(
        "--grasp_threshold",
        type=float,
        default=-1.0,
        help="Confidence threshold (-1.0 = use top-k instead)",
    )
    parser.add_argument(
        "--topk_num_grasps",
        type=int,
        default=100,
        help="Return only top-k grasps",
    )
    parser.add_argument("--host", type=str, default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=5556, help="Server port")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize point cloud and grasps in viser (http://localhost:8080)",
    )
    parser.add_argument(
        "--viser_port",
        type=int,
        default=8080,
        help="Port for the viser visualization server (default: 8080)",
    )
    parser.add_argument(
        "--target_approach_dir",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="If set, rank grasps by alignment of grasp local +Z against this world-frame direction",
    )
    parser.add_argument(
        "--max_visualized_grasps",
        type=int,
        default=-1,
        help="Maximum number of grasps to visualize after optional filtering (-1 = all)",
    )
    parser.add_argument(
        "--rank_mode",
        type=str,
        default="approach_alignment",
        choices=["approach_alignment", "horizontal_grasp"],
        help="Ranking mode for grasps",
    )
    return parser.parse_args()


def load_point_cloud_from_mesh(mesh_file: str, scale: float, num_points: int) -> np.ndarray:
    """Load a mesh, scale it, sample surface points, and center them."""
    mesh = trimesh.load(mesh_file)
    mesh.apply_scale(scale)
    xyz, _ = trimesh.sample.sample_surface(mesh, num_points)
    xyz = np.array(xyz, dtype=np.float32)
    xyz -= xyz.mean(axis=0)
    return xyz


def load_point_cloud_from_file(pcd_file: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a point cloud from .pcd, .ply, .xyz, or .npy file and center it."""
    ext = pcd_file.rsplit(".", 1)[-1].lower()
    colors = None

    if ext == "npy":
        arr = np.load(pcd_file).astype(np.float32)
        xyz = arr[:, :3]
        if arr.ndim == 2 and arr.shape[1] >= 6:
            rgb = arr[:, 3:6]
            if np.max(rgb) <= 1.0:
                rgb = rgb * 255.0
            colors = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    elif ext == "xyz":
        xyz = np.loadtxt(pcd_file, dtype=np.float32)
    elif ext == "pcd":
        xyz = _read_pcd_ascii(pcd_file)
    elif ext == "ply":
        cloud = trimesh.load(pcd_file)
        xyz = np.array(cloud.vertices, dtype=np.float32)
        if hasattr(cloud, "colors") and cloud.colors is not None:
            colors = np.asarray(cloud.colors[:, :3], dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported point cloud format: .{ext}")

    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError(f"Expected (N, 3+) array, got shape {xyz.shape}")
    xyz = xyz[:, :3]
    xyz -= xyz.mean(axis=0)
    return xyz, colors


def _read_pcd_ascii(path: str) -> np.ndarray:
    """Minimal ASCII PCD reader (FIELDS x y z)."""
    points = []
    in_data = False
    with open(path, "r") as f:
        for line in f:
            if in_data:
                vals = line.strip().split()
                if len(vals) >= 3:
                    points.append([float(vals[0]), float(vals[1]), float(vals[2])])
            elif line.strip().startswith("DATA"):
                in_data = True
    return np.array(points, dtype=np.float32)


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm <= 1e-8:
        raise ValueError("Direction vector must be non-zero")
    return vec / norm


def rank_grasps_by_approach_alignment(
    grasps: np.ndarray,
    confidences: np.ndarray,
    target_approach_dir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort grasps by alignment of the grasp local +Z axis to a target direction."""
    target = normalize_vector(target_approach_dir)
    approach_dirs = grasps[:, :3, 2]
    alignments = approach_dirs @ target
    order = np.lexsort((-confidences, -alignments))
    return grasps[order], confidences[order], alignments[order]


def rank_grasps_for_horizontal_grasp(
    grasps: np.ndarray,
    confidences: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prefer side grasps: horizontal approach and horizontal finger axis.

    Grasp convention in this repo:
    - local +X: contact / finger axis
    - local +Z: approach axis

    A perfectly horizontal axis has world-frame z-component 0.
    """
    finger_dirs = grasps[:, :3, 0]
    approach_dirs = grasps[:, :3, 2]

    finger_horizontal = 1.0 - np.abs(finger_dirs[:, 2])
    approach_horizontal = 1.0 - np.abs(approach_dirs[:, 2])
    horizontal_score = finger_horizontal * approach_horizontal

    order = np.lexsort((-confidences, -finger_horizontal, -approach_horizontal, -horizontal_score))
    return (
        grasps[order],
        confidences[order],
        horizontal_score[order],
        approach_horizontal[order],
        finger_horizontal[order],
    )


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    if args.mesh_file:
        input_source = args.mesh_file
        logger.info("Loading mesh: %s (scale=%.2f)", args.mesh_file, args.mesh_scale)
        point_cloud = load_point_cloud_from_mesh(
            args.mesh_file, args.mesh_scale, args.num_sample_points
        )
        point_colors = None
        logger.info("Sampled %d points from mesh surface", len(point_cloud))
    else:
        input_source = args.pcd_file
        logger.info("Loading point cloud: %s", args.pcd_file)
        point_cloud, point_colors = load_point_cloud_from_file(args.pcd_file)
        logger.info("Loaded %d points from file", len(point_cloud))

    logger.info("Connecting to GraspGen server at %s:%d ...", args.host, args.port)
    with GraspGenClient(host=args.host, port=args.port) as client:
        metadata = client.server_metadata
        logger.info("Server metadata: %s", metadata)

        logger.info("Sending inference request ...")
        t0 = time.monotonic()
        grasps, confidences = client.infer(
            point_cloud,
            num_grasps=args.num_grasps,
            grasp_threshold=args.grasp_threshold,
            topk_num_grasps=args.topk_num_grasps,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000

        ranking_info = None
        if args.rank_mode == "approach_alignment" and args.target_approach_dir is not None and len(grasps) > 0:
            grasps, confidences, alignments = rank_grasps_by_approach_alignment(
                grasps, confidences, np.array(args.target_approach_dir, dtype=np.float32)
            )
            ranking_info = {
                "mode": "approach_alignment",
                "alignments": alignments,
                "target_approach_dir": normalize_vector(args.target_approach_dir),
            }
        elif args.rank_mode == "horizontal_grasp" and len(grasps) > 0:
            grasps, confidences, horizontal_score, approach_horizontal, finger_horizontal = (
                rank_grasps_for_horizontal_grasp(grasps, confidences)
            )
            alignments = None
            ranking_info = {
                "mode": "horizontal_grasp",
                "horizontal_score": horizontal_score,
                "approach_horizontal": approach_horizontal,
                "finger_horizontal": finger_horizontal,
            }
        else:
            alignments = None

        print(f"\n{'='*60}")
        print(f"  GraspGen ZMQ Client Results")
        print(f"{'='*60}")
        print(f"  Input           : {input_source}")
        print(f"  Points sent     : {len(point_cloud)}")
        print(f"  Grasps returned : {len(grasps)}")
        if len(grasps) > 0:
            print(f"  Confidence range: {confidences.min():.4f} - {confidences.max():.4f}")
            if ranking_info is not None and ranking_info["mode"] == "approach_alignment":
                alignments = ranking_info["alignments"]
                print(f"  Alignment range : {alignments.min():.4f} - {alignments.max():.4f}")
                print(f"  Best alignment  : {alignments[0]:.4f} toward {ranking_info['target_approach_dir']}")
            elif ranking_info is not None and ranking_info["mode"] == "horizontal_grasp":
                hs = ranking_info["horizontal_score"]
                ah = ranking_info["approach_horizontal"]
                fh = ranking_info["finger_horizontal"]
                print(f"  Horizontal score range : {hs.min():.4f} - {hs.max():.4f}")
                print(f"  Best horizontal score  : {hs[0]:.4f}")
                print(f"  Best approach flatness : {ah[0]:.4f} (1 - |approach_z|)")
                print(f"  Best finger flatness   : {fh[0]:.4f} (1 - |finger_z|)")
            print(f"  Best grasp pose :")
            print(f"    {grasps[0]}")
        print(f"  Round-trip time : {elapsed_ms:.1f} ms")
        print(f"{'='*60}\n")

    if args.visualize and len(grasps) > 0:
        if args.max_visualized_grasps > 0:
            grasps = grasps[: args.max_visualized_grasps]
            confidences = confidences[: args.max_visualized_grasps]
            if ranking_info is not None:
                for key, value in list(ranking_info.items()):
                    if isinstance(value, np.ndarray):
                        ranking_info[key] = value[: args.max_visualized_grasps]
        visualize_results(
            point_cloud,
            point_colors,
            grasps,
            confidences,
            gripper_name=metadata.get("gripper_name", "franka_panda"),
            viser_port=args.viser_port,
            ranking_info=ranking_info,
        )

    return 0 if len(grasps) > 0 else 1


def visualize_results(
    point_cloud: np.ndarray,
    point_colors: np.ndarray | None,
    grasps: np.ndarray,
    confidences: np.ndarray,
    gripper_name: str,
    viser_port: int,
    ranking_info: dict | None = None,
):
    """Visualize the point cloud and grasps using the GraspGen viser utilities."""
    from grasp_gen.utils.viser_utils import (
        create_visualizer,
        get_color_from_score,
        visualize_grasp,
        visualize_pointcloud,
    )

    vis = create_visualizer(port=viser_port)

    pc_color = point_colors
    if pc_color is None:
        pc_color = np.ones((len(point_cloud), 3), dtype=np.uint8) * 200
    visualize_pointcloud(vis, "point_cloud", point_cloud, pc_color, size=0.003)

    scores = get_color_from_score(confidences, use_255_scale=True)
    for i, grasp in enumerate(grasps):
        grasp = grasp.copy()
        grasp[3, 3] = 1.0
        visualize_grasp(
            vis,
            f"grasps/{i:03d}",
            grasp,
            color=scores[i],
            gripper_name=gripper_name,
            linewidth=0.6,
        )

    print(f"\nViser visualization running at http://localhost:{viser_port}")
    print(f"Visualizing {len(grasps)} grasps")
    if (
        ranking_info is not None
        and ranking_info.get("mode") == "approach_alignment"
        and len(ranking_info["alignments"]) > 0
    ):
        print(
            f"Top grasp alignment range in viewer: {ranking_info['alignments'].min():.4f} - {ranking_info['alignments'].max():.4f}"
        )
    elif (
        ranking_info is not None
        and ranking_info.get("mode") == "horizontal_grasp"
        and len(ranking_info["horizontal_score"]) > 0
    ):
        print(
            "Top grasp horizontal score range in viewer: "
            f"{ranking_info['horizontal_score'].min():.4f} - {ranking_info['horizontal_score'].max():.4f}"
        )
    print("Press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
