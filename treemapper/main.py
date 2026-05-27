"""
TreeMapper — command-line entry point.

Run with default parameters:
    python main.py --las data3/parcela_4_1.las

Or override any parameter:
    python main.py --las my_plot.las --output results --voxel-size 0.05
"""

import argparse
from pathlib import Path

from .pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TreeMapper: individual tree segmentation from LiDAR clouds."
    )

    # I/O
    p.add_argument("--las", type=Path, default=Path("data3/parcela_4_1.las"),
                   help="Path to the input LAS file.")
    p.add_argument("--output", type=Path, default=Path("output"),
                   help="Directory where outputs will be written.")

    # Voxelization
    p.add_argument("--voxel-size", type=float, default=0.07)

    # Trunks
    p.add_argument("--ground-height", type=float, default=0.2)
    p.add_argument("--trunk-radius", type=float, default=0.3)
    p.add_argument("--min-trunk-points", type=int, default=40)

    # Mapper
    p.add_argument("--projection", choices=["xy", "xyz"], default="xyz")
    p.add_argument("--base-cubes-per-tree", type=int, default=8)
    p.add_argument("--min-cubes", type=int, default=8)
    p.add_argument("--max-cubes", type=int, default=80)
    p.add_argument("--overlap", type=float, default=0.4)
    p.add_argument("--eps-factor", type=float, default=4.0)

    # Classification
    p.add_argument("--weight-connections", type=float, default=0.7)
    p.add_argument("--weight-xy", type=float, default=0.3)

    # KNN
    p.add_argument("--knn-k", type=int, default=7)
    p.add_argument("--confidence-threshold", type=float, default=0.55)
    p.add_argument("--trunk-z-margin", type=float, default=0.3)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.las.exists():
        print(f"Error: file not found: {args.las}")
        return

    run_pipeline(
        las_file=args.las,
        output_dir=args.output,
        # Voxelization
        voxel_size=args.voxel_size,
        # Trunks
        ground_height=args.ground_height,
        trunk_radius=args.trunk_radius,
        min_trunk_points=args.min_trunk_points,
        # Mapper
        projection=args.projection,
        base_cubes_per_tree=args.base_cubes_per_tree,
        min_cubes=args.min_cubes,
        max_cubes=args.max_cubes,
        overlap=args.overlap,
        eps_factor=args.eps_factor,
        # Classification
        weight_connections=args.weight_connections,
        weight_xy=args.weight_xy,
        # KNN
        knn_k=args.knn_k,
        confidence_threshold=args.confidence_threshold,
        trunk_z_margin=args.trunk_z_margin,
    )


if __name__ == "__main__":
    main()