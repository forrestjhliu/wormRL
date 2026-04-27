import argparse
from pathlib import Path

try:
    from .pca_neuron5_visualization import run_pca_and_plot
except ImportError:
    from pca_neuron5_visualization import run_pca_and_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA visualization for data_loader_saved_w6.h5 and neuron 2 contribution."
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("data/Raw Data/20260311/data_loader_saved_w6.h5"),
        help="Path to data_loader_saved_w6.h5",
    )
    parser.add_argument(
        "--pivot-group",
        type=str,
        default="data_loader/dataframes/green/pivots/post_processed_signal",
        help="HDF5 group containing block0_values and neuron labels",
    )
    parser.add_argument("--neuron-id", type=int, default=2, help="Target neuron id")
    parser.add_argument(
        "--n-components",
        type=int,
        default=10,
        help="Number of principal components to compute",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pca_neuron2_w6"),
        help="Directory to save figures and csv table",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pca_and_plot(
        h5_path=args.h5_path,
        pivot_group=args.pivot_group,
        neuron_id=args.neuron_id,
        n_components=args.n_components,
        output_dir=args.output_dir,
    )
