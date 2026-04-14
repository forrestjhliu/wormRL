import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def load_matrix_and_neuron_ids(h5_path: Path, pivot_group: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        group = f[pivot_group]
        x = np.asarray(group["block0_values"][()], dtype=np.float64)

        if "block0_items_label1" in group:
            neuron_ids = np.asarray(group["block0_items_label1"][()], dtype=np.int64)
        elif "axis0_label1" in group and group["axis0_label1"].shape[0] == x.shape[1]:
            neuron_ids = np.asarray(group["axis0_label1"][()], dtype=np.int64)
        else:
            neuron_ids = np.arange(x.shape[1], dtype=np.int64)

    return x, neuron_ids


def fill_nan_by_col_mean(x: np.ndarray) -> np.ndarray:
    if np.isfinite(x).all():
        return x
    y = x.copy()
    col_mean = np.nanmean(y, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    rows, cols = np.where(~np.isfinite(y))
    y[rows, cols] = col_mean[cols]
    return y


def run_pca_and_plot(
    h5_path: Path,
    pivot_group: str,
    neuron_id: int,
    n_components: int,
    output_dir: Path,
) -> None:
    x, neuron_ids = load_matrix_and_neuron_ids(h5_path, pivot_group)
    x = fill_nan_by_col_mean(x)

    if neuron_id not in set(neuron_ids.tolist()):
        raise ValueError(
            f"Neuron {neuron_id} 不在当前数据列中，可用 neuron id 范围示例: "
            f"{neuron_ids[:20].tolist()} ..."
        )

    neuron_col = int(np.where(neuron_ids == neuron_id)[0][0])
    n_components = min(n_components, x.shape[0], x.shape[1])

    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(x)

    loadings = pca.components_[:, neuron_col]
    pc_energy = np.sum(np.square(pca.components_), axis=1)
    neuron_contrib = np.square(loadings) / np.where(pc_energy > 0, pc_energy, 1.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / f"neuron_{neuron_id}_pc_contribution.csv"
    with table_path.open("w", encoding="utf-8") as f:
        f.write("pc,explained_variance_ratio,neuron_loading,neuron_contribution\n")
        for i in range(n_components):
            f.write(
                f"PC{i+1},{pca.explained_variance_ratio_[i]:.8f},{loadings[i]:.8f},{neuron_contrib[i]:.8f}\n"
            )

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(
        scores[:, 0],
        scores[:, 1],
        c=x[:, neuron_col],
        s=12,
        alpha=0.75,
        cmap="viridis",
    )
    plt.colorbar(sc, label=f"Neuron {neuron_id} signal")
    plt.xlabel("PC1 score")
    plt.ylabel("PC2 score")
    plt.title(f"PCA Score Plot (colored by neuron {neuron_id})")
    plt.tight_layout()
    plt.savefig(output_dir / f"pca_scores_neuron_{neuron_id}.png", dpi=220)
    plt.close()

    pcs = np.arange(1, n_components + 1)
    plt.figure(figsize=(9, 5))
    bars = plt.bar(pcs, neuron_contrib * 100.0, color="#2878b5", alpha=0.9)
    plt.plot(
        pcs,
        pca.explained_variance_ratio_ * 100.0,
        color="#c82423",
        marker="o",
        linewidth=1.8,
        label="Explained variance (%)",
    )
    for b in bars:
        h = b.get_height()
        plt.text(
            b.get_x() + b.get_width() / 2,
            h,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.xlabel("Principal Component")
    plt.ylabel(f"Neuron {neuron_id} contribution (%)")
    plt.title(f"Neuron {neuron_id} Contribution in Each PC")
    plt.xticks(pcs)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"neuron_{neuron_id}_contribution_by_pc.png", dpi=220)
    plt.close()

    print(f"[done] matrix shape = {x.shape}")
    print(f"[done] neuron ids count = {len(neuron_ids)}")
    print(f"[done] neuron {neuron_id} column index = {neuron_col}")
    print(f"[done] table: {table_path}")
    print(f"[done] figure: {output_dir / f'pca_scores_neuron_{neuron_id}.png'}")
    print(f"[done] figure: {output_dir / f'neuron_{neuron_id}_contribution_by_pc.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA visualization for data_loader_saved.h5 and neuron contribution."
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("Raw Data/20260311/data_loader_saved.h5"),
        help="Path to data_loader_saved.h5",
    )
    parser.add_argument(
        "--pivot-group",
        type=str,
        default="data_loader/dataframes/green/pivots/post_processed_signal",
        help="HDF5 group containing block0_values and neuron labels",
    )
    parser.add_argument("--neuron-id", type=int, default=5, help="Target neuron id")
    parser.add_argument(
        "--n-components",
        type=int,
        default=10,
        help="Number of principal components to compute",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Raw Data/20260311/pca_neuron5"),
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
