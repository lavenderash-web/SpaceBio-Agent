
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
META = ROOT / "data/metadata"
OUTPUT = ROOT / "outputs/pca"

# Integrated is intentionally excluded.
FILES = {
    "COG": "COG_Feature_Matrix.csv",
    "KEGG": "KEGG_Feature_Matrix.csv",
    "Modules": "Modules_Feature_Matrix.csv",
    "Stress": "Stress_Feature_Matrix.csv",
    "Panaroo": None,
}


def remove_identical_columns(df):
    """Keep one representative for each identical feature pattern."""
    representatives = {}
    mapping = []

    for feature in df.columns:
        signature = tuple(df[feature].values)

        if signature not in representatives:
            representatives[signature] = feature

        representative = representatives[signature]

        mapping.append({
            "original_feature": feature,
            "pca_feature": representative,
            "is_representative": feature == representative
        })

    reduced = df[list(representatives.values())].copy()
    return reduced, pd.DataFrame(mapping)


def run_block(name, filename, metadata):
    print(f"\nProcessing {name}...")

    if filename is None:
        path = (
            ROOT / "outputs/reports/"
            / "Panaroo_Unique_Pattern_Matrix.csv"
        )
    else:
        path = DATA / filename

    df = pd.read_csv(path).set_index("isolate")

    # Keep isolate order consistent with metadata.
    df = df.loc[metadata["isolate"].tolist()]

    # Remove identical patterns without losing their mapping.
    df, feature_mapping = remove_identical_columns(df)

    # Different preprocessing for continuous/count and binary data.
    if name == "Panaroo":
        # Center binary features, but do not scale rare features
        # to unit variance.
        X = df.astype(float).values
        X = X - X.mean(axis=0)
        preprocessing = "Centering only; no variance scaling"
    else:
        X = StandardScaler().fit_transform(df.astype(float))
        preprocessing = "StandardScaler"

    n_components = min(X.shape[0] - 1, X.shape[1])

    if n_components < 2:
        raise ValueError(f"Not enough features for PCA: {name}")

    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    scores_array = pca.fit_transform(X)

    block_output = OUTPUT / name
    figures_output = block_output / "figures"
    block_output.mkdir(parents=True, exist_ok=True)
    figures_output.mkdir(parents=True, exist_ok=True)

    # PCA scores with sample metadata.
    pc_names = [
        f"PC{i}" for i in range(1, n_components + 1)
    ]

    scores = pd.DataFrame(
        scores_array,
        columns=pc_names
    )

    scores.insert(0, "isolate", df.index.tolist())

    for col in ["genus", "spore_forming"]:
        if col in metadata.columns:
            scores[col] = metadata[col].values

    scores.to_csv(
        block_output / "PCA_Scores.csv",
        index=False
    )

    # Explained variance and scree data.
    explained = pd.DataFrame({
        "PC": pc_names,
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(
            pca.explained_variance_ratio_
        )
    })

    explained.to_csv(
        block_output / "PCA_Explained_Variance.csv",
        index=False
    )

    explained[[
        "PC", "explained_variance",
        "explained_variance_ratio"
    ]].to_csv(
        block_output / "PCA_Scree_Data.csv",
        index=False
    )

    explained[[
        "PC", "cumulative_variance"
    ]].to_csv(
        block_output / "PCA_Cumulative_Variance.csv",
        index=False
    )

    # Feature loadings for interpretation.
    loadings = pd.DataFrame(
        pca.components_.T,
        index=df.columns,
        columns=pc_names
    )
    loadings.index.name = "feature"

    loadings.to_csv(
        block_output / "PCA_Loadings.csv"
    )

    feature_mapping.to_csv(
        block_output / "PCA_Feature_Mapping.csv",
        index=False
    )

    # Scree plot.
    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, n_components + 1),
        pca.explained_variance_ratio_,
        marker="o"
    )
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title(f"{name} PCA Scree Plot")
    plt.tight_layout()
    plt.savefig(
        figures_output / "PCA_Scree_Plot.png",
        dpi=300
    )
    plt.close()

    # PC1 vs PC2 scatter plot.
    plt.figure(figsize=(8, 6))

    if "spore_forming" in scores.columns:
        for label, group in scores.groupby("spore_forming"):
            plt.scatter(
                group["PC1"],
                group["PC2"],
                label=str(label),
                alpha=0.8
            )
        plt.legend(title="Spore forming")
    else:
        plt.scatter(scores["PC1"], scores["PC2"])

    plt.xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}%)"
    )
    plt.ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}%)"
    )
    plt.title(f"{name} PCA: PC1 vs PC2")
    plt.tight_layout()
    plt.savefig(
        figures_output / "PCA_PC1_PC2.png",
        dpi=300
    )
    plt.close()

    # Record analysis settings and results.
    report = {
        "feature_block": name,
        "isolates": int(df.shape[0]),
        "original_features": int(feature_mapping.shape[0]),
        "features_used": int(df.shape[1]),
        "principal_components": int(n_components),
        "preprocessing": preprocessing,
        "pc1_variance_percent": round(
            pca.explained_variance_ratio_[0] * 100, 4
        ),
        "pc2_variance_percent": round(
            pca.explained_variance_ratio_[1] * 100, 4
        ),
        "pc1_pc2_cumulative_percent": round(
            np.sum(pca.explained_variance_ratio_[:2]) * 100,
            4
        )
    }

    with open(
        block_output / "PCA_Analysis_Metadata.json",
        "w"
    ) as f:
        json.dump(report, f, indent=4)

    print(
        f"Features used: {df.shape[1]} | "
        f"PC1 + PC2: "
        f"{report['pc1_pc2_cumulative_percent']}%"
    )


def main():
    metadata = pd.read_csv(
        META / "Isolate_Metadata_and_Target.csv"
    )

    if metadata["isolate"].duplicated().any():
        raise ValueError("Duplicate isolate IDs in metadata.")

    for name, filename in FILES.items():
        run_block(name, filename, metadata)

    print("\nALL PCA ANALYSES COMPLETED")
    print("Outputs saved under:", OUTPUT)


if __name__ == "__main__":
    main()
