
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PCA_DIR = ROOT / "outputs/pca"
OUT = ROOT / "outputs/reports"

BLOCKS = ["COG", "KEGG", "Modules", "Stress", "Panaroo"]

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    all_tables = []

    for block in BLOCKS:
        scores = pd.read_csv(
            PCA_DIR / block / "PCA_Scores.csv"
        )

        print(f"\n{'=' * 60}")
        print(block)

        for group_column in ["genus", "spore_forming"]:
            summary = (
                scores.groupby(group_column, observed=True)
                .agg(
                    isolates=("isolate", "count"),
                    PC1_median=("PC1", "median"),
                    PC1_mean=("PC1", "mean"),
                    PC2_median=("PC2", "median"),
                    PC2_mean=("PC2", "mean")
                )
                .reset_index()
            )

            summary.insert(0, "feature_block", block)
            summary.insert(1, "grouping", group_column)

            print(f"\nGrouped by {group_column}:")
            print(summary.to_string(index=False))

            all_tables.append(summary)

    result = pd.concat(all_tables, ignore_index=True)
    result.to_csv(
        OUT / "PCA_Group_Descriptive_Statistics.csv",
        index=False
    )

    print("\nSaved PCA group descriptive statistics.")


if __name__ == "__main__":
    main()
