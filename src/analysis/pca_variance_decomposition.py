
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PCA_DIR = ROOT / "outputs/pca"
OUT = ROOT / "outputs/reports"

BLOCKS = ["COG", "KEGG", "Modules", "Stress", "Panaroo"]

def decompose(scores, pc):
    overall_mean = scores[pc].mean()

    total_ss = ((scores[pc] - overall_mean) ** 2).sum()

    grouped = scores.groupby("genus", observed=True)[pc]

    between_ss = sum(
        len(group) * (group.mean() - overall_mean) ** 2
        for _, group in grouped
    )

    within_ss = sum(
        ((group - group.mean()) ** 2).sum()
        for _, group in grouped
    )

    return {
        "between_genus_variance_percent":
            100 * between_ss / total_ss if total_ss else np.nan,
        "within_genus_variance_percent":
            100 * within_ss / total_ss if total_ss else np.nan,
    }


def main():
    results = []

    for block in BLOCKS:
        scores = pd.read_csv(
            PCA_DIR / block / "PCA_Scores.csv"
        )

        print(f"\n{block}")

        for pc in ["PC1", "PC2"]:
            values = decompose(scores, pc)

            row = {
                "feature_block": block,
                "component": pc,
                **values
            }

            results.append(row)

            print(
                pc,
                "| Between genus:",
                round(values["between_genus_variance_percent"], 2),
                "%",
                "| Within genus:",
                round(values["within_genus_variance_percent"], 2),
                "%"
            )

    result_df = pd.DataFrame(results)

    OUT.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(
        OUT / "PCA_Genus_Variance_Decomposition.csv",
        index=False
    )

    print("\nSaved PCA genus variance decomposition.")


if __name__ == "__main__":
    main()
