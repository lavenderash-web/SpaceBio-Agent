
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import f_oneway, kruskal

ROOT = Path(__file__).resolve().parents[2]
PCA_DIR = ROOT / "outputs/pca"
OUT = ROOT / "outputs/reports"

BLOCKS = ["COG", "KEGG", "Modules", "Stress", "Panaroo"]

def analyse_group(scores, group_column, block):
    results = []

    for pc in ["PC1", "PC2"]:
        groups = [
            group[pc].dropna().values
            for _, group in scores.groupby(group_column)
        ]

        groups = [g for g in groups if len(g) > 0]

        if len(groups) < 2:
            continue

        if all(len(g) >= 2 for g in groups):
            statistic, p_value = kruskal(*groups)
        else:
            statistic, p_value = np.nan, np.nan

        results.append({
            "block": block,
            "grouping": group_column,
            "component": pc,
            "number_of_groups": len(groups),
            "kruskal_statistic": statistic,
            "p_value": p_value
        })

    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_results = []

    for block in BLOCKS:
        scores = pd.read_csv(
            PCA_DIR / block / "PCA_Scores.csv"
        )

        print(f"\n{'=' * 55}")
        print(block)

        for group_column in ["genus", "spore_forming"]:
            if group_column not in scores.columns:
                continue

            results = analyse_group(
                scores, group_column, block
            )

            all_results.extend(results)

            for result in results:
                print(
                    result["grouping"],
                    result["component"],
                    "Kruskal p-value:",
                    result["p_value"]
                )

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(
        OUT / "PCA_Group_Separation_Exploratory.csv",
        index=False
    )

    print("\nSaved PCA group analysis report.")


if __name__ == "__main__":
    main()
