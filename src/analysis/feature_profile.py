
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


ROOT = Path(__file__).resolve().parents[2]
METADATA_FILE = ROOT / "data/metadata/Isolate_Metadata_and_Target.csv"
PROCESSED_DIR = ROOT / "data/processed"
OUTPUT_DIR = ROOT / "outputs/reports"
PROFILE_DIR = OUTPUT_DIR / "feature_profiles"

FEATURE_FILES = {
    "COG": "COG_Feature_Matrix.csv",
    "KEGG": "KEGG_Feature_Matrix.csv",
    "Modules": "Modules_Feature_Matrix.csv",
    "Stress": "Stress_Feature_Matrix.csv",
    "Panaroo": "Panaroo_Feature_Matrix.csv",
    "Integrated": "Integrated_Feature_Matrix.csv",
}


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    ranked = p_values[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)
    result[order] = adjusted
    return result


def profile_block(block, filename, metadata):
    path = PROCESSED_DIR / filename
    df = pd.read_csv(path)

    # Align metadata and feature rows by isolate ID.
    df["isolate"] = df["isolate"].astype(str)
    aligned_metadata = metadata.set_index("isolate").loc[df["isolate"]]

    features = df.drop(columns=["isolate"]).astype(float)

    yes_mask = (
        aligned_metadata["spore_forming"].str.lower().to_numpy() == "yes"
    )
    no_mask = (
        aligned_metadata["spore_forming"].str.lower().to_numpy() == "no"
    )

    yes = features.to_numpy()[yes_mask]
    no = features.to_numpy()[no_mask]

    # Descriptive statistics.
    mean_values = features.mean(axis=0)
    std_values = features.std(axis=0)
    prevalence = (features > 0).mean(axis=0) * 100
    unique_values = features.nunique()

    # Group comparisons, calculated feature-wise.
    test = mannwhitneyu(
        yes,
        no,
        axis=0,
        alternative="two-sided",
        method="asymptotic"
    )

    p_values = np.asarray(test.pvalue)
    u_values = np.asarray(test.statistic)

    # Rank-biserial effect size. Positive values indicate
    # generally higher values in the spore-forming group.
    n_yes = yes.shape[0]
    n_no = no.shape[0]
    effect = (2 * u_values / (n_yes * n_no)) - 1

    adjusted_p = benjamini_hochberg(p_values)

    results = pd.DataFrame({
        "feature": features.columns,
        "mean_all": mean_values.to_numpy(),
        "std_all": std_values.to_numpy(),
        "prevalence_percent": prevalence.to_numpy(),
        "unique_values": unique_values.to_numpy(),
        "mean_spore_yes": yes.mean(axis=0),
        "mean_spore_no": no.mean(axis=0),
        "median_spore_yes": np.median(yes, axis=0),
        "median_spore_no": np.median(no, axis=0),
        "mann_whitney_U": u_values,
        "rank_biserial_effect": effect,
        "p_value": p_values,
        "adjusted_p_value": adjusted_p,
    })

    results["candidate_at_q_0.05"] = (
        results["adjusted_p_value"] < 0.05
    )

    results["effect_direction"] = np.where(
        results["rank_biserial_effect"] > 0,
        "higher_in_spore_forming",
        np.where(
            results["rank_biserial_effect"] < 0,
            "higher_in_non_spore_forming",
            "equal"
        )
    )

    results = results.sort_values(
        ["adjusted_p_value", "rank_biserial_effect"],
        ascending=[True, False]
    )

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PROFILE_DIR / f"{block}_feature_profile.csv"
    results.to_csv(output_file, index=False)

    return {
        "features": int(features.shape[1]),
        "isolates": int(features.shape[0]),
        "spore_forming_n": int(n_yes),
        "non_spore_forming_n": int(n_no),
        "candidates_q_below_0.05": int(
            (adjusted_p < 0.05).sum()
        ),
        "top_features": results.head(10)["feature"].tolist(),
        "output_file": str(output_file.relative_to(ROOT)),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(METADATA_FILE)
    metadata["isolate"] = metadata["isolate"].astype(str)
    metadata["spore_forming"] = (
        metadata["spore_forming"].astype(str).str.lower()
    )

    if set(metadata["spore_forming"].unique()) != {"yes", "no"}:
        raise ValueError("Unexpected spore_forming labels.")

    summary = {
        "project": "SpaceBio-Agent",
        "analysis": "Feature profiling and exploratory group comparison",
        "test": "Mann-Whitney U",
        "multiple_testing_correction": "Benjamini-Hochberg",
        "interpretation_warning": (
            "Spore-forming status is strongly confounded with genus. "
            "Associations are exploratory and are not causal evidence."
        ),
        "blocks": {},
    }

    for block, filename in FEATURE_FILES.items():
        print(f"\nProcessing {block}...")
        summary["blocks"][block] = profile_block(
            block, filename, metadata
        )

        result = summary["blocks"][block]
        print("  Features:", result["features"])
        print("  Candidates at q < 0.05:",
              result["candidates_q_below_0.05"])
        print("  Output:", result["output_file"])

    summary_file = OUTPUT_DIR / "feature_profile_summary.json"

    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nFEATURE PROFILING COMPLETED")
    print("Summary saved:", summary_file)


if __name__ == "__main__":
    main()
