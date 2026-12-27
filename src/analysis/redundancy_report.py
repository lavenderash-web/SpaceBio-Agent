
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/reports"

FILES = {
    "Stress": "Stress_Feature_Matrix.csv",
    "Modules": "Modules_Feature_Matrix.csv",
    "Panaroo": "Panaroo_Feature_Matrix.csv",
    "Integrated": "Integrated_Feature_Matrix.csv",
}

def analyse(name, filename):
    df = pd.read_csv(DATA / filename).set_index("isolate")

    # Identify identical feature columns
    signatures = {}
    for col in df.columns:
        signature = tuple(df[col].values)
        signatures.setdefault(signature, []).append(col)

    duplicate_groups = [
        cols for cols in signatures.values() if len(cols) > 1
    ]

    # Prevalence and variation
    prevalence = (df > 0).mean() * 100
    constant = df.nunique() == 1

    summary = {
        "block": name,
        "total_features": len(df.columns),
        "unique_patterns": len(signatures),
        "duplicate_groups": len(duplicate_groups),
        "constant_features": int(constant.sum()),
        "rare_features_le_10_percent": int((prevalence <= 10).sum()),
        "common_features_ge_90_percent": int((prevalence >= 90).sum()),
        "features_with_variation": int((~constant).sum()),
    }

    rows = []
    for group_id, cols in enumerate(duplicate_groups, start=1):
        rows.append({
            "group_id": group_id,
            "number_of_features": len(cols),
            "features": " | ".join(cols),
        })

    duplicate_df = pd.DataFrame(
        rows, columns=["group_id", "number_of_features", "features"]
    )

    duplicate_df.to_csv(
        OUT / f"{name}_identical_patterns.csv", index=False
    )

    return summary

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name, filename in FILES.items():
        summaries.append(analyse(name, filename))

    result = pd.DataFrame(summaries)
    result.to_csv(OUT / "redundancy_summary.csv", index=False)

    print("\nREDUNDANCY SUMMARY")
    print(result.to_string(index=False))
    print("\nReports saved in outputs/reports/")

if __name__ == "__main__":
    main()
