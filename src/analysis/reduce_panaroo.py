
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/reports"

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA / "Panaroo_Feature_Matrix.csv"
    ).set_index("isolate")

    representatives = {}
    mapping = []

    for feature in df.columns:
        signature = tuple(df[feature].values)

        if signature not in representatives:
            representatives[signature] = feature

        mapping.append({
            "original_feature": feature,
            "representative_feature": representatives[signature],
            "is_representative": (
                feature == representatives[signature]
            )
        })

    reduced_columns = list(representatives.values())
    reduced = df[reduced_columns].copy()

    mapping_df = pd.DataFrame(mapping)

    reduced.insert(0, "isolate", reduced.index)

    reduced.to_csv(
        OUT / "Panaroo_Unique_Pattern_Matrix.csv",
        index=False
    )

    mapping_df.to_csv(
        OUT / "Panaroo_Feature_Pattern_Mapping.csv",
        index=False
    )

    print("Original features:", len(df.columns))
    print("Reduced features:", len(reduced_columns))
    print("Features mapped:", len(mapping_df))
    print(
        "Reduction (%):",
        round(
            (1 - len(reduced_columns) / len(df.columns)) * 100,
            2
        )
    )

    print("\nSaved:")
    print("Panaroo_Unique_Pattern_Matrix.csv")
    print("Panaroo_Feature_Pattern_Mapping.csv")

if __name__ == "__main__":
    main()
