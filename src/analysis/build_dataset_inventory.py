
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
META = ROOT / "data/metadata"
OUT = ROOT / "outputs/reports"

FILES = {
    "COG": DATA / "COG_Feature_Matrix.csv",
    "KEGG": DATA / "KEGG_Feature_Matrix.csv",
    "Modules": DATA / "Modules_Feature_Matrix.csv",
    "Stress": DATA / "Stress_Feature_Matrix.csv",
    "Panaroo_original": DATA / "Panaroo_Feature_Matrix.csv",
    "Panaroo_reduced": OUT / "Panaroo_Unique_Pattern_Matrix.csv",
}

def main():
    metadata = pd.read_csv(
        META / "Isolate_Metadata_and_Target.csv"
    )

    metadata_ids = set(metadata["isolate"])

    rows = []

    for name, path in FILES.items():
        df = pd.read_csv(path)

        isolate_ids = set(df["isolate"])
        feature_columns = [
            col for col in df.columns if col != "isolate"
        ]

        rows.append({
            "dataset": name,
            "file": str(path.relative_to(ROOT)),
            "isolates": len(isolate_ids),
            "features": len(feature_columns),
            "matches_metadata": isolate_ids == metadata_ids,
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_columns": int(
                df.drop(columns="isolate").T.duplicated().sum()
            ),
        })

    inventory = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(
        OUT / "dataset_inventory.csv", index=False
    )

    print(inventory.to_string(index=False))

    if not inventory["matches_metadata"].all():
        raise ValueError("An isolate set does not match metadata.")

    if (inventory["missing_values"] > 0).any():
        raise ValueError("Missing values detected.")

    print("\nDATASET INVENTORY VALIDATED")

if __name__ == "__main__":
    main()
