
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUTPUT = ROOT / "outputs/reports"

FILES = {
    "Stress": "Stress_Feature_Matrix.csv",
    "Modules": "Modules_Feature_Matrix.csv",
    "Panaroo": "Panaroo_Feature_Matrix.csv",
    "Integrated": "Integrated_Feature_Matrix.csv",
}


def inspect_block(name, filename):
    df = pd.read_csv(DATA / filename).set_index("isolate")

    # Find features with identical values across all isolates.
    duplicate_groups = {}
    for col in df.columns:
        signature = tuple(df[col].values)
        duplicate_groups.setdefault(signature, []).append(col)

    duplicates = [
        columns for columns in duplicate_groups.values()
        if len(columns) > 1
    ]

    # Examine feature prevalence.
    prevalence = (df > 0).mean(axis=0) * 100

    print(f"\n{'=' * 65}")
    print(name)
    print("Total features:", len(df.columns))
    print("Unique feature patterns:", len(duplicate_groups))
    print("Groups of identical features:", len(duplicates))

    for group in duplicates[:10]:
        print("Identical:", group[:15])

    print("\nPrevalence distribution:")
    print(prevalence.describe().round(2).to_string())

    rare = prevalence[prevalence <= 10]
    common = prevalence[prevalence >= 90]

    print("\nFeatures present in <=10% of isolates:", len(rare))
    print("Features present in >=90% of isolates:", len(common))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, filename in FILES.items():
        inspect_block(name, filename)

    print("\nFEATURE QUALITY CHECK COMPLETED")


if __name__ == "__main__":
    main()
