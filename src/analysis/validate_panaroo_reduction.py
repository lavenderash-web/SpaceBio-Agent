
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/reports"

original = pd.read_csv(
    DATA / "Panaroo_Feature_Matrix.csv"
).set_index("isolate")

reduced = pd.read_csv(
    OUT / "Panaroo_Unique_Pattern_Matrix.csv"
).set_index("isolate")

mapping = pd.read_csv(
    OUT / "Panaroo_Feature_Pattern_Mapping.csv"
)

assert original.index.equals(reduced.index), "Isolate order mismatch"
assert mapping["original_feature"].is_unique, "Duplicate original features"
assert set(mapping["original_feature"]) == set(original.columns), "Mapping incomplete"

for _, row in mapping.iterrows():
    original_feature = row["original_feature"]
    representative = row["representative_feature"]

    assert (
        original[original_feature].equals(reduced[representative])
    ), f"Pattern mismatch: {original_feature}"

print("PANAROO REDUCTION VALIDATION PASSED")
print("Original isolates:", len(original))
print("Reduced isolates:", len(reduced))
print("Original features:", len(original.columns))
print("Reduced patterns:", len(reduced.columns))
print("Mapped features:", len(mapping))
print("All original patterns reconstructed exactly.")
