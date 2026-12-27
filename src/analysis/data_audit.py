
from pathlib import Path
import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = ROOT / "data/metadata/Isolate_Metadata_and_Target.csv"
PROCESSED_DIR = ROOT / "data/processed"
OUTPUT_DIR = ROOT / "outputs/reports"

FEATURE_FILES = {
    "COG": "COG_Feature_Matrix.csv",
    "KEGG": "KEGG_Feature_Matrix.csv",
    "Modules": "Modules_Feature_Matrix.csv",
    "Stress": "Stress_Feature_Matrix.csv",
    "Panaroo": "Panaroo_Feature_Matrix.csv",
    "Integrated": "Integrated_Feature_Matrix.csv",
}


def audit_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(METADATA_FILE)

    if "isolate" not in metadata.columns:
        raise ValueError("Metadata is missing the isolate column.")

    if "spore_forming" not in metadata.columns:
        raise ValueError("Metadata is missing spore_forming.")

    if metadata["isolate"].duplicated().any():
        raise ValueError("Duplicate isolate IDs in metadata.")

    if metadata[["isolate", "genus", "spore_forming"]].isna().any().any():
        raise ValueError("Missing isolate, genus, or spore-forming values.")

    valid_labels = {"yes", "no"}
    labels = set(
        metadata["spore_forming"].astype(str).str.lower().unique()
    )

    if not labels.issubset(valid_labels):
        raise ValueError(f"Unexpected target labels: {labels}")

    reference_ids = set(metadata["isolate"].astype(str))

    report = {
        "project": "SpaceBio-Agent",
        "status": "passed",
        "metadata": {
            "isolates": len(metadata),
            "genera": int(metadata["genus"].nunique()),
            "spore_forming_distribution": {
                str(k): int(v)
                for k, v in metadata["spore_forming"]
                .value_counts().items()
            },
            "genus_distribution": {
                str(k): int(v)
                for k, v in metadata["genus"]
                .value_counts().items()
            },
        },
        "feature_matrices": {},
        "warnings": [
            "Spore-forming status is strongly confounded with genus.",
            "Only eight non-spore-forming isolates are available.",
            "Predictive performance must be treated as exploratory."
        ],
    }

    for block, filename in FEATURE_FILES.items():
        path = PROCESSED_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing feature matrix: {path}")

        df = pd.read_csv(path)

        if "isolate" not in df.columns:
            raise ValueError(f"{filename} has no isolate column.")

        if df["isolate"].duplicated().any():
            raise ValueError(f"Duplicate isolate IDs in {filename}.")

        matrix_ids = set(df["isolate"].astype(str))

        if matrix_ids != reference_ids:
            raise ValueError(
                f"Isolate mismatch in {filename}. "
                f"Missing: {len(reference_ids - matrix_ids)}, "
                f"Extra: {len(matrix_ids - reference_ids)}"
            )

        features = df.drop(columns=["isolate"])

        numeric_features = features.select_dtypes(include="number")

        if len(numeric_features.columns) != len(features.columns):
            raise ValueError(
                f"Non-numeric features detected in {filename}."
            )

        if features.isna().any().any():
            raise ValueError(f"Missing feature values in {filename}.")

        if not features.map(
            lambda x: pd.notna(x) and abs(float(x)) != float("inf")
        ).all().all():
            raise ValueError(f"Non-finite values in {filename}.")

        report["feature_matrices"][block] = {
            "file": filename,
            "isolates": int(df.shape[0]),
            "features": int(features.shape[1]),
            "missing_values": int(features.isna().sum().sum()),
            "constant_features": int(
                (features.nunique() <= 1).sum()
            ),
        }

    output_file = OUTPUT_DIR / "data_audit_report.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("DATA AUDIT PASSED")
    print(f"Isolates: {len(metadata)}")
    print(f"Genera: {metadata['genus'].nunique()}")

    for block, details in report["feature_matrices"].items():
        print(
            f"{block}: {details['isolates']} isolates, "
            f"{details['features']} features, "
            f"{details['constant_features']} constant"
        )

    print(f"\nReport saved: {output_file}")


if __name__ == "__main__":
    audit_dataset()
