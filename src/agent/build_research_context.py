
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "outputs" / "reports"
OUTPUT = REPORTS / "research_context.json"

def read_json(name):
    return json.loads((REPORTS / name).read_text())

def build_cohort_summary():
    metadata_path = ROOT / "data" / "metadata" / "Isolate_Metadata_and_Target.csv"
    df = pd.read_csv(metadata_path)

    required = {"isolate", "spore_forming"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {required - set(df.columns)}")

    if df["isolate"].isna().any() or df["isolate"].duplicated().any():
        raise ValueError("Invalid isolate IDs: missing or duplicate values.")

    if df["spore_forming"].isna().any():
        raise ValueError("Missing spore-forming labels.")

    labels = set(df["spore_forming"].unique())
    if not labels.issubset({"yes", "no"}) or labels != {"yes", "no"}:
        raise ValueError(f"Unexpected spore-forming labels: {labels}")

    return {
        "total_isolates": int(df["isolate"].nunique()),
        "spore_forming": int((df["spore_forming"] == "yes").sum()),
        "non_spore_forming": int((df["spore_forming"] == "no").sum())
    }
def read_csv(name):
    return pd.read_csv(REPORTS / name).replace(
        {float("nan"): None}
    ).to_dict("records")

def main():
    cohort = build_cohort_summary()
    context = {
        "project": {
            "title": "An Agentic Bioinformatics System for Investigating Microbial Stress-Adaptation Mechanisms",
            "organisms": "63 heat-shock-tolerant bacterial isolates",
            "heat_treatment": "80 degrees C for 15 minutes",
            "research_target": "Explore genomic and functional differences associated with spore-forming status"
        },
        "cohort_summary": cohort,
        "data_audit": read_json("data_audit_report.json"),
        "feature_profile": read_json("feature_profile_summary.json"),
        "pca_evidence": read_json("pca_evidence_report.json"),
        "dataset_inventory": read_csv("dataset_inventory.csv"),
        "genus_variance_decomposition": read_csv(
            "PCA_Genus_Variance_Decomposition.csv"
        ),
        "pca_group_descriptives": read_csv(
            "PCA_Group_Descriptive_Statistics.csv"
        ),
        "pca_group_exploratory_tests": read_csv(
            "PCA_Group_Separation_Exploratory.csv"
        ),
        "redundancy_summary": read_csv("redundancy_summary.csv"),
        "panaroo_pattern_mapping": (
            "outputs/reports/Panaroo_Feature_Pattern_Mapping.csv"
        ),
        "scientific_constraints": [
            f"The cohort contains {cohort['spore_forming']} spore-forming "
            f"and {cohort['non_spore_forming']} non-spore-forming isolates "
            f"out of {cohort['total_isolates']} total isolates.",
            "Spore-forming status is strongly confounded with genus.",
            (
                f"There are {cohort['spore_forming']} spore-forming and only "
                f"{cohort['non_spore_forming']} non-spore-forming isolates."
            ),
            "Do not interpret associations as causal effects.",
            "Do not claim generalizable supervised prediction.",
            "COG, KEGG and Modules PCA variation is strongly structured by genus.",
            "Integrated features overlap with other feature blocks and are not independent confirmation.",
            "Panaroo duplicate presence patterns do not imply identical biological functions.",
            "NaN statistical test results must be reported as not computable, not as non-significant.",
            "Distinguish previously generated results from newly calculated results and hypotheses."
        ]
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(context, indent=2, default=str))

    print("Research context generated.")
    print("Sections:", len(context))
    print("Output:", OUTPUT)

if __name__ == "__main__":
    main()
