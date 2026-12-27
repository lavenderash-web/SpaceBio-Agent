
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "outputs" / "reports"
OUTPUT = REPORTS / "research_context.json"

def read_json(name):
    return json.loads((REPORTS / name).read_text())

def read_csv(name):
    return pd.read_csv(REPORTS / name).replace(
        {float("nan"): None}
    ).to_dict("records")

def main():
    context = {
        "project": {
            "title": "An Agentic Bioinformatics System for Investigating Microbial Stress-Adaptation Mechanisms",
            "organisms": "63 heat-shock-tolerant bacterial isolates",
            "heat_treatment": "80 degrees C for 15 minutes",
            "research_target": "Explore genomic and functional differences associated with spore-forming status"
        },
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
            "Spore-forming status is strongly confounded with genus.",
            "There are 55 spore-forming and only 8 non-spore-forming isolates.",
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
