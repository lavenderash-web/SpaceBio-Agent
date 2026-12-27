
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PCA_DIR = ROOT / "outputs" / "pca"
REPORT_DIR = ROOT / "outputs" / "reports"

BLOCKS = ["COG", "KEGG", "Modules", "Stress", "Panaroo"]

def main():
    evidence = {}

    for block in BLOCKS:
        folder = PCA_DIR / block

        variance = pd.read_csv(folder / "PCA_Explained_Variance.csv")
        loadings = pd.read_csv(folder / "PCA_Loadings.csv")
        metadata = json.loads(
            (folder / "PCA_Analysis_Metadata.json").read_text()
        )

        scores = pd.read_csv(folder / "PCA_Scores.csv")

        top_features = {}
        for pc in ["PC1", "PC2"]:
            if pc in loadings.columns:
                top = (
                    loadings.assign(abs_loading=loadings[pc].abs())
                    .sort_values("abs_loading", ascending=False)
                    .head(10)
                )
                top_features[pc] = [
                    {
                        "feature": str(row.iloc[0]),
                        "loading": float(row[pc])
                    }
                    for _, row in top.iterrows()
                ]

        evidence[block] = {
            "analysis_metadata": metadata,
            "variance_explained": variance.to_dict("records"),
            "top_loading_features": top_features,
            "genus_counts": scores["genus"].value_counts().to_dict(),
            "spore_status_counts": (
                scores["spore_forming"].value_counts().to_dict()
            ),
            "figures": [
                f"outputs/pca/{block}/figures/PCA_PC1_PC2.png",
                f"outputs/pca/{block}/figures/PCA_Scree_Plot.png"
            ]
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "pca_evidence_report.json"
    output.write_text(json.dumps(evidence, indent=2, default=str))

    print(f"PCA evidence report saved: {output}")
    print(f"Feature blocks included: {len(evidence)}")

if __name__ == "__main__":
    main()
