
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PCA_DIR = ROOT / "outputs/pca"

def main():
    for block in ["COG", "KEGG", "Modules", "Stress", "Panaroo"]:
        path = PCA_DIR / block / "PCA_Loadings.csv"
        df = pd.read_csv(path)

        print(f"\n{'=' * 60}")
        print(block)

        for pc in ["PC1", "PC2"]:
            df["absolute_loading"] = df[pc].abs()
            top = df.nlargest(10, "absolute_loading")

            print(f"\nTop 10 features for {pc}:")
            print(
                top[["feature", pc]]
                .to_string(index=False)
            )

if __name__ == "__main__":
    main()
