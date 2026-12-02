from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphguard.data import generate_synthetic

if __name__ == "__main__":
    path = Path("data/sample_transactions.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic().to_csv(path, index=False)
    print(f"Wrote explicitly synthetic sample: {path} (1,200 transactions)")
