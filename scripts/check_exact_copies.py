"""Count bit-for-bit copies between each test feeder and the training feeders (single-line-to-ground scenarios).

Run by hand: python scripts/check_exact_copies.py. Nothing is trained. A scenario is a copy when its whole feature matrix
(nodes x nine channels) is identical to a scenario of another feeder, so only feeders with the same number of nodes can
match. The earlier fresh-feeder check covered EPRI ckt7 and IEEE 37; this one covers DISCO p21 and EPRI ckt24 and repeats
the first two as a cross-check. Writes reports/fresh_feeders/exact_copy_check_<date>.json.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders import load_scenario_batch  # noqa: E402
from data.paths import require_data_root  # noqa: E402
from eval.fresh_feeder import scenario_hashes  # noqa: E402
from eval.leakage import exact_overlap  # noqa: E402
from training.config import load_train_config  # noqa: E402

TRAIN_FEEDERS = ("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23", "IEEElv")
TEST_FEEDERS = ("DISCOp21", "EPRIckt24", "EPRIckt7", "IEEE37")


def main() -> None:
    config = load_train_config(ROOT / "configs" / "train.yaml", repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    train = {name: load_scenario_batch(data_root, name, "SLG") for name in TRAIN_FEEDERS}
    train_hashes = {name: scenario_hashes(np.asarray(batch.features)) for name, batch in train.items()}
    result: dict[str, object] = {"date": date.today().isoformat(), "fault_type": "SLG", "train_feeders": list(TRAIN_FEEDERS),
                                 "test": {}}
    for test_name in TEST_FEEDERS:
        test = load_scenario_batch(data_root, test_name, "SLG")
        test_hashes = scenario_hashes(np.asarray(test.features))
        per_train = {}
        for name, batch in train.items():
            comparable = int(batch.n_nodes) == int(test.n_nodes)
            per_train[name] = {"same_node_count": comparable, "copies": exact_overlap(test_hashes, train_hashes[name]) if comparable else 0}
        result["test"][test_name] = {"scenarios": len(test_hashes), "nodes": int(test.n_nodes),
                                     "copies_total": sum(v["copies"] for v in per_train.values()), "per_training_feeder": per_train}
        print(test_name, "scenarios", len(test_hashes), "copies", result["test"][test_name]["copies_total"])
    out = ROOT / "reports" / "fresh_feeders" / f"exact_copy_check_{date.today().strftime('%Y%m%d')}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
