"""Choose one inference arm from all five completed source-pool validations."""
import json
from datetime import datetime, timezone

import pandas as pd

from summarize_peer_source_cv import summarize
from select_peer_source_recipe import ARMS, STUDY


POOLS = (2, 3, 7, 8, 9)


def main():
    root = STUDY / "source_feeder_cv"
    pending = [row for row in POOLS if not (root / f"row{row}/selection.json").exists()]
    if pending:
        raise SystemExit(f"Common selection pending source pools {pending}")
    ranks = {}
    for row in POOLS:
        summarize(row)
        selected = json.loads((root / f"row{row}/selection.json").read_text())
        ranks[row] = selected["mean_rank"]
    table = pd.DataFrame(ranks).reindex(ARMS)
    mean = table.mean(axis=1)
    winner = min(ARMS, key=mean.get)
    sensitivity = {str(row): min(ARMS, key=table.drop(columns=row).mean(axis=1).get) for row in POOLS}
    table.assign(mean_rank=mean).to_csv(root / "common_rank_by_pool.csv", index_label="arm")
    result = dict(selected=winner, source_pools=POOLS, mean_rank=mean.to_dict(),
                  leave_one_pool_out=sensitivity, created_utc=datetime.now(timezone.utc).isoformat(),
                  protocol="common_selection_protocol.md")
    staging = root / "common_selection.tmp"
    staging.write_text(json.dumps(result, indent=2), encoding="utf8")
    staging.replace(root / "common_selection.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
