import pandas as pd
import pytest

from scripts.build_current_comparison import TRANSFER_METRICS, transfer_ranking


def test_unrounded_votes_and_joint_winners_per_transfer():
    rows = []
    for split in (7, 8):
        for model in ("a", "b"):
            for seed in (42, 123, 456):
                scores = dict.fromkeys(TRANSFER_METRICS, 0.5)
                if model == "a" and split == 7:
                    scores.update(top1=0.5000001, bbe_norm=0.5000001)
                rows.append(dict(row=split, model=model, seed=seed, n_eval=2928, **scores))
    data = pd.DataFrame(rows)
    ranked = transfer_ranking(data).set_index(["row", "model"])
    assert ranked.votes.to_dict() == {(7, "a"): 5, (7, "b"): 5, (8, "a"): 6, (8, "b"): 6}
    assert ranked.loc[(7, "a"), "top1_rank"] == ranked.loc[(7, "b"), "bbe_norm_rank"] == 1
    with pytest.raises(ValueError, match="seeds"):
        transfer_ranking(data.iloc[1:])
