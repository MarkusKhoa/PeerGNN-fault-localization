import pandas as pd

from eval.fault_transfer_report import compare, winner_of


def test_gate_requires_both_directions_and_uses_the_weaker_direction_to_select():
    rows = []
    for row in (7, 8):
        for variant, deltas in {"B": (8, 8, 0), "C": (5, 5, 5)}.items():
            for seed, gain in zip((42, 123, 456), deltas):
                rows.append({
                    "row": row, "variant": variant, "seed": seed, "n_eval": 100,
                    "train_fault": "LL" if row == 7 else "LLL", "test_fault": "LLG",
                    "feeder": "EPRIckt24", "angle_mode": variant, "rank": "hard", "gaussian": False,
                    "top1_pct": 50 + gain, "top3_pct": 80, "top5_pct": 90, "bbe_hops": 10,
                    "delta_top1_pp": gain, "delta_top3_pp": 0, "delta_top5_pp": 0, "delta_bbe_hops": 0.0,
                })
    frame = pd.DataFrame(rows)
    assert winner_of(compare(frame)) == "B"
    # B's smaller effect now loses to C even though B still meets the gate.
    subset = (frame.variant == "B") & (frame.row == 8)
    frame.loc[subset, "delta_top1_pp"] -= 2
    assert winner_of(compare(frame)) == "C"
    # More hops disqualifies C on one direction; one improving seed disqualifies B on the other.
    frame.loc[(frame.variant == "C") & (frame.row == 7), "delta_bbe_hops"] = 0.1
    frame.loc[subset, "delta_top1_pp"] = [12, 0, 0]
    assert winner_of(compare(frame)) is None
