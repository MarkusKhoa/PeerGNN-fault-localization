"""Measure clean-to-noisy movement at matched inputs and learned numeric embeddings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import REPORTS, SPLITS, PEER, checkpoint_sources, noise_rms, gaussian_noise, load_test_dataset
from eval.rescore import load_trained_model
from models.proposed.contrast_gnn import CONTRAST_NAMES, node_features


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    row = 7
    cohort = json.loads((REPORTS/"paper_noise/results/cohort_row7.json").read_text())
    dataset, _ = load_test_dataset(REPORTS.parent,SPLITS[row])
    cache = dataset.feeder_cache(cohort["feeder"],cohort["fault"])
    batch = cache.batch
    cohort_ids = np.array(cohort["indices"])
    ids = np.sort(np.random.default_rng(551).choice(cohort_ids,96,replace=False))
    rms = noise_rms(cache,cohort_ids,"cpu")
    raw = ["I_fault","angle_I_fault","V_fault","angle_V_fault","I_pre","angle_I_pre","V_pre","angle_V_pre"]
    delta = ["delta_"+c for c in raw[:4]]
    features = raw + delta + ["abs_"+c for c in delta] + ["V_ratio_1e-3","V_ratio_1e-2","I_ratio_1e-3"]
    for statistic in ["rank","maxnorm","type_z"]:
        features.extend(f"{statistic}_{name}" for name in CONTRAST_NAMES)
    outputs = []
    for seed in (42,123,456):
        root = REPORTS/"peer_noise_transfer/training/20261129T155544Z"
        if not (root / f"peer_linear_row7/seed_{seed}/summary.json").exists():
            continue
        parent = next(s for s in checkpoint_sources(row,root) if s.model == PEER and s.seed==seed)
        for version, model in [
            ("periodic",load_trained_model(parent.summary.parents[2],parent.summary.parents[1].name,seed,parent.configs).scorer),
            ("linear",load_trained_model(root,"peer_linear_row7",seed,REPORTS/"peer_noise_transfer/configs").scorer),
        ]:
            for db in (40,30,20):
                drift = np.zeros(len(features))
                for chunk in np.array_split(ids,24):
                    x = torch.from_numpy(batch.features[chunk])
                    z = np.concatenate([gaussian_noise((1,batch.n_nodes,8),seed=cohort["noise_seeds"][0],feeder_index=int(batch.feeder_index[0]),start=int(i)) for i in chunk])
                    y = x.clone()
                    y[:,:,:8] += torch.from_numpy(z)*rms*10**(-db/20)
                    kind = x[0,:,8].long().clamp(0,model.n_types-1)
                    f = node_features(x,kind,model.n_types)[0]
                    g = node_features(y,kind,model.n_types)[0]
                    difference = model.num_emb(g)-model.num_emb(f)
                    energy = difference.reshape(*f.shape,model.d_embed).square().sum(dim=(0,1,3))
                    drift += energy.numpy()
                for name, value in zip(features,drift):
                    outputs.append(dict(row=row,seed=seed,version=version,db=db,feature=name,n_events=len(ids),drift_share=value/drift.sum()))
    pd.DataFrame(outputs).to_csv(REPORTS/"peer_noise_transfer/embedding_drift.csv",index=False)


if __name__ == "__main__":
    main()
