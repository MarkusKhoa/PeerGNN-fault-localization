"""Fit a small physical logit correction on the backbone's source validation split."""
import argparse
import json

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_paper_noise import PEER, REPORTS, SPLITS, Source, checkpoint_sources, load_test_dataset
from models.proposed.contrast_gnn import scenario_rank, neighbour_max
from training.dataset import split_train_val

FEATURES = ("backbone_logit", "signed_rise_rank", "sag_rank", "rise_peak_rank",
            "sag_peak_rank", "rise_tail", "sag_tail", "coincident_rise_sag")
VOLTAGE_FEATURES = FEATURES + ("abs_voltage_angle_rank", "angle_peak_rank", "angle_tail",
                               "sag_angle_tail", "sag_tail_without_rise", "angle_tail_without_rise")
CANDIDATE_FEATURES = ("backbone_logit", "candidate_sag_rank", "candidate_abs_voltage_angle_rank")


def candidate_evidence(x, logits):
    scores = torch.as_tensor(logits, device=x.device)
    values, ids = scores.topk(min(5, scores.shape[1]), dim=1)
    sag = (x[..., 6]-x[..., 2]).gather(1, ids)
    angle = (x[..., 3]-x[..., 7]).abs().gather(1, ids)
    signals = torch.stack((sag, angle), dim=-1)
    pairs = signals.unsqueeze(2) - signals.unsqueeze(1)
    rank = ((pairs > 0).float() + 0.5*(pairs == 0).float()).mean(dim=2)
    return torch.cat(((values-values[:, :1]).unsqueeze(-1),rank),dim=-1), ids


def evidence(x, edges, logits, voltage=False):
    rise = x[..., 0] - x[..., 4]
    sag = x[..., 6] - x[..., 2]
    pair = torch.stack([rise,sag], dim=-1)
    peak = pair - neighbour_max(pair, *edges)
    ranks = scenario_rank(torch.cat((pair,peak), dim=-1))
    tails = ranks[..., :2].pow(8)
    z = torch.as_tensor(logits, device=x.device)
    z = z-z.amax(dim=1,keepdim=True)
    base = torch.cat((z.unsqueeze(-1), ranks, tails, tails.prod(-1,keepdim=True)),dim=-1)
    if not voltage:
        return base
    angle = (x[..., 3:4]-x[..., 7:8]).abs()
    angle_ranks = scenario_rank(torch.cat([angle,angle-neighbour_max(angle,*edges)],dim=-1))
    angle_tail = angle_ranks[..., :1].pow(8)
    sag_tail, weak_rise = tails[..., 1:2], 1-tails[..., :1]
    return torch.cat([base, angle_ranks, angle_tail, sag_tail*angle_tail, sag_tail*weak_rise,
                      angle_tail*weak_rise],dim=-1)


def fit(blocks):
    identity = np.zeros(blocks[0][0].shape[-1])
    identity[0] = 1
    def objective(weights):
        loss = 0.
        grad = np.zeros_like(weights)
        for x, y in blocks:
            valid = y >= 0
            if not valid.all():
                x, y = x[valid], y[valid]
            if not len(y):
                continue
            logits = x @ weights
            norm = logsumexp(logits,axis=1)
            rows = np.arange(len(y))
            loss += np.mean(norm-logits[rows,y])
            p = np.exp(logits-norm[:,None])
            p[rows,y] -= 1
            grad += np.einsum("bn,bnk->k",p,x)/len(y)
        delta = weights-identity
        return loss/len(blocks)+.03*(delta@delta), grad/len(blocks)+.06*delta
    result = minimize(objective,identity,method="L-BFGS-B",jac=True,bounds=[(.4,2.5)]+[(-4,4)]*(len(identity)-1))
    if not result.success:
        raise ValueError(result.message)
    return result.x


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",type=int,required=True,choices=SPLITS)
    parser.add_argument("--run")
    parser.add_argument("--periodic-voltage",action="store_true")
    parser.add_argument("--shortlist",action="store_true",help="Rerank the Gaussian periodic model's top five nodes")
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    row,seed=args.row,args.seed
    root=REPORTS/"peer_noise_transfer"
    train_row=4 if row in (2,6) else row
    if args.periodic_voltage or args.shortlist:
        source=next(s for s in checkpoint_sources(row, REPORTS/"paper_noise/training/20261127T055843Z")
                    if s.model == PEER and s.seed == seed)
    else:
        if not args.run:
            parser.error("--run is required for linear calibration")
        source=Source("PeerGNN linear",seed,root/"training"/args.run/f"peer_linear_row{train_row}/seed_{seed}/summary.json",root/"configs")
    device=torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(2)
    encode=source.load(device)
    saved=json.loads(source.summary.read_text())
    train,_=load_test_dataset(REPORTS.parent,saved["split"],role="train")
    _,validation=split_train_val(train,fraction=saved["val_fraction"],seed=seed,forbidden_feeders=tuple(saved["test_feeders"]),mode=saved["val_split"])
    if len(validation) != round(saved["val_fraction"] * len(train)):
        raise ValueError("Unexpected source validation split size")
    collection=[]
    feeders=[]
    rng=np.random.default_rng(90421+seed)
    for key, ids in validation.grouped_local_indices().items():
        cache=validation.feeder_cache(*key)
        n=min(len(ids),128)
        selected=rng.choice(ids,n,replace=False)
        edges=cache.edge_index.to(device)
        rms=torch.tensor(saved["selected"]["noise_rms"][key[0]],device=device)
        rows=[]
        labels=[]
        for offset in range(0,n,16):
            chunk=selected[offset:offset+16]
            x=torch.from_numpy(cache.batch.features[chunk]).to(device)
            z=torch.from_numpy(rng.standard_normal(tuple(x[...,:8].shape),dtype=np.float32)).to(device)
            sigma=torch.tensor(rng.choice([0.,.01,.03162278,.1],size=len(chunk)),device=device,dtype=x.dtype)
            x=x.clone()
            x[...,:8]+=z*rms*sigma[:,None,None]
            logits=encode(x,edges)
            if args.shortlist:
                features,candidates=candidate_evidence(x,logits)
                matches=candidates.cpu().numpy()==cache.batch.targets[chunk,None]
                labels.append(np.where(matches.any(axis=1),matches.argmax(axis=1),-1))
            else:
                features=evidence(x,edges,logits,args.periodic_voltage)
                labels.append(cache.batch.targets[chunk])
            rows.append(features.cpu().numpy())
        collection.append((np.concatenate(rows),np.concatenate(labels)))
        feeders.append(key[0])
    checks=[]
    for i, (x,y) in enumerate(collection):
        weights=fit(collection[:i]+collection[i+1:])
        pred=(x@weights).argmax(1)
        checks.append(dict(feeder=feeders[i],events=len(y),top1=float((pred==y).mean()),parent=float((x[:,:,0].argmax(1)==y).mean())))
    weights=fit(collection)
    directory="shortlist_calibration" if args.shortlist else ("voltage_calibration" if args.periodic_voltage else "calibration")
    path=root/directory/f"row{train_row}_{seed}.json"
    path.parent.mkdir(exist_ok=True)
    names = CANDIDATE_FEATURES if args.shortlist else (VOLTAGE_FEATURES if args.periodic_voltage else FEATURES)
    path.write_text(json.dumps(dict(features=names,weights=weights.tolist(),source_holdouts=checks,
                                   checkpoint=str(source.summary), configs=str(source.configs)),indent=2))
    print(path,checks,flush=True)


if __name__=='__main__':
    main()
