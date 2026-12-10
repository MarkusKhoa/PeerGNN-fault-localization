"""Isolated path-fit study. Use --resume RUN_ID explicitly to continue a run."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.paths import require_data_root
from data.splits import SplitSpec
from eval.rescore import load_test_dataset, load_trained_model
from models.proposed.peer_path_fit import PeerPathFit
from scripts.run_ll_backbone_compare import load_locations, partition
from scripts.run_paper_noise import SPLITS
from scripts.run_peer_fault_features import PEER_ARM, load_checkpoint, checkpoint_path
from scripts.run_peer_study import SOURCE, UNSEEN, build_model
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset, split_train_val
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _make_batcher, _train_ggnn, setup_logger
from training.seeds import seed_everything

REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "peer_path_fit"
CONFIG = ROOT / "configs/peer_path_fit.json"
ROBUST = REPORTS / "robustness_ablation/peergnn-full/training"
TRANSFER = REPORTS / "fault_transfer/gaussian-row7-row8"
PAPER = REPORTS / "paper_noise"
FAULT = {"row2":"SLG", "row3":"SLG", "row7":"LL", "row8":"LLL", "row9":"LLG",
         "SLG_to_LL":"SLG", "LLG_to_LL":"LLG"}


def run_directory(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):
        raise ValueError("Invalid run identifier")
    path=(OUTPUT/run_id).resolve()
    if path.parent!=OUTPUT.resolve():
        raise ValueError("Run is outside the study output directory")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(out):
    errors = []
    with zipfile.ZipFile(out/"legacy_source.zip", "x", zipfile.ZIP_DEFLATED) as archive, (
        out/"legacy_sha256.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path","bytes","sha256","in_source_zip"])
        def record(p):
            src = p.suffix in {".py", ".yaml", ".yml", ".toml"} or p.parent == ROOT
            writer.writerow([p.relative_to(ROOT).as_posix(), p.stat().st_size, digest(p), int(src)])
            if src:
                archive.write(p, p.relative_to(ROOT))
        for base in ("models","configs","scripts","training","eval","data","metrics","inspection","tests","reports"):
            for directory, dirs, files in os.walk(ROOT/base, onerror=lambda e: errors.append(str(e))):
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".pytest_cache", "peer_path_fit"}]
                for name in files:
                    if not name.endswith((".tmp", ".pyc")):
                        record(Path(directory)/name)
        for name in ("readme.md","pyproject.toml","metadata.csv"):
            record(ROOT/name)
    (out/"snapshot_scan.json").write_text(json.dumps({"unreadable_directories":errors}, indent=2))


def verify_snapshot(out):
    with (out/"legacy_sha256.csv").open(encoding="utf8") as stream:
        records = list(csv.DictReader(stream))
    changes = [r["path"] for r in records if not (ROOT/r["path"]).is_file()
               or digest(ROOT/r["path"]) != r["sha256"]]
    with zipfile.ZipFile(out/"legacy_source.zip") as z:
        sources = [r for r in records if int(r["in_source_zip"])]
        bad_backup = [r["path"] for r in sources if hashlib.sha256(z.read(r["path"])).hexdigest()!=r["sha256"]]
    result = dict(files=len(records), backed_up=len(sources), changed=changes, corrupt_backup=bad_backup)
    (out/"integrity.json").write_text(json.dumps(result, indent=2))
    if changes or bad_backup:
        raise RuntimeError(f"Legacy verification failed: {result}")
    return result


def parent_paths(protocol, seed):
    if protocol.endswith("_to_LL"):
        path = checkpoint_path(None, FAULT[protocol], "baseline", seed)
        return ROOT/"configs/experiments/contrast_gnn_robust_hard_aug.yaml", path
    if protocol == "row2":
        run, conf, stem = ROBUST, ROBUST/"configs", "contrast_gnn_robust_hard_aug"
    elif protocol in {"row7","row8"}:
        run, conf = TRANSFER/"20261127T030038Z", TRANSFER/"configs"
        stem = "peergnn_gaussian_"+protocol
    else:
        run, conf = PAPER/"training/20261127T055843Z", PAPER/"configs"
        stem = "peergnn_gaussian_"+protocol
    return conf/(stem+".yaml"), run/stem/f"seed_{seed}"/"artifacts/contrast_gnn.pt"


def parent_model(protocol, seed, calibration=None):
    cfg, weights = parent_paths(protocol, seed)
    spec = load_experiment(cfg)
    if protocol.endswith("_to_LL"):
        saved = load_checkpoint(None, FAULT[protocol], "baseline", seed)
        peer = build_model(spec, PEER_ARM, saved["calibration"] if calibration is None else calibration, seed)
        if calibration is None:
            peer.load_state_dict(saved["state"])
    elif calibration is None:
        run = weights.parents[3]
        peer = load_trained_model(run, cfg.stem, seed, cfg.parent).scorer
    else:
        from models.baselines.factory import build_scorer
        peer = build_scorer(spec, seed=seed, overrides={"noise_rms":calibration})
    return peer, spec


def make_arm(protocol, seed, arm, calibration):
    peer, _ = parent_model(protocol, seed, calibration)
    return PeerPathFit(peer, arm, "same" if protocol.endswith("_to_LL") else "off")


def source_data(protocol, config):
    if protocol.startswith("row"):
        return load_test_dataset(ROOT, SPLITS[int(protocol[3:])], role="train")[0]
    proto = yaml.safe_load(config.protocol_path.read_text(encoding="utf8"))
    root = require_data_root(ROOT, proto["data"]["extracted_candidates"])
    return ScenarioGraphDataset(root, SplitSpec(protocol, SOURCE, UNSEEN, (FAULT[protocol],)), role="train")


def train(out, settings, logger):
    config = load_train_config(ROOT/"configs/train.yaml", repo_root=ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for protocol in settings["protocols"]:
        dataset = source_data(protocol, config)
        for seed in settings["seeds"]:
            cfg, parent = parent_paths(protocol, seed)
            spec = load_experiment(cfg)
            if protocol.endswith("_to_LL"):
                fit,val = partition(dataset, load_locations(seed), FAULT[protocol], False)
                expected = load_checkpoint(None, FAULT[protocol], "baseline", seed)["calibration"]
            else:
                fit,val = split_train_val(dataset, fraction=spec.val_fraction, seed=seed,
                                          forbidden_feeders=UNSEEN, mode=spec.val_split)
                summary = json.loads((parent.parents[1]/"summary.json").read_text(encoding="utf8"))
                assert (len(fit),len(val)) == (summary["n_train"],summary["val_metrics"]["n_scenarios"])
                expected = summary["selected"]["noise_rms"]
            rms = fit_robustness_calibration(fit, seed=seed, deadband=False)["noise_rms"]
            for name in expected:
                np.testing.assert_allclose(rms[name], expected[name], rtol=1e-10)
            for arm in settings["arms"]:
                path = out/"checkpoints"/f"{protocol}_{arm}_{seed}.pt"
                if path.exists():
                    previous=torch.load(path,map_location="cpu",weights_only=True)
                    if (previous["protocol"],previous["arm"],previous["seed"],previous["parent_hash"])!=(
                            protocol,arm,seed,digest(parent)):
                        raise ValueError(f"Checkpoint provenance mismatch: {path}")
                    continue
                seed_everything(seed)
                model = make_arm(protocol,seed,arm,rms).to(device)
                seed_everything(seed)
                model,loss,epochs = _train_ggnn(model,fit,val,learning_rate=spec.learning_rate,
                    epochs=spec.epochs,patience=spec.patience,seed=seed,device=device,logger=logger,
                    model_id=path.stem,batcher=_make_batcher(config,spec.message_steps))
                if not np.isfinite(loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise RuntimeError(f"Invalid fit for {path}")
                tmp = path.with_suffix(".tmp")
                torch.save(dict(state=model.state_dict(),calibration=rms,epochs=epochs,
                                parent=str(parent.relative_to(ROOT)),parent_hash=digest(parent),
                                protocol=protocol,seed=seed,arm=arm),tmp)
                tmp.replace(path)
                logger.info("Completed %s",path.name)
        del dataset, fit, val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume")
    parser.add_argument("--phase",choices=["all","train","evaluate","report","verify"],default="all")
    args = parser.parse_args()
    out = run_directory(args.resume or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        snapshot(out)
    if not (out/"legacy_sha256.csv").is_file():
        raise ValueError("Run is missing its original inventory")
    settings = json.loads(CONFIG.read_text(encoding="utf8"))
    manifest = dict(settings=settings,model_sha256=digest(ROOT/"models/proposed/peer_path_fit.py"),
                    torch=str(torch.__version__),seeds=settings["seeds"])
    path=out/"manifest.json"
    if path.is_file() and json.loads(path.read_text())!=manifest:
        raise ValueError("Run configuration or model differs from the recorded manifest")
    if not path.is_file():
        path.write_text(json.dumps(manifest,indent=2))
    (out/"checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(4)
    logger=setup_logger(out/"run.log")
    if args.phase in ("train","all"):
        train(out,settings,logger)
    if args.phase in ("evaluate","all"):
        from scripts.peer_path_fit_evaluation import evaluate
        evaluate(out,settings)
    if args.phase in ("verify","report","all"):
        print(verify_snapshot(out),flush=True)
    if args.phase in ("report","all"):
        from scripts.peer_path_fit_report import publish
        publish(out)


if __name__ == "__main__":
    main()
