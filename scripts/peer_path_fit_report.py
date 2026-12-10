"""Bilingual Word reports and auditable tables from complete event shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from docx import Document
from docx.shared import Inches, Pt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reports.peer_architecture_review.make_figures import CASES,read_cases
from scripts.peer_path_fit_evaluation import case_dataset, save, summarize_events
from scripts.run_paper_noise import METRICS
from scripts.run_peer_path_fit import PAPER, parent_paths, make_arm, digest, run_directory

CASE_INFO={c[0]:c for c in CASES}
ARMS=("parent","gate","raw_gate","fixed","fit_only","permuted")
INDEX=["case","condition","arm","seed"]
CONTROLS={"GraphSAGE f43","GGNN f43","GAT f43","GAT raw9","PeerGNN no-depth"}


def archive_controls():
    output=[]
    for case,data in read_cases().items():
        controls=data[data.model.isin(CONTROLS)|data.model.str.startswith(("Edge cut","sweep_gnn"))].copy()
        controls["case"],controls["condition"]=""+case,"clean"
        output.append(controls.rename(columns={"model":"arm"})[INDEX+list(METRICS)])
    noisy=pd.read_csv(PAPER/"results/by_seed.csv",dtype={"condition":str})
    noisy=noisy[noisy.condition.eq("30") & (noisy.model.isin(CONTROLS)|noisy.model.str.startswith("Edge cut"))].copy()
    noisy["case"]="row"+noisy.row.astype(str)
    output.append(noisy.rename(columns={"model":"arm"})[INDEX+list(METRICS)])
    return pd.concat(output,ignore_index=True).assign(source="archive")


def paired_interval(paired, iterations=2000):
    """Resample locations, keeping matched models, events and seed labels together."""
    deltas=paired.assign(delta=paired.top1_new-paired.top1_old).groupby("target").delta.agg(["sum","count"])
    rng=np.random.default_rng(2026)
    sums,counts=deltas["sum"].to_numpy(),deltas["count"].to_numpy()
    draws=rng.integers(0,len(deltas),size=(iterations,len(deltas)))
    return np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])


def paired_metrics(paired,iterations=2000):
    """One common location resample for both models and every seed; recompute F1."""
    locations=np.sort(paired.target.unique())
    simple=[m for m in METRICS if m!="f1_weighted"]
    values=np.zeros((len(locations),len(simple)))
    counts=np.zeros(len(locations))
    runs=[]
    for _,g in paired.groupby("seed"):
        li=np.searchsorted(locations,g.target)
        counts+=np.bincount(li,minlength=len(locations))
        for j,m in enumerate(simple):
            np.add.at(values[:,j],li,g[m+"_new"]-g[m+"_old"])
        target=g.target.to_numpy()
        preds=[g[c].to_numpy() for c in ("predicted_old","predicted_new")]
        n=int(max(target.max(),*(p.max() for p in preds)))+1
        runs.append((li,target,preds,n))
    def delta_f1(weights):
        result=[]
        for li,target,preds,n in runs:
            w=weights[li]
            support=np.bincount(target,weights=w,minlength=n)
            scores=[]
            for pred in preds:
                tp=np.bincount(target,weights=w*(pred==target),minlength=n)
                denom=support+np.bincount(pred,weights=w,minlength=n)
                scores.append(np.sum(support*2*tp/np.maximum(denom,1))/w.sum())
            result.append(scores[1]-scores[0])
        return np.mean(result)
    estimate=np.r_[values.sum(0)/counts.sum(),delta_f1(np.ones(len(locations)))]
    result=np.empty((iterations,len(simple)+1))
    rng=np.random.default_rng(2026)
    for i in range(iterations):
        w=np.bincount(rng.integers(len(locations),size=len(locations)),minlength=len(locations))
        result[i,:-1]=(values*w[:,None]).sum(0)/(w*counts).sum()
        result[i,-1]=delta_f1(w)
    lo,hi=np.quantile(result,[.025,.975],axis=0)
    return [dict(metric=m,delta=d,ci_low=l,ci_high=h)
            for m,d,l,h in zip(simple+["f1_weighted"],estimate,lo,hi)]


def paired_events(events,old,new):
    cols=["seed","scenario","target"]
    one,two=(events[events.arm.eq(a)] for a in (old,new))
    seeds=set(one.seed)&set(two.seed)
    one,two=one[one.seed.isin(seeds)],two[two.seed.isin(seeds)]
    p=one.merge(two,on=cols,how="inner",suffixes=("_old","_new"),validate="one_to_one")
    if len(p)!=len(one) or len(p)!=len(two):raise ValueError("Unmatched events")
    return p


def aggregate(out,preview):
    by_seed,transitions,replay,gates,examples,intervals=[],[],[],[],[],[]
    archived_noise=pd.read_csv(PAPER/"results/by_seed.csv",dtype={"condition":str})
    archived_clean=read_cases()
    replay_events=[]
    for case,train,test,feeder,row,count in CASES:
        groups=[]
        for arm in ARMS:
            for seed in (42,123,456):
                path=out/"scoring"/f"{case}_{arm}_{seed}.csv"
                if not path.exists():
                    if preview:continue
                    raise FileNotFoundError(path)
                events=pd.read_csv(path,dtype={"condition":str})
                expected_conditions={"clean","30"} if row else {"clean"}
                if set(events.condition)!=expected_conditions: raise ValueError(path)
                if not (events["case"].eq(case)&events.arm.eq(arm)&events.seed.eq(seed)).all():
                    raise ValueError(f"Wrong identities in {path}")
                for condition,g in events.groupby("condition"):
                    n=count if condition=="clean" else 1024
                    if len(g)!=n or g.scenario.nunique()!=n: raise ValueError(path)
                    if not np.isfinite(g[["top1","top3","top5","bbe_norm","wbe_norm"]]).all().all():
                        raise ValueError(f"Nonfinite metrics in {path}")
                    scores=summarize_events(g)
                    by_seed.append(dict(case=case,seed=seed,arm=arm,condition=condition,n=n,
                                        source="run",**scores))
                    if arm=="gate":
                        gates.append(dict(case=case,seed=seed,condition=condition,
                            **{f"{kind}_{q}":g["gate_"+kind].quantile(q)
                               for kind in ("true","pred") for q in (.1,.5,.9)}))
                    if arm=="parent":
                        if row in (7,8) and condition=="clean":
                            _,weights=parent_paths(case,seed)
                            archive=pd.read_csv(weights.parents[1]/"tables/per_scenario.csv")
                            pair=g.merge(archive,left_on=["scenario","target"],right_on=["local_index","target"],
                                         how="inner",validate="one_to_one",suffixes=("","_archive"))
                            if len(pair)!=n:raise ValueError(f"Replay identity mismatch: {path}")
                            disagreements=(pair.predicted!=pair.pred).sum()
                            replay_events.append(dict(case=case,seed=seed,events=len(pair),
                                same_prediction=int(len(pair)-disagreements),
                                same_top1=int((pair.top1==pair.top1_archive).sum())))
                            if disagreements:
                                details=pair.loc[pair.predicted!=pair.pred,["scenario","target","predicted","pred"]]
                                save(details,out/"scoring"/f"replay_ties_{case}_{seed}.csv")
                        if condition=="clean" and row:
                            cohort=json.loads((PAPER/"results"/f"cohort_row{row}.json").read_text())
                            sub=g[g.scenario.isin(cohort["indices"])]
                            refclean=archived_noise.query("row==@row and seed==@seed and condition=='clean' and model=='PeerGNN no-depth + Gaussian'")
                            if len(sub)!=1024 or len(refclean)!=1:raise ValueError("Clean replay cohort mismatch")
                            for metric,value in summarize_events(sub).items():
                                original=float(refclean.iloc[0][metric])
                                replay.append(dict(case=case,condition="matched_clean",seed=seed,metric=metric,
                                                   actual=value,archived=original,delta=value-original))
                        if condition=="30":
                            ref=archived_noise.query("row==@row and seed==@seed and condition=='30' and model=='PeerGNN no-depth + Gaussian'")
                        else:
                            label=("PeerGNN" if row is None else "PeerGNN Gaussian" if row in (2,4)
                                   else "PeerGNN no-depth + Gaussian")
                            ref=archived_clean[case].query("seed==@seed and model==@label")
                        if len(ref)==1:
                            for metric in METRICS:
                                replay.append(dict(case=case,condition=condition,seed=seed,metric=metric,
                                    actual=scores[metric],archived=float(ref.iloc[0][metric]),
                                    delta=scores[metric]-float(ref.iloc[0][metric])))
                        elif condition=="clean" and row:
                            # Rows 2/4/6 share a training cohort, but only row2 has
                            # the historical full clean score for this exact checkpoint.
                            protocol="row2" if row in (4,6) else case
                            _,weights=parent_paths(protocol,seed)
                            meta=json.loads((weights.parents[1]/"summary.json").read_text(encoding="utf8"))
                            if meta["split"]==json.loads((PAPER/"results"/f"cohort_row{row}.json").read_text())["split"]:
                                for metric in METRICS:
                                    v=meta["metrics"][metric]
                                    replay.append(dict(case=case,condition=condition,seed=seed,metric=metric,
                                                       actual=scores[metric],archived=v,delta=scores[metric]-v))
                groups.append(events)
        if not groups:continue
        for condition,group in pd.concat(groups,ignore_index=True).groupby("condition"):
            for old in ("parent","raw_gate","fixed","permuted"):
                p=paired_events(group,old,"gate")
                if not len(p):continue
                low,high=paired_interval(p)
                if old=="parent":
                    intervals.extend(dict(case=case,condition=condition,reference=old,seeds=p.seed.nunique(),**r)
                                     for r in paired_metrics(p))
                transitions.append(dict(case=case,condition=condition,reference=old,n=len(p),
                    seeds=p.seed.nunique(),delta=(p.top1_new-p.top1_old).mean(),ci_low=low,ci_high=high,
                    recover1=((p.top1_new==1)&(p.top1_old==0)).sum(),
                    lose1=((p.top1_new==0)&(p.top1_old==1)).sum(),
                    from2to5=((p.rank_old.between(2,5))&(p.top1_new==1)).sum(),
                    recover5=((p.top5_new==1)&(p.top5_old==0)).sum(),
                    lose5=((p.top5_new==0)&(p.top5_old==1)).sum()))
                if old=="parent" and case in ("row7","row8") and condition=="clean":
                    for kind,a,b in (("gain",0,1),("loss",1,0)):
                        hits=p[(p.top1_old==a)&(p.top1_new==b)].sort_values(["seed","scenario"])
                        if len(hits):
                            e=hits.iloc[0]
                            examples.append(dict(case=case,direction=kind,seed=int(e.seed),
                                scenario=int(e.scenario),target=int(e.target),parent=int(e.predicted_old),
                                gate=int(e.predicted_new),rank_old=int(e.rank_old),rank_new=int(e.rank_new)))
    return [pd.DataFrame(x) for x in (by_seed,transitions,replay,gates,examples,intervals,replay_events)]


def figures(dest,examples,vi):
    loc="vi" if vi else "en"
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(7.3,3.0))
    ax.set(xlim=(0,1),ylim=(-.08,1.07));ax.axis("off")
    labels=([
        ("GraphSAGE","Trung bình lân cận"),("GATv2","Attention cục bộ"),("GGNN","Tổng lân cận → GRU"),
        ("PeerGNN + path fit","Attention cạnh + khớp mẫu toàn cây")]
        if vi else [("GraphSAGE","Neighbour mean"),("GATv2","Local attention"),("GGNN","Neighbour sum → GRU"),
        ("PeerGNN + path fit","Edge attention + whole-tree template fit")])
    for i,(name,op) in enumerate(labels):
        y=.87-i*.24
        ax.text(.01,y,name,weight="bold",va="center",fontsize=8.5)
        shade="#d7eaf4" if i==3 else "#eeeeee"
        ax.text(.535,y,op,ha="center",va="center",size=8,
                bbox=dict(boxstyle="round,pad=0.45",facecolor=shade,edgecolor="#667780",lw=.7))
        ax.annotate("",xy=(.3,y),xytext=(.22,y),arrowprops=dict(arrowstyle="->",lw=.9))
        ax.annotate("",xy=(.82,y),xytext=(.76,y),arrowprops=dict(arrowstyle="->",lw=.9))
        ax.text(.84,y,("Cổng → điểm" if vi else "Gate → score") if i==3 else
                ("Điểm nút" if vi else "Node score"),va="center",size=8)
    fig.tight_layout()
    paths=[]
    def export(fig,stem):
        p=dest/f"{stem}_{loc}.png";fig.savefig(p,dpi=300,bbox_inches="tight")
        fig.savefig(p.with_suffix(".pdf"),bbox_inches="tight");plt.close(fig);paths.append(p)
    export(fig,"operators")
    if not examples.empty:
        case=examples.iloc[0]["case"]
        subset=examples[examples["case"].eq(case)]
        cache,_=case_dataset(CASE_INFO[case])
        # Map each bus to its actual number of shared path edges with the true bus.
        hops=cache.graph.hops
        root=np.flatnonzero(cache.batch.node_types.round()==4)[0]
        fig,axes=plt.subplots(1,len(subset),figsize=(7.3,2.8),squeeze=False,layout="constrained")
        for ax,e in zip(axes[0],subset.itertuples()):
            signals=cache.batch.features[e.scenario]
            sag=signals[:,6]-signals[:,2]
            k=(hops[root].astype(float)+hops[root,e.target]-hops[e.target])/2
            ax.hexbin(k,sag,gridsize=24,mincnt=1,bins="log",cmap="Greys")
            coef=np.polyfit(k,sag,1) if k.max()>0 else [0,sag.mean()]
            ax.plot([0,k.max()],np.polyval(coef,[0,k.max()]),color="#0072B2",lw=1.8)
            change=("Sửa đúng" if e.direction=="gain" else "Làm sai") if vi else e.direction
            ax.set_title(f"{change} · {case} · #{e.scenario} · seed {e.seed}")
            ax.set_xlabel("Số cạnh chung với nút thật" if vi else "Shared edges with the true node")
            ax.set_ylabel("ΔV chuẩn hóa" if vi else "Normalised ΔV")
        export(fig,"examples")
    return paths


def add_table(doc,headers,rows):
    table=doc.add_table(rows=1,cols=len(headers));table.style="Light Shading Accent 1"
    for cell,value in zip(table.rows[0].cells,headers):cell.text=str(value)
    for values in rows:
        for cell,value in zip(table.add_row().cells,values):cell.text=str(value)


def publish(out,preview=False):
    dest=out/("interim" if preview else "report")
    dest.mkdir(exist_ok=True)
    scores,paired,replay,gates,examples,intervals,replay_events=aggregate(out,preview)
    if scores.empty:raise ValueError("No completed event shards")
    all_scores=pd.concat([scores,archive_controls()],ignore_index=True)
    for label,frame in (("metrics_by_seed",all_scores),("paired_top1",paired),("checkpoint_replay",replay),
                        ("gate_distribution",gates),("examples",examples),("paired_metrics",intervals),
                        ("replay_by_event",replay_events)):
        save(frame,dest/(label+".csv"))
    if not replay.empty:
        replay["within_tolerance"]=replay.delta.abs().le(1e-4)
        save(replay,dest/"checkpoint_replay.csv")
        if not preview and not replay.within_tolerance.all():
            # A real discrepancy must be disclosed, never silently accepted.
            print("Replay differences exceeding 1e-4:",replay.loc[~replay.within_tolerance].to_string(index=False),flush=True)
    summary=all_scores.groupby(["case","condition","arm","source"])[list(METRICS)].agg(["mean","std","count"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary=summary.reset_index()
    save(summary,dest/"summary.csv")
    contrasts=[]
    for (case,condition),g in summary.groupby(["case","condition"]):
        test=g[g.arm.eq("gate")]
        others=g[g.arm.isin(("GraphSAGE f43","GAT f43","GAT raw9","GGNN f43"))]
        if not len(test) or not len(others):continue
        for metric in METRICS:
            col=metric+"_mean"
            best=others.sort_values(col,ascending=metric.endswith("_norm")).iloc[0]
            contrasts.append(dict(case=case,condition=condition,metric=metric,
                gate=test.iloc[0][col],seeds=int(test.iloc[0].top1_count),backbone=best.arm,
                backbone_value=best[col],delta=test.iloc[0][col]-best[col]))
    contrasts=pd.DataFrame(contrasts)
    save(contrasts,dest/"strongest_backbone.csv")
    times=list((out/"scoring").glob("timing_*.csv"))
    latency=pd.DataFrame()
    if times:
        raw=pd.concat([pd.read_csv(p) for p in times])
        if not preview and (len(times)!=6 or not raw.groupby(["feeder","model","training_seed"]).size().eq(500).all()):
            raise ValueError("Incomplete CPU timing samples")
        history=pd.read_csv(ROOT/"reports/inference_study/20261126T045016486403Z/latency_samples.csv")
        history["model"]=history.model+" *"
        raw=pd.concat([raw,history],ignore_index=True)
        per_checkpoint=raw.groupby(["feeder","model","training_seed"]).latency_ms.quantile([.5,.95]).unstack()
        save(per_checkpoint.reset_index(),dest/"latency_by_checkpoint.csv")
        latency=per_checkpoint.groupby(["feeder","model"]).median().reset_index()
        save(latency,dest/"latency.csv")
    version=[]
    for ck in sorted((out/"checkpoints").glob("*.pt")):
        data=torch.load(ck,map_location="cpu",weights_only=True)
        protocol,arm,seed=(data[k] for k in ("protocol","arm","seed"))
        model=make_arm(protocol,seed,arm,data["calibration"])
        version.append(dict(protocol=protocol,arm=arm,seed=seed,epochs=data["epochs"],
                            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            stored_parameters=sum(p.numel() for p in model.parameters()),
                            parent=data["parent"],parent_sha256=data["parent_hash"],
                            config=str(parent_paths(protocol,seed)[0].relative_to(ROOT)),
                            checkpoint=ck.relative_to(ROOT).as_posix()))
    save(pd.DataFrame(version),dest/"versions.csv")
    catalog=pd.read_csv(ROOT/"reports/current_comparison/all_by_seed.csv")
    legacy=catalog[catalog.family.str.contains("Peer|Contrast",case=False,na=False) |
                   catalog.model.str.contains("Peer|contrast_gnn|sweep_gnn|edge cut",case=False,na=False)].copy()
    def artifacts(summary):
        directory=(ROOT/summary).parent/"artifacts"
        return "|".join(p.relative_to(ROOT).as_posix() for p in sorted(directory.glob("*.pt")))
    legacy["checkpoints"]=legacy.source.map(artifacts)
    save(legacy[["row","model","family","seed","source","checkpoints"]],dest/"legacy_versions.csv")
    sources=["configs/peer_path_fit.json","models/proposed/peer_path_fit.py","scripts/run_peer_path_fit.py",
             "scripts/peer_path_fit_evaluation.py","scripts/peer_path_fit_report.py","tests/models/test_peer_path_fit.py"]
    with zipfile.ZipFile(dest/"study_source.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(ROOT/source,source)
    save(pd.DataFrame([dict(path=src,sha256=digest(ROOT/src)) for src in sources]),dest/"study_source.csv")
    for vi,lang in ((True,"vi"),(False,"en")):
        def t(v,e):return v if vi else e
        doc=Document()
        doc.styles["Normal"].font.name="Calibri";doc.styles["Normal"].font.size=Pt(10)
        doc.add_heading(t("Định vị sự cố bằng phép khớp đường đi chung","Fault localisation by shared-path fitting"),0)
        doc.add_paragraph(t("Kết quả tạm thời. Các bảng ghi số seed đã chấm.","Interim results. Tables identify the number of scored seeds.")
                          if preview else t("So sánh ghép cặp trên các feeder giữ lại.","Paired comparisons on held-out feeders."))
        if not preview:
            for condition in ("clean","30"):
                block=contrasts[contrasts.condition.eq(condition)]
                wins=np.where(block.metric.str.endswith("_norm"),block.delta<0,block.delta>0)
                tag=t("Dữ liệu sạch","Clean cohorts") if condition=="clean" else "30 dB"
                doc.add_paragraph(tag+" — "+t("số ô metric mà cổng học vượt backbone đối chứng tốt nhất",
                    "metric cells in which the gate exceeded the strongest available backbone")
                    +f" = {wins.sum()}/{len(wins)}.")
            table_mean=summary.pivot_table(index=["case","condition"],columns="arm",values="top1_mean")
            largest=(table_mean["gate"]-table_mean["permuted"]).abs().max()*100
            doc.add_paragraph(t("Trên 18 điều kiện, chênh lệch Top‑1 tuyệt đối lớn nhất giữa đầu vào đúng vị trí và đầu vào hoán vị của cùng checkpoint là ",
                                "Across 18 conditions, the largest absolute Top‑1 difference between the correctly located voltage input and its permutation in the same checkpoint was ")
                              +f"{largest:.2f} "+t("điểm phần trăm. Độ nhạy nhỏ với phép hoán vị và kết quả đối chứng raw cho thấy bằng chứng hiện tại chưa đủ để quy phần cải thiện cho mẫu đường đi.",
                               "percentage points. The weak sensitivity to permutation and the raw-branch control provide limited support for attributing improvements to the path template."))
        doc.add_paragraph(t("Mỗi nút ứng viên xác định một mẫu bằng số cạnh dùng chung với đường từ nguồn đến từng nút đo. Hồi quy có hệ số chặn khớp mẫu vào chênh lệch biên độ điện áp trước và trong sự cố. Đầu đọc lấy R² và hệ số dốc có dấu. Cổng học kết hợp điểm khớp với điểm PeerGNN cục bộ.",
                             "Each candidate defines a spatial template from the shared source-path edge count to each measurement node. Regression with an intercept fits this template to the pre-fault minus fault voltage magnitude. A readout uses R² and the signed slope. A learned gate combines its score with the local PeerGNN score."))
        images=figures(dest,examples,vi)
        doc.add_picture(str(images[0]),width=Inches(6.25))
        if version:
            parameter_table=pd.DataFrame(version).drop_duplicates(["arm","trainable","stored_parameters"])
            doc.add_paragraph(t("Số tham số theo nhánh. fit_only giữ đối tượng PeerGNN đóng băng để dùng cùng augmentation; đường suy luận chỉ chấm bằng phép khớp.",
                                "Parameters by arm. fit_only retains a frozen PeerGNN for the common augmentation; its inference path scores only the fitted template."))
            add_table(doc,[t("Nhánh","Arm"),t("Được học","Trainable"),t("Trong checkpoint","Stored")],
                      [[r.arm,r.trainable,r.stored_parameters] for r in parameter_table.itertuples()])
        doc.add_paragraph(t("Các kênh đã được chuẩn hóa riêng theo feeder. Số cạnh là đại lượng thay thế cho tổng trở. Loại pha riêng, tổng trở nhánh và dòng thứ tự không không có trong phép khớp. Kiến trúc dùng đường đi từ nguồn dù backbone bỏ embedding độ sâu tuyệt đối.",
                             "Channels were normalised separately by feeder. Edge count proxies for impedance. The fit uses phase-aggregated measurements and lacks branch impedances and zero-sequence currents. It uses source paths even though the backbone omits its absolute depth embedding."))
        doc.add_paragraph(t("Học bằng cross-entropy, augmentation Gaussian, chọn checkpoint theo validation nguồn. Cùng sự kiện và lần rút nhiễu giữa các nhánh. Các đối chứng ghi archive dùng chế độ huấn luyện lịch sử. SD là độ lệch chuẩn mẫu giữa seed. Khoảng 95% của chênh lệch Top‑1 dùng 2.000 bootstrap theo vị trí trên cùng feeder, giữ các seed và mô hình ghép cặp.",
                             "Training used cross-entropy, Gaussian augmentation and source-validation checkpoint selection. Events and noise draws were paired across arms. Archived controls retain their historical training conditions. SD is the sample SD across seeds. Top‑1 differences have 95% intervals from 2,000 location bootstrap draws within each feeder, preserving seed and model pairing."))
        if not paired.empty:
            doc.add_heading(t("Kết quả chính","Primary results"),1)
            sub=paired.query("condition=='clean' and reference=='parent' and `case` in ['row7','row8']")
            add_table(doc,["Transfer","N seed","Δ Top‑1 (pp)","95% CI (pp)","+Top‑1","−Top‑1","+Top‑5","−Top‑5"],[
                [CASE_INFO[r["case"]][1]+" → LLG",int(r.seeds),f"{100*r.delta:+.2f}",
                 f"{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}",int(r.recover1),int(r.lose1),
                 int(r.recover5),int(r.lose5)] for _,r in sub.iterrows()])
            ablation=paired.query("condition=='clean' and reference in ['raw_gate','permuted','fixed'] and `case` in ['row7','row8']")
            if len(ablation):
                doc.add_heading(t("Kiểm tra cơ chế","Mechanism contrasts"),2)
                add_table(doc,["Transfer",t("Đối chứng","Control"),"Δ Top‑1 (pp)","95% CI (pp)"],[
                    [CASE_INFO[r["case"]][1]+" → LLG",r.reference,f"{100*r.delta:+.2f}",
                     f"{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}"] for _,r in ablation.iterrows()])
                doc.add_paragraph(t("raw_gate thay mẫu đường đi bằng tổng hợp raw 1–2 hop. fixed dùng trọng số 0,5. permuted dùng cùng trọng số đã học và hoán vị vị trí của điện áp trong riêng nhánh khớp khi suy luận. Δ dương thiên về mô hình gate.",
                                    "raw_gate replaces the path template with raw 1–2-hop aggregation. fixed uses weight 0.5. permuted uses the same trained weights and permutes voltage locations only within the fit branch at inference. Positive differences favour the gated path fit."))
            comparable=contrasts[contrasts.seeds.eq(3)] if not contrasts.empty else contrasts
            if len(comparable):
                wins=np.where(comparable.metric.str.endswith("_norm"),comparable.delta<0,comparable.delta>0)
                doc.add_paragraph(t("Theo trung bình ba seed, biến thể gate vượt đối thủ backbone mạnh nhất trong ",
                                    "Across three-seed means, the gated arm surpassed the strongest comparator in ")
                                  +f"{wins.sum()}/{len(wins)} "+t("ô kịch bản–metric đã chấm.","evaluated scenario–metric cells."))
        if len(images)>1:
            doc.add_picture(str(images[1]),width=Inches(6.25))
            doc.add_paragraph(t("Ca đầu tiên theo seed và chỉ số sự kiện cho mỗi chiều đổi Top‑1. Đường xanh là hồi quy tại nút thật. Mật độ biểu thị số nút đo.",
                                 "First event in seed and scenario order for each direction of Top‑1 change. The blue line is the fitted response at the true node. Density encodes measurement-node counts."))
        if not latency.empty:
            doc.add_heading(t("Độ trễ CPU","CPU latency"),1)
            add_table(doc,["Feeder","Model","p50 (ms)","p95 (ms)"],
                      [[r[0],r[1],f"{r[2]:.2f}",f"{r[3]:.2f}"] for r in latency.itertuples(index=False,name=None)])
            doc.add_paragraph(t("Một luồng CPU, batch 1, từ tensor trong RAM đến Top‑5. Đầu vào và trọng số neural dùng FP32, tổng hồi quy dùng FP64. Mỗi checkpoint có 50 lượt làm nóng và 500 lượt đo. Bảng lấy trung vị của phân vị từng checkpoint qua ba seed. Dấu * chỉ lượt đo đã lưu trên cùng máy.",
                                "One CPU thread and batch size one, from in-memory tensors to Top‑5. Inputs and neural weights used FP32; regression sums used FP64. Each checkpoint received 50 warm-ups and 500 timed calls. Entries are median checkpoint percentiles over three seeds. An asterisk indicates an archived session on the same machine."))
        if not replay.empty:
            doc.add_paragraph(t("Chênh lệch tuyệt đối lớn nhất khi chạy lại checkpoint gốc, tính trên các thước đo chuẩn hóa hoặc tỷ lệ",
                                "Maximum absolute replay discrepancy across fractions and diameter-normalised errors")+f" = {replay.delta.abs().max():.6g}.")
        for (case,condition),group in summary.groupby(["case","condition"],sort=False):
            if not (group.source=="run").any():continue
            doc.add_page_break()
            _,tr,te,f,_,n=CASE_INFO[case]
            doc.add_heading(f"{tr} → {te} · {f} · {case} · {condition}",1)
            doc.add_paragraph(f"N = {n if condition=='clean' else 1024}. "+
                t("Top‑k và F1 tính theo %. BBE và WBE chia cho đường kính feeder.","Top‑k and F1 are percentages. BBE and WBE are divided by feeder diameter."))
            rows=[]
            for _,r in group.sort_values("top1_mean",ascending=False).iterrows():
                values=[]
                for m in METRICS:
                    scale=1 if m.endswith("_norm") else 100
                    mean,sd=r[m+"_mean"]*scale,r[m+"_std"]*scale
                    digits=3 if scale==1 else 1
                    values.append(f"{mean:.{digits}f}"+(f" ± {sd:.{digits}f}" if np.isfinite(sd) else ""))
                rows.append([r.arm+(" *" if r.source=="archive" else ""),int(r.top1_count),*values])
            add_table(doc,["Model","n","Top‑1","Top‑3","Top‑5","F1","BBE","WBE"],rows)
            doc.add_paragraph(t("* Checkpoint lịch sử. n là số seed.","* Historical checkpoint. n is the number of seeds."))
        doc.add_heading(t("Truy xuất phiên bản","Version provenance"),1)
        audit=json.loads((out/"integrity.json").read_text()) if (out/"integrity.json").is_file() else None
        if audit:
            doc.add_paragraph(t("Số tệp gốc đã kiểm tra bằng SHA‑256","Legacy files checked with SHA‑256")
                              +f" = {audit['files']}. "+t("Số tệp thay đổi","Changed files")+f" = {len(audit['changed'])}. "
                              +t("Tệp mã và cấu hình đã sao lưu","Verified source archive entries")+f" = {audit['backed_up']}.")
        validation=out/"validation.json"
        if validation.is_file():
            checked=json.loads(validation.read_text())
            total=sum(checked[k]["passed"] for k in ("model_regression","baseline_regression"))
            doc.add_paragraph(t("Kiểm thử mô hình, backbone, batching và tách dữ liệu đã đạt",
                                "Passing model, backbone, batching and split regression tests")+f" = {total}.")
        exceptions=json.loads((out/"snapshot_scan.json").read_text())["unreadable_directories"]
        if exceptions:
            doc.add_paragraph(t("Các thư mục ngoài phạm vi đọc được của lần kiểm tra","Directories inaccessible to the inventory")
                              +"\n"+"\n".join(exceptions))
        doc.add_paragraph(t("Mã và cấu hình cũ nằm trong legacy_source.zip. legacy_sha256.csv chỉ ra đường dẫn và checksum; integrity.json ghi kết quả đối soát. versions.csv liên kết mỗi checkpoint với cấu hình và checkpoint cha.",
                             "legacy_source.zip preserves prior source and configurations. legacy_sha256.csv records paths and digests; integrity.json records the audit. versions.csv maps each checkpoint to its source configuration and parent checkpoint."))
        doc.add_paragraph(f"python -B scripts/run_peer_path_fit.py --resume {out.name} --phase all")
        target=dest/f"peer_path_fit_{lang}.docx"
        tmp=target.with_suffix(".tmp")
        doc.save(tmp)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError("Invalid Word package")
        tmp.replace(target)
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--resume",required=True);p.add_argument("--interim",action="store_true")
    args=p.parse_args()
    run=run_directory(args.resume)
    if not (run/"manifest.json").is_file():p.error("Run does not exist")
    print(publish(run,args.interim))
