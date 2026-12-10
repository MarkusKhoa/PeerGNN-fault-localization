---
title: "Why fault localization needs learning: hypotheses and evidence for ContrastGNN"
---

# Why fault localization needs learning: hypotheses and evidence for ContrastGNN

*Weekly report · P4REST project · November 2026. Written from existing code and results; no training was run for it.*

## Abstract

**Question.** On a distribution feeder that the model has never seen, can a hand-written rule find the faulted node, or is a learned model needed? We state four hypotheses and test them with existing runs of ContrastGNN against a re-run GGNN baseline. Physics-based locators cannot be applied to this benchmark, and a threshold on absolute change is weak: the true node changes only 1.07 to 2.24 times as much as far nodes. ContrastGNN, which encodes how each node compares with the rest of its scenario, reaches Top-1 **0.906** and **0.932** on the unseen feeder DISCOp21, against 0.410 and 0.402 for the GGNN, and wins all nine seed pairs. The evidence is partial: no systematic rule baseline exists yet, there are three seeds, and one unseen feeder (IEEE 37) fails.

| ID | Hypothesis | Verdict |
|:---|:---|:---|
| A0 | One fault per scenario; a ranked list of nodes is the right output | assumption, not tested |
| H1 | Rule-based locators are insufficient on this benchmark | **partly supported** |
| H2 | Fault evidence is relative to the scenario, not absolute | **supported**, not isolated |
| H3 | A learned relative model transfers to unseen feeders | **partly supported** |
| H4 | The graph adds information beyond the per-node encoder | **supported** |

*Table 1. Hypotheses at a glance. Evidence and caveats are in Section 4.*

---

## 1 Problem

### 1.1 Value

After a short circuit on a distribution feeder, crews and switching can only restore the healthy sections once the fault is located (FLISR). The smaller the region to search, the shorter the outage. A locator that works on a feeder it was not trained on is the one an operator can use without new data collection.

### 1.2 Difficulty

- **Large trees.** Feeders have 15 to 177 hops of diameter, so information from far away must cross many hops [4].
- **Components, not only buses.** 63.4 % of fault labels point at a non-bus component (transformer, load, fuse and so on).
- **Unseen feeders.** The test is a network the model never saw in training.

### 1.3 Single fault

The benchmark of Chen et al. [1] simulates **one fault per scenario**, with one label: a node index. The training loop uses a softmax cross-entropy over the nodes with one true index (`training/loop.py`). We keep this scope for three reasons.

- **Restoration starts at the first fault.** Isolating the faulted section lets the rest be re-energised; a second fault would be a new event. This is an operational argument, not a measured one.
- **The output is a ranked list, not one guess.** Top-3 and Top-5 give the crew a short list, and BBE, WBE and coverage within r hops score how far the answer is in hops.
- **Simultaneous faults are a different problem.** They need a per-node binary objective and different metrics, and nothing here claims they are handled. We have no source on how often they occur, so this is an assumption (A0), not a result.

---

## 2 Hypotheses

| ID | If true, we expect | What would refute it |
|:---|:---|:---|
| H1 | Physics-based rules cannot run on the data; absolute-change rules separate the true node poorly; a GNN without relative evidence stays low | a physics rule runs here, or a simple rule matches the learned model on every feeder |
| H2 | The true node changes only slightly more than far nodes; encoding relative evidence with no graph already beats the GGNN | the no-graph encoder is no better than the GGNN |
| H3 | The learned model beats the GGNN in every seed on feeders absent from training | no gain, or chance-level accuracy |
| H4 | The full model beats the same encoder without graph layers | no gain from the graph layers |

*Table 2. Predictions fixed before reading the results.*

---

## 3 Model

### 3.1 GGNN

The GGNN of Chen et al. [1] reuses the gated graph network of de Freitas and Coelho [2], built on Li et al. [3] (`models/baselines/ggnn.py`, 9,761 parameters):

```
h_i(0)  = ReLU( W x_i + b )                    # 9 inputs -> 32
repeat T times:
    a_i   = sum over in-neighbours || sum over out-neighbours
    h_i   = GRUCell( a_i , h_i )               # one GRU shared by all nodes
score_i = w . h_i + b                          # one logit per node
```

Every node adds up its neighbours with equal weight and never compares itself with the rest of its scenario. Re-run under the protocol of Section 4, it reaches Top-1 **0.410 ± 0.074** (four training feeders) and **0.402 ± 0.055** (five). The published value is 0.440 ± 0.053.

### 3.2 ContrastGNN

> *Describe each node by how it compares with the other nodes of its scenario, encode that description, and only then let nodes exchange information through attention that depends on how the two ends of each line differ.*

- **Features.** 43 per node: the raw readings, fault-minus-prefault changes, log ratios, and for eight quantities their rank in the scenario, their ratio to the largest, and their z-score within the node type.
- **Encoder.** A periodic embedding of each feature, a node-type embedding, a depth encoding and two residual blocks modulated by node type (FiLM [19]).
- **Relational layers.** Attention in the GATv2 form [15], conditioned on edge features built from the differences of the two ends' contrasts, plus a virtual node that summarises the whole scenario. K = 1 to 4 layers.
- **Readout.** One score per node and a softmax over the nodes. Size: 116,593 to 254,257 parameters, which is 12 to 26 times the GGNN.

The block diagram (K = 2, 162,481 parameters) is Figure 2 of the 10-page version.

---

## 4 Evidence

All runs share the split of Chen et al. [1], three seeds (42, 123, 456), the optimiser, early stopping and scoring code. The GGNN is a re-run in this repository. Values are mean ± std over the seeds.

### 4.1 Rule limits

**H1.** Table 3 lists what each family of rules needs, and whether this benchmark offers it.

| Rule family | Needs | Applicable here? |
|:---|:---|:---|
| Impedance-based | line impedance, a roughly uniform line [14] | **No.** The data have no impedance, and the readings are min–max scaled per feeder, so physical quantities cannot be recovered (repository audit) |
| Travelling-wave | high-rate waveforms [14] | **No.** Each node has one fault-time and one pre-fault reading |
| Threshold on absolute change | the readings | **Yes, but weak.** The true node changes only 1.07 to 2.24 times as much as nodes five or more hops away (Figure 1), and the scale differs between feeders |
| Message passing without relative evidence (GGNN) | training | **Yes**, Top-1 about 0.40 |

*Table 3. Rule families and the benchmark.*

![Figure 1. Is the fault visible in the inputs? Left: mean change by distance from the fault. Right: ratio of the change at the true node to the change at far nodes (1 = invisible). Orange marks the unseen test feeders. Source: `f27_signal_contrast`.](figures/f27_signal_contrast.png)

A hand rule that compares each node with its scenario is said, in the model's design notes, to reach about 0.66 Top-1 on DISCOp21. We found no stored result or script for it, and it was found by inspecting DISCOp21 itself, so we do **not** use it as evidence. It also shows that rules are not hopeless. **Verdict: partly supported.** Physics-based rules cannot run and absolute thresholds are weak; whether a better rule can match a learned model across feeders is untested (Section 5.2).

### 4.2 Relative signal

**H2.** On DISCOp21 the ratio is 1.28 and on EPRI ckt24 it is 2.20, while the absolute level changes from about 0.12 to 0.22 between feeders (Figure 1). The per-node encoder alone, with no message passing, reaches Top-1 **0.759** (four training feeders) and **0.685** (five), against 0.410 and 0.402 for the GGNN. **Verdict: supported, not isolated.** That encoder also differs from the GGNN in capacity (69,553 against 9,761 parameters), embedding and type conditioning, and no run feeds the 43 features to the GGNN, so the relative features cannot be credited alone.

### 4.3 Unseen feeders

**H3.** DISCOp21 and EPRI ckt24 are held out of training; EPRI ckt7 and IEEE 37 appear in no split and their saved checkpoints are scored once.

| Setting | Model | Top-1 | Top-3 | Top-5 | F1 | BBE (hops) | WBE (hops) | Cov@1 | Cov@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DISCOp21, four training feeders | GGNN | 0.410 ± 0.074 | 0.538 | 0.597 | 0.442 | 4.73 | 5.24 | 0.446 | 0.594 |
| DISCOp21, four training feeders | **ContrastGNN** | 0.906 ± 0.031 | 0.995 | 0.997 | 0.896 | 0.76 | 0.81 | 0.906 | 0.936 |
| DISCOp21, five training feeders | GGNN | 0.402 ± 0.055 | 0.504 | 0.538 | 0.425 | 5.20 | 5.78 | 0.434 | 0.549 |
| DISCOp21, five training feeders | **ContrastGNN** | 0.932 ± 0.015 | 0.995 | 0.995 | 0.924 | 0.47 | 0.58 | 0.934 | 0.964 |
| EPRI ckt24, size transfer | GGNN | 0.437 ± 0.303 | 0.581 | 0.643 | 0.430 | 29.59 | 33.86 | 0.438 | 0.450 |
| EPRI ckt24, size transfer | **ContrastGNN** | 0.684 ± 0.237 | 0.756 | 0.775 | 0.696 | 18.02 | 18.72 | 0.684 | 0.696 |
| EPRI ckt7, never seen (five feeders) | GGNN | 0.423 ± 0.273 | 0.512 | 0.591 | 0.463 | 11.56 | 11.89 | n/a | n/a |
| EPRI ckt7, never seen (five feeders) | **ContrastGNN** | 0.655 ± 0.178 | 0.836 | 0.873 | 0.656 | 9.53 | 9.51 | n/a | n/a |

*Table 4. Every metric for the settings where ContrastGNN is ahead. Top-1 shows mean ± std over three seeds; the other columns show means (standard deviations are in the 10-page version). BBE and WBE are best-guess and weighted error in hops; Cov@r is the share of faults answered within r hops. The ckt7 runs have no coverage files (n/a).*

![Figure 2. Top-1 accuracy of every model on the held-out feeders. Dots are seeds, the black tick is the mean. Orange: GGNN. Pink: ContrastGNN without graph layers. Green: full ContrastGNN. Grey: controls that must fail (labels shuffled, structure only). Source: `r1_top1_by_model`.](figures/r1_top1_by_model.png)

- **DISCOp21:** ContrastGNN is ahead in all nine seed pairs of the controlled settings (smallest gain +0.181). Top-3 and Top-5 are 0.995 and the mean best-guess error is 0.47 hops (row 3).
- **EPRI ckt24** (80 times larger): ahead in every seed, but with wide spread (0.412, 0.793, 0.847 against 0.093, 0.551, 0.666).
- **EPRI ckt7:** ahead in every seed pair; the paired difference is +0.311 with a 95 % interval of [0.291, 0.333] (resampled over fault locations).
- **IEEE 37:** both models are near chance, and the GGNN is slightly higher (0.039 to 0.053 against 0.026); the paired interval excludes zero, so this is a small real deficit. The cause is not identified.
- **Controls fail as they should:** labels shuffled give Top-1 0.039 to 0.048, structure only 0.020 to 0.022, against a chance level of 0.013 on DISCOp21.
- **When wrong, it is far:** the median error is 7.5 to 9 hops on DISCOp21 (diameter 20) and 60 hops on EPRI ckt24 (diameter 171).

**Verdict: partly supported.** Clear gains on DISCOp21 and EPRI ckt7, high variance on ckt24, and a failure on IEEE 37.

### 4.4 Graph value

**H4.** The ablation builds the model up from the GGNN: first the per-node encoder with no graph layers, then the full model.

| Setting | Metric | GGNN control | ContrastGNN, no edges | ContrastGNN, full | Node-encoder step | Graph step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Row 2 setting | Top-1 | 0.410 | 0.759 | **0.906** | +0.349 | +0.147 |
|  | Top-3 | 0.538 | 0.968 | **0.995** | +0.429 | +0.027 |
|  | Top-5 | 0.597 | 0.982 | **0.997** | +0.384 | +0.016 |
|  | BBE (hops) | 4.73 | 2.03 | **0.76** | -2.70 | -1.27 |
| Row 3 setting | Top-1 | 0.402 | 0.685 | **0.932** | +0.283 | +0.247 |
|  | Top-3 | 0.504 | 0.925 | **0.995** | +0.420 | +0.070 |
|  | Top-5 | 0.538 | 0.956 | **0.995** | +0.418 | +0.039 |
|  | BBE (hops) | 5.20 | 2.71 | **0.47** | -2.49 | -2.25 |

*Table 5. Top-1, Top-3, Top-5 and BBE as the model is built up from the GGNN. The "node-encoder step" is the change from the GGNN to the no-graph encoder; the "graph step" is the change from there to the full model.*

The graph adds **+0.15** and **+0.25** Top-1 and takes Top-5 to 0.995. **Verdict: supported.** The no-graph model also lacks the depth encoding and the scenario summary, so the gain belongs to the three together.

---

## 5 Boundaries

### 5.1 Limits

- **Three seeds.** The spread between seeds is large on the size and unseen-feeder settings.
- **Capacity.** ContrastGNN has 12 to 26 times the GGNN's parameters, and the GGNN of the four-feeder setting used all 20 epochs in every seed.
- **No comparison with other learners.** Classical GNNs and tree ensembles are not compared here, so we do not claim a GNN is needed, only that a learned relative model beats the GGNN and a threshold rule.
- **Rule baseline is not systematic.** H1 stays partly supported until one is run across feeders.
- **Single fault and full observability.** A0 is an assumption, and the features need every node read at fault time, on noiseless data.

### 5.2 Next steps

1. **Systematic rule baseline** on all nine feeders, fixed before looking at the test feeders, so that H1 can be refuted or confirmed.
2. **Separate features from architecture:** ContrastGNN with raw channels, and a GGNN with the 43 features.
3. **Same-protocol baselines:** classical GNNs and tree ensembles.
4. **Capacity-matched GGNN** with more epochs.
5. **More seeds** (at least ten), and an objective for several simultaneous faults.

---

## References

1. Chen, Botea, Carroll and Ajwani (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems. *Energy and AI.* DOI 10.1016/j.egyai.2026.100846.
2. de Freitas and Coelho (2021). Fault localization method for power distribution systems based on gated graph neural networks. *Electrical Engineering.* DOI 10.1007/s00202-021-01223-7.
3. Li, Tarlow, Brockschmidt and Zemel (2016). Gated graph sequence neural networks. *ICLR.* arXiv:1511.05493.
4. Alon and Yahav (2021). On the bottleneck of graph neural networks and its practical implications. *ICLR.* arXiv:2006.05205.
14. IEEE Std C37.114-2014. IEEE guide for determining fault location on AC transmission and distribution lines.
15. Brody, Alon and Yahav (2022). How attentive are graph attention networks? *ICLR.* arXiv:2105.14491.
19. Perez, Strub, de Vries, Dumoulin and Courville (2018). FiLM: visual reasoning with a general conditioning layer. *AAAI.* arXiv:1709.07871.

*Numbers follow the 10-page version, where the full list is given. References 15 and 19 are cited from the authors' publications as known to the writer and should be checked against the originals before publication. The 10-page version is in `ten_page_version/` and the 31-page version in `full_version/`.*
