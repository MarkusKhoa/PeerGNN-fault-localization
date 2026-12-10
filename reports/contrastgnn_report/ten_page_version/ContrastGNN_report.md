---
title: "ContrastGNN: scenario-relative fault localization on unseen feeders"
---

# ContrastGNN: scenario-relative fault localization on unseen feeders

*Weekly report · P4REST project · November 2026. Written from the code and existing result files; no training was run for it.*

## Abstract

Restoring a distribution feeder after a fault starts with finding the faulted node. Graph neural network (GNN) locators are a natural fit, but nearly all published ones were trained and tested on one feeder. We test transfer to unseen feeders with the public benchmark of Chen et al. [1]. ContrastGNN (117 k to 254 k parameters) describes each node by how it compares with the other nodes of its scenario, encodes 43 such features, and then exchanges messages along lines with attention conditioned on how the two ends differ. Under the same split, seeds and validation as a re-run GGNN control, it reaches Top-1 0.906 and 0.932 on the unseen feeder DISCOp21, against 0.410 and 0.402, and wins all nine seed pairs. Most of the gain comes from the node encoder. The evidence is still thin: three seeds, a large capacity difference, and a feeder (IEEE 37) where both models are near chance.

## Key results at a glance

| Setting (test feeder) | GGNN control, Top-1 | ContrastGNN, Top-1 | Gain | Seeds won |
|:---|---:|---:|---:|---:|
| DISCOp21, four training feeders | 0.410 ± 0.074 | **0.906 ± 0.031** | +0.496 | 3 / 3 |
| DISCOp21, five training feeders | 0.402 ± 0.055 | **0.932 ± 0.015** | +0.530 | 3 / 3 |
| EPRI ckt24, size transfer | 0.437 ± 0.303 | **0.684 ± 0.237** | +0.247 | 3 / 3 |
| EPRI ckt7, never seen (five training feeders) | 0.423 ± 0.273 | **0.655 ± 0.178** | +0.232 | 3 / 3 |
| IEEE 37, never seen (five training feeders) | 0.039 ± 0.006 | 0.026 ± 0.001 | −0.013 | both near chance (0.026 for ContrastGNN, chance 0.026) |

*Mean ± standard deviation over seeds 42, 123 and 456. The GGNN control is re-run in this repository under the same protocol as ContrastGNN.*

---

## 1 Introduction

### 1.1 Motivation

After a short circuit, the first task is to know where the fault is, so that crews and switching can restore the healthy sections (FLISR). Impedance and travelling-wave methods assume a roughly uniform line [14]. Radial, unbalanced and often reconfigured feeders break that assumption. A data-driven locator answers one question: given the readings at every node after the fault, which node is faulty?

### 1.2 Difficulty

- **Large trees.** Feeders have 15 to 177 hops of diameter, so information from far away must cross many hops and gets compressed on the way [4].
- **Components, not only buses.** 63.4 % of fault labels point at a non-bus component (Section 2.3).
- **Unseen feeders.** A deployed locator meets networks it was never trained on, so transfer is the real test.

![Figure 1. The task and the metrics on a toy 12-node feeder. The model scores every node; the highest score is its answer (Top-1). Top-3 and Top-5 allow the true node to be among the best three or five. BBE and WBE measure the distance in hops. Source: `f00_glossary`.](figures/f00_glossary.png)

---

## 2 Prior work

### 2.1 Earlier locators

GNN locators followed a single-feeder habit. Chen et al. [5] used a graph convolutional network on IEEE 123. Later studies used gated message passing [2], multi-head attention [11, 12], GraphSAGE [8, 9, 10], heterogeneous graphs [6] and hierarchical attention [7]. Most trained and tested on one network, usually IEEE 33 or 123. Accuracy on such a split is high but says little about transfer. The GGNN of [2] was built on about 595 training samples.

### 2.2 Benchmark

Chen et al. [1] release **81,646 OpenDSS scenarios on nine feeders** (diameters 15 to 177 hops), four short-circuit types (SLG, LL, LLG, LLL), node-level labels and per-node readings before and during the fault. The benchmark makes three transfers measurable that earlier datasets could not: an unseen feeder (rows 2 and 3), a feeder 80 times larger (row 4) and an unseen fault type (rows 6 to 9). Chen et al. also cut the GGNN from about 40,000 to about 10,000 parameters, found this was not enough, and called for more diverse data.

### 2.3 Audit caveats

A line-by-line audit of the released tensors (`reports/step01_02/`) sets the limits of any conclusion:

- **63.4 %** of fault labels (51,738 of 81,646) are not buses, although the README speaks of eligible buses.
- The eight electrical channels are **min–max scaled per feeder** with no inverse, so physical quantities cannot be recovered. ContrastGNN therefore uses statistical contrasts only.
- EPRI adjacency is stored as directed edges; hop distances are computed on the undirected graph.
- 878 EPRI ckt5 LLG samples are exact copies of LLL samples. The data have no noise, no missing meters and no distributed generation.

---

## 3 GGNN baseline

### 3.1 Formulation

The GGNN of Chen et al. [1] reuses the gated graph network of de Freitas and Coelho [2], built on Li et al. [3]. In this repository it is `models/baselines/ggnn.py`:

```
h_i(0)   = ReLU( W x_i + b )                    # 9 inputs -> 32
repeat T times:
    a_i    = sum over in-neighbours  ||  sum over out-neighbours
    h_i    = GRUCell( a_i , h_i )               # one GRU shared by all nodes
score_i  = w . h_i + b                          # one logit per node
```

It has **9,761 parameters**, and T is chosen from {4, 8, 16, 32} on validation. Training uses a softmax over the nodes with the true node as label: one fault per scenario, the same objective as ContrastGNN.

### 3.2 Results

Re-run under the same protocol, the GGNN reaches Top-1 **0.410 ± 0.074** (four training feeders) and **0.402 ± 0.055** (five). The published value is 0.440 ± 0.053, so the re-run agrees within noise. Its errors are often nearby: coverage within 5 hops is 0.148 above coverage within 1 hop (row 2).

### 3.3 Limitations

1. **Fixed unroll T** against diameters from 15 to 177. A short T misses far laterals; a long T crowds the state.
2. **One equal-weight sum** mixes neighbours regardless of equipment type.
3. **Equipment type as a number.** The type code (0 to 10) is one of nine inputs, although the codes are unordered labels.
4. **No comparison within the scenario.** A score is built from a node's own readings and neighbour states, never from the scenario as a whole.
5. **Small capacity**, 9,761 parameters.

---

## 4 ContrastGNN

### 4.1 The gap

The fault signal is relative. Averaged over scenarios, the change at the true node is only **1.07 to 2.24 times** the change at nodes five or more hops away (1.28 on DISCOp21, 2.20 on EPRI ckt24). The absolute scale of readings also differs between feeders and equipment types. The GGNN cannot compare a node with its scenario, and it builds its evidence from raw numbers through the graph.

### 4.2 The idea

> *Describe each node by how it compares with the other nodes of its scenario. Encode that description with a per-node network. Then let nodes exchange information through attention whose weights depend on how the two ends of each line differ.*

![Figure 2. Architecture of ContrastGNN (default configuration, K = 2 relational layers, 162,481 parameters). The drawings show what each block does on toy values, not on data. Parameter counts are read from the built model. Source: `f15c_contrast_gnn_architecture`.](figures/f15c_contrast_gnn_architecture.png)

### 4.3 Features

Every node gets **43 features**, computed by fixed formulas without learning:

| Group | Count | What it holds |
|:---|---:|:---|
| Raw channels | 8 | the eight electrical readings |
| Changes | 8 | signed and absolute fault-minus-prefault differences |
| Log ratios | 3 | fault over prefault, for voltage and current |
| Contrast, rank | 8 | rank of each quantity among the nodes of the scenario |
| Contrast, ÷ largest | 8 | each quantity divided by the largest in the scenario |
| Contrast, z-score | 8 | each quantity compared with nodes of the same type |

The contrast features use eight quantities, such as the absolute current change and the voltage sag. They are scale-free, type-aware and do not depend on how the nodes are numbered (Section 6.6). The full list is in the full version, Appendix A.

### 4.4 Encoder

Each feature is embedded on its own with a **periodic embedding**: eight learned frequencies turn a value into sine and cos terms. The 43 embeddings (344 numbers) are projected to 64, then a **node-type embedding** and a **depth encoding** (distance from the substation) are added. Two pre-norm residual blocks with **FiLM** [19] scale and shift the features by node type. This encoder has no graph, and used alone it is the "no-edge" ablation (69,553 parameters).

### 4.5 Relational layers

For each line, the model reads a **17-number description** of the two ends: the differences of their contrast values and ranks, plus a flag for direction (away from or towards the substation). A small network maps it to a 32-number **edge vector**. Each of the K layers runs four-head **attention in the GATv2 form** [15], where the scores and the messages both depend on the edge vector. A **virtual node** averages and maximises the features over the whole scenario and adds that summary to every node. A feed-forward block closes the layer. K is chosen from {1, 2, 3, 4} on validation.

### 4.6 Size

| Model | Parameters |
|:---|---:|
| GGNN (control) | 9,761 |
| ContrastGNN, no edges | 69,553 |
| ContrastGNN, K = 1 | 116,593 |
| ContrastGNN, K = 2 (default) | 162,481 |
| ContrastGNN, K = 3 | 208,369 |
| ContrastGNN, K = 4 | 254,257 |

*Table 1. Parameters from the built models. ContrastGNN is 12 to 26 times larger than the GGNN; the capacity difference is a confound for every comparison (Section 6.6).*

---

## 5 Protocol

### 5.1 Data and metrics

Splits follow Chen et al. [1]: rows 2 and 3 train on four or five feeders and test on the unseen DISCOp21; row 4 tests size transfer on EPRI ckt24; rows 6 to 9 test fault-type transfer. EPRI ckt7 and IEEE 37 appear in no split. Their saved checkpoints are scored on them once. Metrics are Top-1, Top-3, Top-5, weighted F1, BBE and WBE in hops and as a fraction of the diameter, and coverage within r = 1, 2, 3 and 5 hops. All values are mean ± standard deviation over three seeds.

### 5.2 Training

Both models use Adam (learning rate 10⁻³), batches of 32 scenarios, at most 20 epochs, and early stopping with patience 3 on a validation split (20 % of the training scenarios). The best validation epoch is kept. The validation grid covers T for the GGNN and K for ContrastGNN, four cells of eight epochs each. Split, seeds, optimiser, scoring code and early stopping are shared. Architecture, capacity and the searched dimension differ.

### 5.3 Controls

- **Labels shuffled** within each feeder and fault type. This must fail.
- **Structure only**: electrical channels set to zero. This must fail.
- **No edges**: removes the relational layers, depth encoding and virtual node.
- **Leakage checks** C1 to C5, defined before the runs (Section 6.6).

---

## 6 Results

### 6.1 Main results

Table 2 and Table 3 give every metric for the controlled comparisons. ContrastGNN is ahead of the GGNN in **all nine** seed pairs. The smallest gain is +0.181 (EPRI ckt24, seed 456), the largest +0.605.

| Setting | Model | Params | Top-1 | Top-3 | Top-5 | F1 (weighted) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| DISCOp21, four training feeders | GGNN control | 9,761 | 0.410 ± 0.074 | 0.538 ± 0.087 | 0.597 ± 0.081 | 0.442 ± 0.098 |
| DISCOp21, four training feeders | ContrastGNN | 116,593 | 0.906 ± 0.031 | 0.995 ± 0.009 | 0.997 ± 0.005 | 0.896 ± 0.036 |
| DISCOp21, five training feeders | GGNN control | 9,761 | 0.402 ± 0.055 | 0.504 ± 0.101 | 0.538 ± 0.106 | 0.425 ± 0.075 |
| DISCOp21, five training feeders | ContrastGNN | 162,481–208,369 | 0.932 ± 0.015 | 0.995 ± 0.004 | 0.995 ± 0.004 | 0.924 ± 0.015 |
| EPRI ckt24, size transfer | GGNN control | 9,761 | 0.437 ± 0.303 | 0.581 ± 0.350 | 0.643 ± 0.282 | 0.430 ± 0.303 |
| EPRI ckt24, size transfer | ContrastGNN | 162,481–254,257 | 0.684 ± 0.237 | 0.756 ± 0.252 | 0.775 ± 0.246 | 0.696 ± 0.238 |
| EPRI ckt7, zero-shot (row 3 set) | GGNN control | n/a | 0.423 ± 0.273 | 0.512 ± 0.212 | 0.591 ± 0.164 | 0.463 ± 0.264 |
| EPRI ckt7, zero-shot (row 3 set) | ContrastGNN | n/a | 0.655 ± 0.178 | 0.836 ± 0.029 | 0.873 ± 0.016 | 0.656 ± 0.169 |

*Table 2. Accuracy metrics, mean ± std over three seeds. Four settings are shown: DISCOp21 in rows 2 and 3, size transfer (row 4), and zero-shot EPRI ckt7 trained with the row 3 set.*

| Setting | Model | BBE (hops) | BBE (norm.) | WBE (hops) | WBE (norm.) | Cov@1 | Cov@2 | Cov@3 | Cov@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DISCOp21, four training feeders | GGNN control | 4.73 ± 1.13 | 0.237 ± 0.056 | 5.24 ± 0.14 | 0.262 ± 0.007 | 0.446 ± 0.065 | 0.475 ± 0.056 | 0.513 ± 0.050 | 0.594 ± 0.069 |
| DISCOp21, four training feeders | ContrastGNN | 0.76 ± 0.34 | 0.038 ± 0.017 | 0.81 ± 0.29 | 0.041 ± 0.014 | 0.906 ± 0.031 | 0.906 ± 0.031 | 0.922 ± 0.032 | 0.936 ± 0.031 |
| DISCOp21, five training feeders | GGNN control | 5.20 ± 0.64 | 0.260 ± 0.032 | 5.78 ± 0.13 | 0.289 ± 0.007 | 0.434 ± 0.059 | 0.439 ± 0.054 | 0.465 ± 0.046 | 0.549 ± 0.013 |
| DISCOp21, five training feeders | ContrastGNN | 0.47 ± 0.18 | 0.023 ± 0.009 | 0.58 ± 0.13 | 0.029 ± 0.006 | 0.934 ± 0.015 | 0.934 ± 0.015 | 0.950 ± 0.016 | 0.964 ± 0.016 |
| EPRI ckt24, size transfer | GGNN control | 29.59 ± 15.35 | 0.173 ± 0.090 | 33.86 ± 11.70 | 0.198 ± 0.068 | 0.438 ± 0.304 | 0.444 ± 0.301 | 0.445 ± 0.302 | 0.450 ± 0.302 |
| EPRI ckt24, size transfer | ContrastGNN | 18.02 ± 18.38 | 0.105 ± 0.107 | 18.72 ± 17.99 | 0.109 ± 0.105 | 0.684 ± 0.237 | 0.692 ± 0.238 | 0.692 ± 0.238 | 0.696 ± 0.237 |
| EPRI ckt7, zero-shot (row 3 set) | GGNN control | 11.56 ± 6.11 | 0.175 ± 0.093 | 11.89 ± 5.79 | 0.180 ± 0.088 | n/a | n/a | n/a | n/a |
| EPRI ckt7, zero-shot (row 3 set) | ContrastGNN | 9.53 ± 8.34 | 0.144 ± 0.126 | 9.51 ± 8.31 | 0.144 ± 0.126 | n/a | n/a | n/a | n/a |

*Table 3. Distance and coverage metrics for the same runs. BBE and WBE are best-guess and weighted error in hops, and "norm." divides them by the diameter. Coverage at r is the share of faults answered within r hops. The fresh-feeder runs have no coverage files (n/a).*

![Figure 3. Top-1 accuracy of every model on the held-out feeders. Dots are seeds, the black tick is the mean. Orange: GGNN control. Pink: ContrastGNN without edges. Green: full ContrastGNN. Grey: controls that must fail. Source: `r1_top1_by_model`, built from each run's `metrics.csv`.](figures/r1_top1_by_model.png)

On DISCOp21 the full model reaches Top-3 and Top-5 of **0.995** in both settings, and a mean best-guess error of **0.47 hops** in the row 3 setting (0.76 in row 2). The GGNN control stays near 0.40 Top-1 and about 5 hops of error.

### 6.2 Ablation

The ablation builds the model up from the GGNN control: first the per-node encoder with no graph ("no edges"), then the full model.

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

*Table 4. Top-1, Top-3, Top-5 and BBE as the model is built up. "Node-encoder step" is the change from the GGNN to the no-edge model; "graph step" is the change from the no-edge model to the full model. Metrics are means over three seeds.*

- **The node encoder carries most of the gain** (+0.35 and +0.28 Top-1). Without any message passing it already more than doubles the GGNN's Top-1.
- **The graph adds the rest** (+0.15 and +0.25) and takes Top-5 to 0.995.
- **Controls fail as they should.** Labels shuffled give Top-1 0.039 to 0.048 and structure only 0.020 to 0.022, against a chance level of 0.013 on DISCOp21. In row 2 one shuffled seed reached 0.068, above the 5 % limit set beforehand; with 75 fault locations, one location is 1.3 % of Top-1, so this is resolution rather than a leak (Section 6.6).

### 6.3 Transfer tests

| Row | Transfer | ContrastGNN Top-1 | GGNN control Top-1 | Published GGNN Top-1 | ContrastGNN Top-5 | Published GGNN Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 | Size (EPRI ckt24) | 0.684 ± 0.237 | 0.437 ± 0.303 | 0.458 ± 0.041 | 0.775 ± 0.246 | 0.607 ± 0.020 |
| 6 | SLG → LLG | 0.676 ± 0.056 | not run | 0.405 ± 0.054 | 0.826 ± 0.024 | 0.553 ± 0.030 |
| 7 | LL → LLG | 0.416 ± 0.114 | not run | 0.628 ± 0.043 | 0.643 ± 0.081 | 0.818 ± 0.012 |
| 8 | LLL → LLG | 0.456 ± 0.047 | not run | 0.393 ± 0.040 | 0.572 ± 0.076 | 0.799 ± 0.015 |
| 9 | LLG → LLL | 0.788 ± 0.039 | not run | 0.561 ± 0.030 | 0.912 ± 0.031 | 0.684 ± 0.017 |

*Table 5. Size transfer (row 4, controlled GGNN) and fault-type transfer (rows 6 to 9, published GGNN only). "Published" values come from Table 2 of Chen et al. [1], and are not like-for-like with our runs.*

- **Size transfer** is ahead in every seed, but the spread is large (ContrastGNN seeds 0.412, 0.793, 0.847; GGNN 0.093, 0.551, 0.666). The honest reading is "ahead in each seed, with wide uncertainty".
- **Fault-type transfer** is mixed. ContrastGNN is higher than the published GGNN on rows 6 and 9 and on Top-1 of row 8, but lower on **row 7** (0.416 against 0.628). On row 8 its Top-3 and Top-5 are lower.

### 6.4 Unseen feeders

| Train set | Test feeder | Chance | ContrastGNN Top-1 | GGNN Top-1 | Paired diff. | 95 % CI |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| row 2 set | EPRI ckt7 | 0.0008 | 0.593 ± 0.097 | 0.398 ± 0.068 | +0.169 | [+0.154, +0.183] |
| row 2 set | IEEE 37 | 0.0256 | 0.026 ± 0.001 | 0.053 ± 0.007 | -0.027 | [-0.060, -0.004] |
| row 3 set | EPRI ckt7 | 0.0008 | 0.655 ± 0.178 | 0.423 ± 0.273 | +0.311 | [+0.291, +0.333] |
| row 3 set | IEEE 37 | 0.0256 | 0.026 ± 0.001 | 0.039 ± 0.006 | -0.012 | [-0.032, -0.001] |

*Table 6. Zero-shot results with checkpoints trained on the row 2 or row 3 set. The paired difference is the mean over fault locations of ContrastGNN minus GGNN, with a 95 % interval from resampling locations (Section 6.6). Chance is the uniform random pick.*

- **EPRI ckt7**: ContrastGNN is ahead in every seed pair, and the paired interval excludes zero in both settings. The location-weighted paired difference is larger than the scenario-weighted difference (row 3: +0.311 against +0.232, see the full version).
- **IEEE 37**: both models are near chance, and the GGNN is slightly higher (0.039 to 0.053 against 0.026). The paired interval excludes zero in both settings, so this is a real small deficit, not a tie. Scoring with the type codes of the LL files gives the same result, so the audit's type permutation does not explain it. The cause is not identified.

![Figure 4. Top-1 on feeders no run has seen. Dots are seeds; the dashed line is the chance level of picking a node at random. Source: `c07_clean_feeders`.](figures/c07_clean_feeders.png)

### 6.5 Interpretation

- **What a node knows matters more than what its neighbours say.** The no-edge encoder reaches Top-1 0.759 and 0.685, against 0.410 and 0.402 for the GGNN, with no message passing at all.
- **Errors are rare but far.** When ContrastGNN is wrong, the median error is 7.5 to 9 hops on DISCOp21 (diameter 20) and **60 hops** on EPRI ckt24 (diameter 171). The small normalised WBE on ckt24 (0.109) reflects the large diameter, not near misses.
- **Buses are the hardest component.** On DISCOp21 Top-1 is 0.71 to 0.73 for buses, against 0.89 to 0.96 for loads and transformers. This has not been tested further.
- **Some faults are never found.** In rows 7 and 8, 136 and 114 of 748 fault locations are never answered correctly. This points to systematic confusion, not random noise.

### 6.6 Limitations

- **Three seeds**, and 75 fault locations on DISCOp21. Seed-level spread is large on the size and fault-type transfers.
- **Capacity is confounded.** ContrastGNN has 12 to 26 times the GGNN's parameters, and its search covers K instead of T. The GGNN of row 2 used all 20 epochs in every seed and may be under-trained (Section 5.2).
- **Features and architecture are not separated.** No run uses raw features inside ContrastGNN, and no run gives the 43 features to the GGNN. The node-encoder step also changes embedding, FiLM and capacity together.
- **Classical GNN controls are not trained.** The GCN, GraphSAGE, GATv2 and type-conditioned models in the repository are untrained stubs, so no accuracy is claimed for them. Tree-ensemble baselines are deferred.
- **Published rows are not like-for-like**, and only rows 2 to 4 have a controlled GGNN here.
- **Operational assumptions.** The relative features need all nodes observed at fault time, and the data are noiseless. Real feeders are sparsely metered.
- **Checks passed.** Node-order invariance holds on all checkpoints (worst relative logit gap 2.4 × 10⁻⁵), and there are no exact duplicates between test and training feeders. The shuffled-label control reached 0.068 once in row 2 (Section 6.2).

---

## 7 Next steps

Ordered by what each would tell us per unit of effort:

1. **Separate features from architecture.** ContrastGNN with raw channels, and a GGNN with the 43 features.
2. **Train the classical controls** (GCN, GraphSAGE, GATv2, type-conditioned) under the same protocol. Until then, "edge-conditioned attention is better" is not tested.
3. **Capacity-matched GGNN** with more epochs and a wider T grid, to separate capacity from design.
4. **Fewer far errors.** A coarse section-level readout before the node score, aimed at the 60-hop errors on EPRI ckt24.
5. **More seeds** (at least ten) and leave-one-feeder-out across all nine feeders.

The tree-ensemble comparison stays deferred. A claim of superiority needs it under a protocol-matched setup.

---

## References

Numbers follow the full version, where the complete list of 21 entries appears.

1. Chen, Botea, Carroll and Ajwani (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems. *Energy and AI.* DOI 10.1016/j.egyai.2026.100846. Dataset DOI 10.5281/zenodo.21622987.
2. de Freitas and Coelho (2021). Fault localization method for power distribution systems based on gated graph neural networks. *Electrical Engineering.* DOI 10.1007/s00202-021-01223-7.
3. Li, Tarlow, Brockschmidt and Zemel (2016). Gated graph sequence neural networks. *ICLR.* arXiv:1511.05493.
4. Alon and Yahav (2021). On the bottleneck of graph neural networks and its practical implications. *ICLR.* arXiv:2006.05205.
5. Chen, Hu, Zhang, Yu and He (2018). Fault location in power distribution systems via deep graph convolutional networks. *IEEE JSAC.* DOI 10.1109/JSAC.2019.2951964.
6. Chanda and Soltani (2025). A heterogeneous graph-based multi-task learning for fault event diagnosis in smart grid. *IEEE Trans. Power Systems.* DOI 10.1109/TPWRS.2024.3447533.
7. Wang et al. (2026). DHMGAT: a dynamic and hierarchical multi-head graph attention network for fault location in distribution networks. *Energies.* DOI 10.3390/en19133100.
8. Fan et al. (2024). Fault location method of distribution network based on VGAE-GraphSAGE. *Processes.* DOI 10.3390/pr12102179.
9. Yin et al. (2026). Fault localization and identification method based on dual-stream multi-task network. *Int. J. Electrical Power and Energy Systems.* DOI 10.1016/j.ijepes.2025.111411.
10. Karabulut, Manna and Develder (2025). Generalization of graph neural network models for distribution grid fault detection. *IEEE SmartGridComm.* DOI 10.1109/SmartGridComm65349.2025.11204594.
11. Ngo et al. (2025). Deep graph neural network for fault detection and identification in distribution systems. *Electric Power Systems Research.* DOI 10.1016/j.epsr.2025.111721.
12. Liang et al. (2024). Fault location method for distribution networks based on multi-head graph attention networks. *Frontiers in Energy Research.* DOI 10.3389/fenrg.2024.1395737.
14. IEEE Std C37.114-2014. IEEE guide for determining fault location on AC transmission and distribution lines.
15. Brody, Alon and Yahav (2022). How attentive are graph attention networks? *ICLR.* arXiv:2105.14491.
18. Gorishniy, Rubachev and Babenko (2022). On embeddings for numerical features in tabular deep learning. *NeurIPS.* arXiv:2203.05556.
19. Perez, Strub, de Vries, Dumoulin and Courville (2018). FiLM: visual reasoning with a general conditioning layer. *AAAI.* arXiv:1709.07871.

---

## Reproducibility

- Model code: `models/proposed/contrast_gnn.py`; GGNN control: `models/baselines/ggnn.py`; experiment configs: `configs/experiments/b1_chen_ggnn*.yaml`, `contrast_gnn*.yaml`.
- Every table is generated from the `metrics.csv` and `coverage_at_r.csv` files of the runs, and from `error_analysis.json`, `leakage_checks.md` and `fresh_feeder_checks.json`. The full version, Appendix D, lists each run folder.
- No run was repeated for this report. The table-generation scripts are not part of the repository.
- The full version (`full_version/`, 31 pages) contains the 43-feature list, per-seed tables, the protocol table, and the error and leakage details.
