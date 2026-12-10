---
title: "ContrastGNN: Scenario-Relative Node Encoding with Edge-Conditioned Attention for Fault Localization on Unseen Distribution Feeders"
---

# ContrastGNN: Scenario-Relative Node Encoding with Edge-Conditioned Attention for Fault Localization on Unseen Distribution Feeders

*Technical report · P4REST project · November 2026*

> **Scope and provenance.** This report explains the ContrastGNN model, what it adds over the gated graph neural network (GGNN) baseline and over classical GNN families, and how well it works. Everything in it is taken from the code in this repository and from result files that already existed (`reports/step04_train/`, `reports/contrast_table2/`, `reports/fresh_feeders/`). **No model was trained or evaluated for this report.** Random Forest results are deliberately left out for now, by decision of the project owner; they are not hidden, only deferred. Every number can be traced to a file listed in Appendix D.

## Abstract

Finding the faulted piece of equipment on a distribution feeder quickly is the first step of restoring power. Graph neural networks (GNNs) are a natural fit because a feeder is a graph, but until 2026 almost every published locator was trained and tested on one small feeder. The benchmark of Chen et al. (2026) changes this: 81,646 simulated faults on nine feeders, scored node by node, with protocols that hold out a whole feeder, a much larger feeder, or a different fault type. On it, the reference GGNN reaches a Top-1 accuracy of about 0.40 on the unseen feeder DISCOp21 in our controlled runs.

We introduce **ContrastGNN**, a model of 117 k to 254 k parameters (depending on the number of graph layers selected) built on one observation: a fault is not recognised by how large a node's readings are, but by how that node compares with the *other nodes of the same scenario*. ContrastGNN (A) turns the raw readings of every node into 43 scenario-relative features (rank, size relative to the largest, and within-type z-score of eight fault-minus-prefault quantities), (B) embeds each feature with a periodic numeric embedding and refines the node with residual blocks conditioned on equipment type, and (C) lets nodes exchange information through edge-conditioned attention layers and a whole-scenario summary. A readout scores every node, and a softmax over the nodes of the feeder gives a ranked list of fault candidates.

Under the same split, seeds, validation and early stopping, ContrastGNN reaches Top-1 **0.906 ± 0.031** (four training feeders) and **0.932 ± 0.015** (five) on DISCOp21, against **0.410 ± 0.074** and **0.402 ± 0.055** for the GGNN control, and wins in all nine seed pairs across three settings. Removing the graph layers keeps about 0.76 and 0.69, so most of the gain comes from the node encoder and a substantial part (+0.15 and +0.25) from the graph. Controls that destroy the labels or the electrical readings fall to chance. The gains do not extend to everything: on the unseen feeder IEEE 37 both models are at chance, size and fault-type transfer are high-variance, and when ContrastGNN is wrong its answer is usually far from the true node. We state which parts of the design are backed by ablations and which are still hypotheses.

## Key results at a glance

| Setting (test feeder) | GGNN control, Top-1 | ContrastGNN, Top-1 | Gain | Seeds won |
|:---|---:|---:|---:|---:|
| DISCOp21, four training feeders | 0.410 ± 0.074 | **0.906 ± 0.031** | +0.496 | 3 / 3 |
| DISCOp21, five training feeders | 0.402 ± 0.055 | **0.932 ± 0.015** | +0.530 | 3 / 3 |
| EPRI ckt24 (size transfer) | 0.437 ± 0.303 | **0.684 ± 0.237** | +0.247 | 3 / 3 |
| EPRI ckt7, never seen (five feeders) | 0.423 ± 0.273 | **0.655 ± 0.178** | +0.232 | 3 / 3 |
| IEEE 37, never seen (five feeders) | 0.039 ± 0.006 | 0.026 ± 0.001 | −0.012 | both at chance (0.0256) |

*Mean ± standard deviation over seeds 42, 123 and 456. "GGNN control" is the reference GGNN re-run in this repository under the same protocol as ContrastGNN. The ContrastGNN settings and the GGNN control are described in Sections 5 and 6.*

**Terms.** *Scenario*: one simulated fault, with fault-time and pre-fault readings at every node of a feeder. *Top-k*: the true node is among the *k* highest-scoring nodes. *BBE / WBE*: best-guess and weighted error, in hops between the answer and the true node (lower is better), also given divided by the feeder diameter ("norm."). *Cov@r*: share of faults whose best guess lies within *r* hops of the true node. *SLG, LL, LLG, LLL*: single-line-to-ground, line-to-line, double-line-to-ground and three-phase faults. *Diameter*: the longest shortest path in a feeder, in hops. *Control*: the same model with a necessary ingredient removed on purpose (labels shuffled, readings removed), used to check that a result is not a shortcut.

---

## 1 Introduction and motivation

### 1.1 Why fault localization matters

When a short circuit occurs on a distribution feeder, protection devices open and customers lose power. Restoring them follows the sequence of fault location, isolation and service restoration (FLISR): the operator must know *where* the fault is before crews can be dispatched and healthy sections re-energised through alternative paths. The shorter the search region, the shorter the outage. Classical locators based on impedance or on travelling waves assume a roughly linear line with uniform impedance and a known electrical path (IEEE Std C37.114) [14]. Those assumptions fail on radial, unbalanced, frequently reconfigured medium- and low-voltage networks, and become weaker as inverter-based generation and electric-vehicle charging make power flow bidirectional [10]. The operational question is therefore data-driven: *given the voltage and current readings at the nodes after a fault, which node (or at least which neighbourhood) is faulty?*

![Figure 1. The task and the metrics on a toy 12-node feeder. The model scores every node; the highest score is its answer (Top-1); Top-3 and Top-5 allow the true node to be among the best three or five; BBE and WBE measure how many hops away the answer is. Source: `f00_glossary`.](figures/f00_glossary.png)

### 1.2 What makes the problem hard

Three properties of the data shape every design choice in this report.

1. **The feeder is a large tree.** Radial feeders have almost no cycles; nearly every edge is a bridge. Diameters range from 15 hops on IEEE 37 to 177 on EPRI ckt5. Information from a far lateral must cross many hops to reach the substation side, and a fixed-size message gets crowded on the way (over-squashing, Alon and Yahav [4]; Figure 5).
2. **Nodes are components, not just buses.** Loads, transformers, fuses, capacitors and regulator controls are nodes too, and 63.4 % of all fault labels point at a component that is not a bus (Section 2.3). A locator must distinguish a fault at a transformer from one at the load behind it.
3. **The model must work on feeders it has never seen.** An operator deploys a locator on a network that was not in the training set. A model that memorises one feeder's layout would be useless there. This is an *inductive* setting, and it is the setting the rest of this report is about.

Two further facts, both established by the repository audit, bound what any model can do on this data: the eight electrical channels are min-max scaled per feeder with no inverse (so physical quantities such as impedance or Kirchhoff residuals cannot be recovered), and the simulations are noiseless, fully observed and contain no distributed generation (Section 2.3).

---

## 2 Prior work and the datasets that led to this benchmark

### 2.1 Early GNN locators and the single-feeder habit

A graph neural network passes messages along the edges of the feeder so that each node's score depends on its electrical surroundings. Chen, Hu, Zhang, Yu and He [5] showed a graph convolutional locator on IEEE 123. Later work applied gated message passing [2], multi-head attention [11, 12], GraphSAGE [8, 9, 10], heterogeneous multi-task graphs [6] and hierarchical attention with line parameters [7]. The pattern across these studies is the same: **one small simulated feeder, usually IEEE 33 or IEEE 123, with training and test scenarios drawn from the same network.** In-distribution accuracy on such a setup is high and says little about transfer. The GGNN of de Freitas and Coelho [2], for instance, was built on roughly 595 training samples with about 40,000 parameters.

### 2.2 The missing object: a public multi-feeder, node-level benchmark

What was missing was a public dataset large enough, and varied enough, to *test* transfer to an unseen topology, an unseen size and an unseen fault type. Chen, Botea, Carroll and Ajwani [1] provide it. The release contains **81,646 OpenDSS scenarios on nine IEEE, EPRI and DISCO feeders**, with four short-circuit types (SLG, LL, LLG, LLL), node-level labels, and per-node measurements before and during the fault. Table 1 lists the feeders. Their diameters span an order of magnitude, which is exactly what stresses a fixed message-passing budget.

| Feeder | Nodes | Diameter (hops) | Role in the protocols used here |
|:---|---:|---:|:---|
| IEEE 37 | 39 | 15 | never trained on; zero-shot test only |
| DISCO p1uhs21 | 75 | 20 | held-out test feeder, rows 2–3 |
| IEEE 123 | 132 | 31 | training |
| IEEE 34 | 56 | 31 | training |
| EPRI ckt7 | 1,255 | 66 | never trained on; zero-shot test only |
| DISCO p1uhs23 | 476 | 82 | training |
| IEEE LV | 907 | 165 | training (row 3 only) |
| EPRI ckt24 | 6,058 | 171 | held-out test feeder, rows 4 and 6–9 |
| EPRI ckt5 | 2,998 | 177 | training |

*Table 1. Feeders of the benchmark (node counts from the repository audit; IEEE LV has 907 observed nodes, one more than the README). Zero-shot feeders EPRI ckt7 and IEEE 37 are used only after training, with saved checkpoints.*

![Figure 2. The held-out feeders (orange) drawn as rooted trees, with the substation at the root. Source: `f17_rooted_feeders`.](figures/f17_rooted_feeders.png)

The merit of this benchmark is that it makes four questions measurable that earlier datasets could not ask: does a model transfer to a feeder it never saw (rows 2–3), to a feeder 80 times larger (row 4), to a fault type it was not trained on (rows 6–9), and does it keep its accuracy when the answer is judged by hop distance rather than only by exact match? Chen et al. also report a lesson that frames our work: they reproduced the GGNN of [2] on its original small data, found it nearly uniform over a lateral (right region, no exact node), cut its size from about 40,000 to about 10,000 parameters, and concluded that capacity reduction "was far from sufficient" and that more diverse data was needed.

| Chen Table 2 row | Training feeders | Held-out feeder | Fault type(s) | Train scenarios | Test scenarios |
| :--- | :--- | :--- | :--- | :--- | ---: |
| 2 | IEEE123, IEEE34, EPRIckt5, DISCOp23 | DISCOp21 | SLG | 14,354 | 1,340 |
| 3 | the four above + IEEE LV | DISCOp21 | SLG | 18,707 | 1,340 |
| 4 | IEEE123, IEEE34, EPRIckt5, DISCOp23 | EPRI ckt24 | SLG | 14,354 | 15,044 |
| 6 | the four small and medium feeders | EPRI ckt24 | train SLG, test LLG | 14,354 | 2,928 |
| 7 | the four small and medium feeders | EPRI ckt24 | train LL, test LLG | 3,126 | 2,928 |
| 8 | the four small and medium feeders | EPRI ckt24 | train LLL, test LLG | 1,270 | 2,928 |
| 9 | the four small and medium feeders | EPRI ckt24 | train LLG, test LLL | 3,126 | 1,432 |

*Table 2. Protocols used in this report (numbering follows Table 2 of Chen et al. [1]). Row 5 (the GGNN with normalised features) was not run for ContrastGNN, by project decision. Row 2 of the original paper is a different model family and is out of scope here.*

![Figure 3. Do the held-out feeders look like the training feeders? DISCOp21 has a different node-type mix (few buses, many transformers) and a much smaller diameter; EPRI ckt24 is larger than every training feeder except two. Source: `f12_structure_shift`.](figures/f12_structure_shift.png)

### 2.3 What the local audit adds

A line-by-line audit of the released tensors (`reports/step01_02/`) qualifies how results can be interpreted:

- **Labels are components.** 63.4 % (51,738 of 81,646) of fault labels are not buses, although the README speaks of "eligible buses". Per-feeder non-bus shares range from 6.5 % (IEEE LV) to 93.8 % (DISCOp21).
- **Per-feeder min-max scaling with no inverse.** The eight electrical channels lie in [0, 1] for each feeder separately. Physical claims (phase coupling, Kirchhoff current-law residuals, impedance) cannot be supported from these tensors. ContrastGNN therefore uses *statistical* contrasts between nodes, never physical units.
- **Directed EPRI adjacency and permuted IEEE 37 types.** EPRI adjacency is stored directed (n−1 non-zeros), so hop distance is computed by breadth-first search on the undirected graph, not from the released distance matrix. On IEEE 37, ten of 39 node-type codes change between the SLG and the LL/LLG/LLL files, so a row is not the same device across fault files.
- **Exact duplicates.** 878 EPRI ckt5 LLG samples are copies of LLL samples.
- **No noise, no missing meters, no distributed generation, no branch impedance** (Chen et al. §6).

![Figure 4. What the fault labels point at (top) and two data-integrity findings (bottom). Sources: `f10_label_types`, `f13_data_integrity_examples`.](figures/f10_label_types.png)

![](figures/f13_data_integrity_examples.png)

---

## 3 The GGNN baseline

### 3.1 What it computes

Chen et al. [1] reuse the gated graph neural network of de Freitas and Coelho [2], itself an application of the gated graph sequence network of Li et al. [3]. In this repository it is `models/baselines/ggnn.py` (class `ChenGgnn`). For node *i* with input vector x_i (nine channels: eight electrical readings and the node-type code as a number):

```
h_i(0)   = ReLU( W x_i + b )                                  # 9 → 32
for t = 1 … T:
    a_i  = Σ_{j → i} h_j(t−1)  ‖  Σ_{i → j} h_j(t−1)         # sum over in- and out-neighbours
    h_i(t) = GRUCell( a_i , h_i(t−1) )                         # one shared GRU, 64 → 32
score_i  = w · h_i(T) + b                                      # one logit per node
```

All nodes use the same weights, and the same GRU is unrolled *T* times, so the parameter count (**9,761**) does not grow with *T*. *T* is chosen per seed from {4, 8, 16, 32} with a validation grid. The training objective is a softmax cross-entropy over the nodes of the feeder with the true faulted node as the label, which matches the task: **one fault per scenario**, and the model produces a ranking of candidate nodes.

### 3.2 What it achieves

On the unseen feeder DISCOp21 the published GGNN reaches Top-1 0.440 ± 0.053 (row 3 of Chen et al. [1]). Re-run in this repository with the same split, seeds, validation fraction, early stopping and a four-cell validation grid, the GGNN control reaches **0.402 ± 0.055** (five training feeders) and **0.410 ± 0.074** (four). The two agree, which is also a sanity check of our training harness. Its normalised errors are moderate (WBE_norm about 0.26–0.29): when it is wrong it is often in the right neighbourhood but not on the right node.

### 3.3 Characteristics that limit it

We list the properties of the design that matter for what follows. Each is a property of the code; the evidence that they *cause* the low accuracy is discussed in Section 7.

1. **Fixed unroll against very different diameters.** A node can only hear from nodes within *T* hops. Diameters of 15–177 make any single *T* a compromise: too small leaves far laterals unreached, too large makes the fixed-size state summarise a rapidly growing neighbourhood (Figure 5; Alon and Yahav [4]). The validation grid does not settle it: the selected *T* varies from 4 to 32 across seeds (Section 5.2).
2. **One undifferentiated sum.** Neighbour messages are added with equal weight, so a current reading on a transformer and a voltage reading on a bus are mixed without regard to equipment type, and there is no way to give one neighbour more weight than another.
3. **Equipment type enters as a number.** The node-type code (0–10) is one of the nine input channels, i.e. a continuous scalar, although the codes are labels with no order.
4. **No node is compared with the rest of its scenario.** A node's score is computed from its own readings and from what its neighbours' states carry. Fault evidence, however, is relative: it is the node whose readings *deviate more than the others in this scenario* that is suspicious (Section 4.1).
5. **Small capacity.** 9,761 parameters, chosen to avoid over-fitting on the original 595-sample data [1].

![Figure 5. Why long chains of message passing get crowded: the circled node must summarise a growing neighbourhood in a fixed-size vector. Source: `f01_message_passing`.](figures/f01_message_passing.png)

### 3.4 An intermediate attempt: SweepGnn

Before ContrastGNN, the project tried to fix the message schedule rather than the evidence. **SweepGnn** (`models/proposed/sweep_gnn.py`, 11,061 parameters) replaces *T* synchronous steps with two sweeps over the rooted feeder tree, as the classical radial power-flow solver does: leaves to substation (each parent pools its children's messages by max and mean, transformed by the child's equipment type) and substation to leaves. Two sweeps cover any depth, so there is no *T*, and equipment type enters as an embedding. Version 2 adds ungated max, mean and path-mean channels (12,045 parameters).

SweepGnn did not close the gap: Top-1 0.392 ± 0.109 (four feeders) and 0.373 ± 0.123 (five), with v2 at 0.390 ± 0.143 (Section 6.1). The hop-distance profiles of the two models on DISCOp21 are nearly indistinguishable (Figure 6). A better schedule of messages did not help because **the information being passed was not the bottleneck.** That pointed to the inputs.

![Figure 6. Right neighbourhood, wrong node? Share of faults answered within *h* hops, for the GGNN and SweepGnn variants (earlier runs). The three SweepGnn variants and GGNN overlap on DISCOp21. Source: `f25_hop_error_cdf`.](figures/f25_hop_error_cdf.png)

![Figure 7. A T-step GNN against two sweeps on a toy feeder. Source: `f16_sweeps_vs_t_steps`.](figures/f16_sweeps_vs_t_steps.png)

---

## 4 ContrastGNN: the gap, the idea and the architecture

### 4.1 The gap in three parts

Section 3 leaves three gaps between what the GGNN family does and what the task needs.

**G1. The evidence for a fault is relative, not absolute.** If a fault were visible as "the nodes with the largest change", a threshold would do. It is not that simple. Averaged over scenarios, the absolute fault-minus-prefault change at the true node is only **1.07 to 2.24 times** the change at nodes five or more hops away (Table 3a; Figure 8): 1.28 on DISCOp21 and 2.20 on EPRI ckt24. On DISCOp21 the true node changes by 0.219 on average while nodes one hop away change by 0.175. Meanwhile the *scale* of the readings differs strongly between feeders (0.12 on EPRI ckt5, 0.22 on IEEE 34), and between equipment types. What identifies the fault is where the node stands *among the other nodes of this scenario, and among nodes of its own type*. A GGNN node never sees that: it receives a sum of neighbour states, not a comparison.

| Feeder (role) | Change at true node | 1 hop | 2–4 hops | 5+ hops | Ratio true / 5+ hops |
|:---|---:|---:|---:|---:|---:|
| IEEE 34 (train) | 0.218 | 0.193 | 0.194 | 0.181 | 1.20 |
| IEEE 123 (train) | 0.212 | 0.150 | 0.140 | 0.132 | 1.60 |
| DISCOp21 (unseen) | 0.219 | 0.175 | 0.160 | 0.171 | 1.28 |
| DISCOp23 (train) | 0.136 | 0.095 | 0.095 | 0.079 | 1.71 |
| IEEE LV (train) | 0.199 | 0.194 | 0.191 | 0.187 | 1.07 |
| EPRI ckt5 (train) | 0.124 | 0.059 | 0.058 | 0.055 | 2.24 |
| EPRI ckt24 (unseen) | 0.121 | 0.057 | 0.059 | 0.055 | 2.20 |

*Table 3a. Mean absolute fault-minus-prefault change of the inputs, by distance from the fault (300 scenarios per feeder, `reports/step04_train/20261103T230427Z/tables/signal_contrast.csv`).*

![Figure 8. Is the fault visible in the inputs, and is it the same on unseen feeders? Left: mean change by distance from the fault. Right: ratio of the change at the true node to the change at far nodes (1 = invisible). Source: `f27_signal_contrast`.](figures/f27_signal_contrast.png)

**G2. Graph structure should refine a strong node representation, not create it.** In the GGNN every node starts from nine raw numbers and the graph has to do all the work of building evidence. A better division of labour is to make each node's own representation as informative as possible (G1) and then use the graph for what only the graph can supply: *which neighbours agree or disagree with this node*, and in which direction along the feeder (towards or away from the substation).

**G3. Nothing summarises the scenario as a whole.** Whether a node is suspicious depends on the whole fault event: how extreme is the most extreme node? A fixed number of local message rounds cannot supply that quantity on a feeder of 6,000 nodes.

### 4.2 The idea in one sentence

> *Describe every node by how it compares with the other nodes of the same scenario (and the other nodes of its type), encode that description with a strong tabular network, and only then let nodes exchange information through attention whose weights are conditioned on how the two ends of each edge differ.*

The name follows from the first part: the features are *contrasts*. Figure 9 shows the whole model; each block of the figure is explained below.

![Figure 9. Architecture of ContrastGNN (default configuration, K = 2 relational layers, 162,481 parameters). The small drawings show what each block does on toy values, not on data. Parameter counts are read from the built model object. The trained models used K between 1 and 4 (Table 5). Source: `f15c_contrast_gnn_architecture`.](figures/f15c_contrast_gnn_architecture.png)

### 4.3 Block A: scenario-relative features (fixed formulas, nothing learned)

For every node *i* of a scenario the model reads the nine released channels: fault-time readings f_i (as the code reads them: current magnitude and angle, voltage magnitude and angle), pre-fault readings p_i (the same four quantities), and the node-type code. From these it computes **43 features** with fixed formulas inside the model:

- **19 base features**: the 8 raw channels; the 4 signed differences d = f − p; the 4 absolute differences |d|; and 3 log ratios, log(1 + f/(p + ε)) for voltage magnitude (ε = 10⁻³ and 10⁻²) and for current magnitude (ε = 10⁻³).
- **24 contrast features**: for each of **8 quantities** q (|ΔI magnitude|, |ΔI angle|, |ΔV magnitude|, |ΔV angle|, voltage sag p − f of the voltage magnitude, the two voltage log ratios, and the fault-time current magnitude), three views computed over the nodes of the scenario:

```
rank_k(i)  = ( #{j: q_kj < q_ki} + #{j: q_kj <= q_ki} ) / (2N)   # in (0,1); ties share the mid-rank
scale_k(i) = q_ki / ( max_j |q_kj| + 1e-6 )                      # size relative to the largest
z_k(i)     = clamp( (q_ki - mean_g) / (std_g + 1e-6), -10, 10 )  # g = nodes of the same type
```

*N* is the number of nodes of the feeder. A node of a type that appears only once in the feeder gets z = 0. The full list is in Appendix A. Three properties matter: the features are **scale-free** (a rank or a ratio to the largest does not depend on the feeder's absolute level), **type-aware** (z compares a transformer with transformers), and **permutation-equivariant** (they do not depend on how the nodes are ordered; Section 6.10 checks this on the trained models). They require the readings of all nodes of the scenario, i.e. full observability, which is the setting of this benchmark.

### 4.4 Block B: numeric embedding and the node encoder

**Periodic numeric embedding.** Each of the 43 scalar features gets its own small embedding: with eight learnable frequencies f_m (one set per feature, initialised from a standard normal) the value *v* becomes [sin(2π f_m v), cos(2π f_m v)] for m = 1…8, a 16-number vector, which a per-feature linear map turns into 8 numbers followed by a ReLU. The 43 results are concatenated (43 × 8 = 344 numbers per node). This follows the finding of Gorishniy et al. [18] that periodic numeric embeddings let plain neural networks represent the sharp, non-monotone responses to a scalar that tree ensembles capture naturally. It has not been ablated in this repository (a `linear` switch exists but no run uses it).

**Projection and added context.** A linear map takes the 344 numbers to the hidden size 64, then a learned **node-type embedding** (11 × 64) and a **depth encoding** (breadth-first depth from the substation, 8-dimensional, mapped to 64) are added.

**Residual blocks with FiLM.** Two pre-norm residual blocks refine every node independently: LayerNorm [20], then a feature-wise modulation by node type, FiLM [19] (scale γ and shift β looked up from the type and initialised to the identity), then an MLP 64 → 128 → 64 with GELU and dropout 0.1, added back to the input.

At this point every node has been encoded without any graph. This stage on its own is the "no-edge" model used in the ablation (Section 6.7).

### 4.5 Block C: relational layers (K of them)

**Edge features.** For every feeder line (u, v) the model builds a 17-number description: the difference of the eight contrast quantities of the two ends, the difference of their eight ranks, and the sign of the depth difference (+1, −1 or 0: is the message travelling away from or towards the substation). A small MLP (17 → 32 with GELU, shared by all layers) turns it into a 32-number edge vector e_uv. **This is the key difference from a standard attention layer**: the edge carries *how much the two ends differ in evidence*, so the layer can learn to listen to neighbours that disagree with a node, or that agree, depending on where the fault is likely to be.

**Edge-conditioned attention (GATv2 form [15]).** In each layer, with z = LayerNorm(h), four heads (16 numbers each) compute for every edge u → v

```
s_uv = a . LeakyReLU_0.2( W_s z_u + W_d z_v + W_e e_uv )   # one score per head
a_uv = softmax of s_uv over the edges arriving at v          # attention weights
m_uv = W_m z_u + b + W_me e_uv                               # message, also edge-conditioned
h_v  = h_v + W_o * sum_u a_uv m_uv                           # residual update
```

Putting the non-linearity before the attention vector gives the "dynamic" attention of GATv2, in which the ranking of neighbours can depend on the receiving node.

**Whole-scenario summary (virtual node).** The layer then computes c = LayerNorm(h), forms [mean_i c_i ‖ max_i c_i] over *all* nodes of the scenario, maps it linearly to 64 numbers and adds it to every node. This is the single vector through which every node learns how extreme the scenario is (the master-node idea of Gilmer et al. [21]). It answers G3 without any message-passing distance.

**Feed-forward and residual.** A pre-norm MLP 64 → 128 → 64 closes the layer. The K layers do not share weights and are not zero-initialised, so the graph contributes from the first step. K is chosen from {1, 2, 3, 4} by a validation grid.

### 4.6 Readout and objective

A LayerNorm and an MLP 64 → 64 → 1 give one score per node. Training minimises the softmax cross-entropy over the nodes of the feeder, with the single true node as the label (**one fault per scenario**), exactly as for the GGNN. The softmax turns the scores into probabilities over the nodes; ranking them gives the Top-1, Top-3 and Top-5 answers. Nothing in the model, loss or metrics assumes more than one fault at a time.

### 4.7 Size and cost

| Component | Parameters (K = 2) | Added per extra relational layer |
| :--- | ---: | ---: |
| Periodic numeric embedding (43 features × 8) | 6,192 | – |
| Input projection 344 → 64 | 22,080 | – |
| Node-type embedding (11 × 64) | 704 | – |
| Depth projection (8 → 64) | 576 | – |
| Residual MLP blocks with FiLM (2 blocks) | 36,224 | – |
| Edge-feature MLP (17 → 32) | 576 | – |
| Edge-conditioned attention | 41,600 | 20,800 |
| Scenario context (virtual node) | 16,768 | 8,384 |
| Feed-forward in each relational layer | 33,408 | 16,704 |
| Readout (LayerNorm + MLP 64 → 64 → 1) | 4,353 | – |
| **Total, K = 2 (default configuration)** | **162,481** | – |

*Table 3. Parameters of ContrastGNN per block, read from the built model (nothing trained). With K = 1, 2, 3 the total is 116,593, 162,481 and 208,369 parameters, against 9,761 for the GGNN: 12 to 21 times larger. The "no-edge" ablation has 69,553 (7 times the GGNN).*

The node features cost O(N log N) per scenario (sorting for the ranks); each relational layer costs O(E · d) with E ≈ 2(N − 1) on a tree; and there is no unroll length *T*, so the cost does not grow with the feeder diameter. The parameter count does not depend on feeder size. The larger capacity is a confound for every comparison with the GGNN (Section 7.3).

### 4.8 How it differs from the GGNN and from classical GNN families

| | GGNN (control) | GCN / GraphSAGE | GAT / GATv2 | Type-conditioned SAGE | **ContrastGNN** |
|:---|:---|:---|:---|:---|:---|
| Node starts from | 9 raw channels (type as a number) | same | same | raw channels gated by a type embedding | 43 scenario-relative features, type embedded |
| Compared with the rest of its scenario? | no | no | no | no | **yes**: rank, ÷ max, within-type z; whole-scenario summary |
| Neighbour aggregation | equal-weight sum of in- and out-neighbours into a GRU | normalised sum / mean | attention on node states | SAGE mean | **attention conditioned on edge features** |
| Edge information | none | none | none | none | **differences of contrasts and ranks, direction flag** |
| Equipment type | scalar input | scalar input | scalar input | gate by embedding | embedding, FiLM, within-type z |
| Position in the tree | none | none | none | none | depth encoding, parent/child flag |
| Rounds of message passing | *T* unrolls (4–32), shared weights | 2 layers | 1 layer | 1 layer | *K* layers (1–4), separate weights |
| Parameters | 9,761 | untrained stub | untrained stub | untrained stub | 116,593–254,257 |
| Evidence in this repository | measured | **not run** | **not run** | **not run** | measured |

*Table 4. Design axes. The classical rows describe the controls B2–B5 as defined in `models/baselines/` (GCN: two GCNConv layers; GraphSAGE: two SAGEConv; GATv2: one GATv2Conv layer with one head; type-conditioned: a type gate then one SAGEConv). They are untrained stubs: **no accuracy is claimed for them.** Hierarchical GAT (B6) is likewise a stub.*

Three things set ContrastGNN apart from every row to its left: the **input representation** (relative, type-aware, scale-free), the **edge-conditioned attention** with contrast differences on the edges, and the **scenario summary**. Whether each of them is *responsible* for the accuracy is a separate question, answered partly by the ablation of Section 6.7 and otherwise left open (Section 7).

---

## 5 Experimental protocol

### 5.1 Data, splits and metrics

All runs use the splits of Table 2, the same data loaders and the same scoring code (`training/run.py`, `training/loop.py`, `eval/score.py`). Metrics are Top-1, Top-3, Top-5, weighted F1, BBE and WBE in hops and divided by the diameter (hops computed by breadth-first search on the undirected adjacency), and coverage within *r* hops (r = 1, 2, 3, 5). Every number is the mean ± standard deviation (n − 1) over seeds 42, 123 and 456. With three seeds, standard deviations are themselves uncertain; we therefore also report each seed (Appendix C) and paired differences (Section 6.2).

### 5.2 Training and model selection

Both models are trained with Adam (learning rate 10⁻³), 32 scenarios per batch, at most 20 epochs, early stopping with patience 3 on the validation loss, and 20 % of the training scenarios held out for validation; the epoch with the best validation loss is kept (no retraining on the full set). Each model has a four-cell validation grid of 8 epochs per cell: the GGNN searches *T* ∈ {4, 8, 16, 32}, ContrastGNN searches the number of graph layers *K* ∈ {1, 2, 3, 4}. Everything else (hidden sizes 32 and 64, dropout 0 and 0.1, four heads, edge size 32) is fixed in the experiment files `configs/experiments/b1_chen_ggnn*.yaml` and `contrast_gnn*.yaml`.

| Setting | Model | Selected by validation grid | Value, seeds 42 / 123 / 456 | Epochs run (cap 20) |
| :--- | :--- | :--- | ---: | ---: |
| Row 2 | GGNN | T (unroll steps) | 8 / 16 / 4 | 20 / 20 / 20 |
| Row 2 | ContrastGNN | K (graph layers) | 1 / 1 / 1 | 11 / 20 / 11 |
| Row 3 | GGNN | T (unroll steps) | 16 / 4 / 32 | 20 / 17 / 10 |
| Row 3 | ContrastGNN | K (graph layers) | 3 / 2 / 3 | 17 / 20 / 13 |
| Row 4 | GGNN | T (unroll steps) | 32 / 16 / 32 | 20 / 17 / 20 |
| Row 4 | ContrastGNN | K (graph layers) | 2 / 2 / 4 | 11 / 14 / 12 |

*Table 5. Hyper-parameters selected by the validation grid and number of epochs run. The GGNN of row 2 used all 20 epochs in every seed, so it may not have converged; ContrastGNN stopped earlier in most seeds.*

What is **held the same** for the two models: split, training and validation scenarios, seeds, optimiser, batch size, epoch cap, patience, number of grid cells and the scoring code. What **differs** and therefore confounds the comparison: the architecture (by design), the capacity (9,761 against 116,593–254,257 parameters), the dimension searched by the grid (*T* against *K*), hidden size and dropout.

### 5.3 Controls and ablations

- **Labels shuffled.** Training labels are permuted among the scenarios of each (feeder, fault type); features and graphs are unchanged; test labels are real. A model that still scores well would be using a shortcut.
- **Structure only.** The eight electrical channels are set to zero; node type and graph remain. This tests whether graph structure and node types alone identify the label.
- **No edges.** `graph_layers = 0`, `use_depth = False`: the model is the per-node encoder of Blocks A and B with the same 43 features. This separates the contribution of the graph from that of the node encoder.
- **Node-order invariance and exact duplicates** are checked on the saved checkpoints (Section 6.10).
- **Zero-shot feeders.** EPRI ckt7 and IEEE 37 appear in none of the Chen splits and were never used for training, tuning or design; saved checkpoints are evaluated on them once.

---

## 6 Results

All tables report mean ± standard deviation over the three seeds. **Bold** is not used for significance; it only marks ContrastGNN rows. Where a comparison is *not* like-for-like (published numbers), it is labelled so.

### 6.1 Unseen feeder DISCOp21: every metric against the controlled GGNN

DISCOp21 (75 nodes, diameter 20) is held out entirely; Chen et al. use it for rows 2 and 3 of their Table 2. Tables 6–9 give all metrics, and Figure 10 shows the Top-1 of every seed.

![Figure 10. Top-1 accuracy of every model on the held-out feeders. Dots are seeds, the black tick is the mean. Orange: GGNN control; blue: SweepGnn; pink: ContrastGNN without edges; green: full ContrastGNN; grey: controls that must fail (labels shuffled, structure only). Source: `r1_top1_by_model` (built from the `metrics.csv` of each run).](figures/r1_top1_by_model.png)

#### Row 2 setting: four training feeders

| Model | Params | Top-1 | Top-3 | Top-5 | F1 (weighted) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GGNN (control, same four feeders) | 9,761 | 0.410 ± 0.074 | 0.538 ± 0.087 | 0.597 ± 0.081 | 0.442 ± 0.098 |
| SweepGnn v1 | 11,061 | 0.392 ± 0.109 | 0.529 ± 0.065 | 0.601 ± 0.023 | 0.414 ± 0.141 |
| ContrastGNN without edges | 69,553 | 0.759 ± 0.076 | 0.968 ± 0.053 | 0.982 ± 0.032 | 0.747 ± 0.074 |
| ContrastGNN (full) | 116,593 | 0.906 ± 0.031 | 0.995 ± 0.009 | 0.997 ± 0.005 | 0.896 ± 0.036 |
| ContrastGNN, labels shuffled | 162,481 | 0.048 ± 0.028 | 0.130 ± 0.071 | 0.213 ± 0.109 | 0.017 ± 0.014 |
| ContrastGNN, structure only | 162,481 | 0.022 ± 0.000 | 0.052 ± 0.015 | 0.075 ± 0.007 | 0.001 ± 0.000 |

*Table 6. Row 2 setting, accuracy metrics (DISCOp21, 1,340 test scenarios, 75 fault locations).*

| Model | BBE (hops) | BBE (norm.) | WBE (hops) | WBE (norm.) | Cov@1 | Cov@2 | Cov@3 | Cov@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control, same four feeders) | 4.73 ± 1.13 | 0.237 ± 0.056 | 5.24 ± 0.14 | 0.262 ± 0.007 | 0.446 ± 0.065 | 0.475 ± 0.056 | 0.513 ± 0.050 | 0.594 ± 0.069 |
| SweepGnn v1 | 5.08 ± 1.00 | 0.254 ± 0.050 | 5.25 ± 0.79 | 0.263 ± 0.040 | 0.400 ± 0.117 | 0.433 ± 0.121 | 0.463 ± 0.131 | 0.550 ± 0.105 |
| ContrastGNN without edges | 2.03 ± 0.66 | 0.101 ± 0.033 | 2.10 ± 0.66 | 0.105 ± 0.033 | 0.759 ± 0.076 | 0.771 ± 0.073 | 0.792 ± 0.066 | 0.816 ± 0.054 |
| ContrastGNN (full) | 0.76 ± 0.34 | 0.038 ± 0.017 | 0.81 ± 0.29 | 0.041 ± 0.014 | 0.906 ± 0.031 | 0.906 ± 0.031 | 0.922 ± 0.032 | 0.936 ± 0.031 |
| ContrastGNN, labels shuffled | 7.55 ± 0.58 | 0.377 ± 0.029 | 8.25 ± 0.04 | 0.412 ± 0.002 | 0.080 ± 0.031 | 0.117 ± 0.052 | 0.177 ± 0.064 | 0.339 ± 0.069 |
| ContrastGNN, structure only | 6.97 ± 0.97 | 0.349 ± 0.049 | 8.17 ± 0.02 | 0.409 ± 0.001 | 0.055 ± 0.009 | 0.085 ± 0.004 | 0.144 ± 0.004 | 0.328 ± 0.039 |

*Table 7. Row 2 setting, distance metrics (BBE, WBE in hops and normalised by the diameter) and coverage within r hops.*

#### Row 3 setting: five training feeders (adds IEEE LV)

| Model | Params | Top-1 | Top-3 | Top-5 | F1 (weighted) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 9,761 | 0.402 ± 0.055 | 0.504 ± 0.101 | 0.538 ± 0.106 | 0.425 ± 0.075 |
| SweepGnn v1 | 11,061 | 0.373 ± 0.123 | 0.486 ± 0.104 | 0.575 ± 0.087 | 0.372 ± 0.129 |
| SweepGnn v2 (direct channels) | 12,045 | 0.390 ± 0.143 | 0.493 ± 0.180 | 0.556 ± 0.160 | 0.415 ± 0.161 |
| ContrastGNN without edges | 69,553 | 0.685 ± 0.083 | 0.925 ± 0.052 | 0.956 ± 0.040 | 0.672 ± 0.081 |
| ContrastGNN (full) | 162,481–208,369 | 0.932 ± 0.015 | 0.995 ± 0.004 | 0.995 ± 0.004 | 0.924 ± 0.015 |
| ContrastGNN, labels shuffled | 162,481 | 0.039 ± 0.005 | 0.070 ± 0.016 | 0.092 ± 0.025 | 0.014 ± 0.005 |
| ContrastGNN, structure only | 162,481 | 0.020 ± 0.004 | 0.062 ± 0.009 | 0.087 ± 0.004 | 0.001 ± 0.000 |

*Table 8. Row 3 setting, accuracy metrics.*

| Model | BBE (hops) | BBE (norm.) | WBE (hops) | WBE (norm.) | Cov@1 | Cov@2 | Cov@3 | Cov@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 5.20 ± 0.64 | 0.260 ± 0.032 | 5.78 ± 0.13 | 0.289 ± 0.007 | 0.434 ± 0.059 | 0.439 ± 0.054 | 0.465 ± 0.046 | 0.549 ± 0.013 |
| SweepGnn v1 | 5.04 ± 1.22 | 0.252 ± 0.061 | 5.56 ± 0.82 | 0.278 ± 0.041 | 0.397 ± 0.113 | 0.443 ± 0.124 | 0.474 ± 0.128 | 0.562 ± 0.121 |
| SweepGnn v2 (direct channels) | 4.50 ± 0.29 | 0.225 ± 0.015 | 4.95 ± 0.41 | 0.247 ± 0.020 | 0.423 ± 0.113 | 0.485 ± 0.083 | 0.522 ± 0.076 | 0.605 ± 0.030 |
| ContrastGNN without edges | 2.71 ± 0.77 | 0.136 ± 0.039 | 2.68 ± 0.75 | 0.134 ± 0.037 | 0.688 ± 0.079 | 0.700 ± 0.075 | 0.729 ± 0.069 | 0.762 ± 0.064 |
| ContrastGNN (full) | 0.47 ± 0.18 | 0.023 ± 0.009 | 0.58 ± 0.13 | 0.029 ± 0.006 | 0.934 ± 0.015 | 0.934 ± 0.015 | 0.950 ± 0.016 | 0.964 ± 0.016 |
| ContrastGNN, labels shuffled | 6.69 ± 0.67 | 0.334 ± 0.033 | 8.21 ± 0.03 | 0.410 ± 0.002 | 0.069 ± 0.008 | 0.089 ± 0.008 | 0.151 ± 0.021 | 0.357 ± 0.039 |
| ContrastGNN, structure only | 7.90 ± 2.59 | 0.395 ± 0.129 | 8.19 ± 0.03 | 0.409 ± 0.002 | 0.050 ± 0.017 | 0.067 ± 0.026 | 0.109 ± 0.056 | 0.276 ± 0.129 |

*Table 9. Row 3 setting, distance metrics and coverage.*

**Reading the tables.** In the row 3 setting the full ContrastGNN reaches Top-1 0.932, Top-3 and Top-5 0.995, weighted F1 0.924, an average best-guess error of **0.47 hops** (0.023 of the diameter) and a weighted error of 0.58 hops; 93.4 % of the faults are located exactly and 96.4 % within five hops. The row 2 setting is similar (Top-1 0.906, Top-3 0.995, BBE 0.76 hops). The GGNN control sits at Top-1 about 0.40, Top-5 0.54–0.60 and BBE 4.7–5.2 hops, and the two SweepGnn variants are no better. The distance metrics tell the same story as the accuracy: ContrastGNN is not merely ahead at exact match, it is ahead at every *r*.

### 6.2 Paired comparison, seed by seed

| Setting | Seed | GGNN Top-1 | ContrastGNN Top-1 | Difference |
| :--- | :--- | ---: | ---: | ---: |
| DISCOp21, four feeders | 42 | 0.419 | 0.928 | +0.509 |
| DISCOp21, four feeders | 123 | 0.478 | 0.870 | +0.392 |
| DISCOp21, four feeders | 456 | 0.332 | 0.919 | +0.587 |
| DISCOp21, five feeders | 42 | 0.418 | 0.935 | +0.517 |
| DISCOp21, five feeders | 123 | 0.447 | 0.916 | +0.469 |
| DISCOp21, five feeders | 456 | 0.340 | 0.946 | +0.605 |
| EPRI ckt24 (size) | 42 | 0.093 | 0.412 | +0.319 |
| EPRI ckt24 (size) | 123 | 0.551 | 0.793 | +0.241 |
| EPRI ckt24 (size) | 456 | 0.666 | 0.847 | +0.181 |

*Table 10. Top-1 of the full ContrastGNN and of the GGNN control in the same seed, for the three settings with a controlled GGNN.*

ContrastGNN is ahead of the GGNN in **all nine** seed pairs; the smallest gain is +0.181 (EPRI ckt24, seed 456) and the largest +0.605. Because both models share the same seed, split and validation data, this is a stricter statement than comparing two means with overlapping standard deviations. It remains a statement about three seeds.

### 6.3 Right neighbourhood or exact node?

![Figure 11. Share of faults located within *r* hops of the true node (mean over seeds; band is the min–max over seeds). Source: `r2_coverage_within_r`.](figures/r2_coverage_within_r.png)

Cov@r adds a different insight (Tables 7 and 9, Figure 11). The GGNN control gains 0.148 (row 2) and 0.115 (row 3) of coverage between r = 1 and r = 5: part of its wrong answers are near misses, the "right neighbourhood, wrong node" pattern described by Chen et al. ContrastGNN gains only **0.030** in both settings: its wrong answers are rarely near the truth. Section 6.9 shows this directly; it is a limitation as much as a strength, because a model that is wrong by a long way offers the operator no fallback region.

### 6.4 Size transfer: a feeder 80 times larger (row 4)

Training on feeders of up to about 3,000 nodes and testing on EPRI ckt24 (6,058 nodes, diameter 171).

| Model | Params | Top-1 | Top-3 | Top-5 | F1 (weighted) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 9,761 | 0.437 ± 0.303 | 0.581 ± 0.350 | 0.643 ± 0.282 | 0.430 ± 0.303 |
| SweepGnn v1 | 11,061 | 0.488 ± 0.175 | 0.710 ± 0.099 | 0.739 ± 0.099 | 0.475 ± 0.179 |
| ContrastGNN (full) | 162,481–254,257 | 0.684 ± 0.237 | 0.756 ± 0.252 | 0.775 ± 0.246 | 0.696 ± 0.238 |

*Table 11. Size transfer, accuracy metrics (15,044 test scenarios, 6,058 fault locations).*

| Model | BBE (hops) | BBE (norm.) | WBE (hops) | WBE (norm.) | Cov@1 | Cov@2 | Cov@3 | Cov@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 29.59 ± 15.35 | 0.173 ± 0.090 | 33.86 ± 11.70 | 0.198 ± 0.068 | 0.438 ± 0.304 | 0.444 ± 0.301 | 0.445 ± 0.302 | 0.450 ± 0.302 |
| SweepGnn v1 | 28.69 ± 11.60 | 0.168 ± 0.068 | 31.33 ± 10.29 | 0.183 ± 0.060 | 0.490 ± 0.176 | 0.498 ± 0.177 | 0.499 ± 0.177 | 0.504 ± 0.175 |
| ContrastGNN (full) | 18.02 ± 18.38 | 0.105 ± 0.107 | 18.72 ± 17.99 | 0.109 ± 0.105 | 0.684 ± 0.237 | 0.692 ± 0.238 | 0.692 ± 0.238 | 0.696 ± 0.237 |

*Table 12. Size transfer, distance metrics and coverage.*

ContrastGNN is ahead on every metric (Top-1 0.684 against 0.437 for the GGNN control and 0.488 for SweepGnn) and in all three seed pairs (Table 10), but the **variance is very large for every model** (ContrastGNN seeds 0.412, 0.793, 0.847; GGNN 0.093, 0.551, 0.666). Three seeds are not enough to rank the models reliably here; the honest reading is "ahead in each seed, with wide uncertainty". The number of graph layers selected also varied (K = 2, 2, 4; Table 5).

### 6.5 Fault-type transfer and the published GGNN (rows 6–9)

Rows 6–9 train on one fault type and test on another, on EPRI ckt24. A controlled GGNN was **not** run for them, so the only comparison available is with the numbers published by Chen et al. [1] (row 3 and row 4 were also run as controls above). Published numbers come from the authors' own training setup and are **not like-for-like** with ours.

| Row | Transfer | Params | Top-1 | Top-3 | Top-5 | F1 (weighted) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 6 | SLG to LLG | 116,593–254,257 | 0.676 ± 0.056 | 0.784 ± 0.036 | 0.826 ± 0.024 | 0.697 ± 0.039 |
| 7 | LL to LLG | 208,369 | 0.416 ± 0.114 | 0.592 ± 0.096 | 0.643 ± 0.081 | 0.429 ± 0.133 |
| 8 | LLL to LLG | 162,481 | 0.456 ± 0.047 | 0.530 ± 0.068 | 0.572 ± 0.076 | 0.542 ± 0.031 |
| 9 | LLG to LLL | 162,481–208,369 | 0.788 ± 0.039 | 0.873 ± 0.034 | 0.912 ± 0.031 | 0.758 ± 0.044 |

*Table 13. ContrastGNN on fault-type transfer, accuracy metrics (3 seeds).*

| Row | Transfer | BBE (hops) | BBE (norm.) | WBE (hops) | WBE (norm.) | Cov@1 | Cov@2 | Cov@3 | Cov@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | SLG to LLG | 13.03 ± 3.89 | 0.076 ± 0.023 | 14.33 ± 4.51 | 0.084 ± 0.026 | 0.678 ± 0.057 | 0.704 ± 0.058 | 0.704 ± 0.058 | 0.713 ± 0.057 |
| 7 | LL to LLG | 26.40 ± 8.48 | 0.154 ± 0.050 | 27.23 ± 8.27 | 0.159 ± 0.048 | 0.421 ± 0.113 | 0.455 ± 0.117 | 0.457 ± 0.117 | 0.468 ± 0.117 |
| 8 | LLL to LLG | 26.88 ± 6.00 | 0.157 ± 0.035 | 27.79 ± 4.05 | 0.162 ± 0.024 | 0.459 ± 0.047 | 0.494 ± 0.047 | 0.495 ± 0.047 | 0.504 ± 0.046 |
| 9 | LLG to LLL | 5.66 ± 1.14 | 0.033 ± 0.007 | 6.75 ± 2.23 | 0.039 ± 0.013 | 0.790 ± 0.037 | 0.824 ± 0.030 | 0.824 ± 0.030 | 0.837 ± 0.030 |

*Table 14. ContrastGNN on fault-type transfer, distance metrics and coverage.*

| Chen Table 2 row | Model | Top-1 | Top-3 | Top-5 | F1 (weighted) | BBE (norm.) | WBE (norm.) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3  unseen feeder | published GGNN | 0.440 ± 0.053 | 0.576 ± 0.034 | 0.621 ± 0.023 | 0.494 ± 0.001 | 0.170 ± 0.020 | 0.190 ± 0.020 |
|  | ContrastGNN (ours) | 0.932 ± 0.015 | 0.995 ± 0.004 | 0.995 ± 0.004 | 0.924 ± 0.015 | 0.023 ± 0.009 | 0.029 ± 0.006 |
| 4  size transfer | published GGNN | 0.458 ± 0.041 | 0.558 ± 0.035 | 0.607 ± 0.020 | 0.534 ± 0.021 | 0.130 ± 0.010 | 0.170 ± 0.020 |
|  | ContrastGNN (ours) | 0.684 ± 0.237 | 0.756 ± 0.252 | 0.775 ± 0.246 | 0.696 ± 0.238 | 0.105 ± 0.107 | 0.109 ± 0.105 |
| 5  size transfer, GGNN + normalised features | published GGNN | 0.572 ± 0.025 | 0.637 ± 0.021 | 0.660 ± 0.016 | 0.661 ± 0.028 | 0.140 ± 0.020 | 0.190 ± 0.020 |
|  | ContrastGNN (ours) | not run | not run | not run | not run | not run | not run |
| 6  SLG → LLG | published GGNN | 0.405 ± 0.054 | 0.486 ± 0.037 | 0.553 ± 0.030 | 0.439 ± 0.024 | 0.180 ± 0.020 | 0.210 ± 0.030 |
|  | ContrastGNN (ours) | 0.676 ± 0.056 | 0.784 ± 0.036 | 0.826 ± 0.024 | 0.697 ± 0.039 | 0.076 ± 0.023 | 0.084 ± 0.026 |
| 7  LL → LLG | published GGNN | 0.628 ± 0.043 | 0.739 ± 0.033 | 0.818 ± 0.012 | 0.628 ± 0.026 | 0.160 ± 0.010 | 0.180 ± 0.020 |
|  | ContrastGNN (ours) | 0.416 ± 0.114 | 0.592 ± 0.096 | 0.643 ± 0.081 | 0.429 ± 0.133 | 0.154 ± 0.050 | 0.159 ± 0.048 |
| 8  LLL → LLG | published GGNN | 0.393 ± 0.040 | 0.683 ± 0.025 | 0.799 ± 0.015 | 0.423 ± 0.046 | 0.190 ± 0.020 | 0.220 ± 0.020 |
|  | ContrastGNN (ours) | 0.456 ± 0.047 | 0.530 ± 0.068 | 0.572 ± 0.076 | 0.542 ± 0.031 | 0.157 ± 0.035 | 0.162 ± 0.024 |
| 9  LLG → LLL | published GGNN | 0.561 ± 0.030 | 0.651 ± 0.022 | 0.684 ± 0.017 | 0.514 ± 0.038 | 0.160 ± 0.020 | 0.190 ± 0.020 |
|  | ContrastGNN (ours) | 0.788 ± 0.039 | 0.873 ± 0.034 | 0.912 ± 0.031 | 0.758 ± 0.044 | 0.033 ± 0.007 | 0.039 ± 0.013 |

*Table 15. ContrastGNN against the published GGNN of Chen et al. [1] for every Table 2 row except row 2. Row 5 (published GGNN with normalised features) has no ContrastGNN run. Published values are not like-for-like.*

Against the published numbers ContrastGNN is higher on rows 3, 4, 6 and 9 and **lower on row 7**; on row 8 its Top-1 is higher (0.456 against 0.393) but its Top-3 and Top-5 are lower (0.530 against 0.683 and 0.572 against 0.799). Two things are worth noting. First, the training sets of rows 7 and 8 are small (3,126 and 1,270 scenarios, Table 2), so a larger model has little data to learn from. Second, row 5 of the paper shows that normalised input features alone lift the published GGNN from 0.458 to 0.572 on the same split as row 4, which is consistent with the view that input representation matters, but says nothing about ContrastGNN.

### 6.6 Feeders that no run has ever seen

EPRI ckt7 (1,255 nodes) and IEEE 37 (39 nodes) are in none of the Chen splits. Checkpoints trained on the row 2 or row 3 feeders are evaluated on them once, with no tuning and no selection.

| Train set | Test feeder | Model | Top-1 | Top-3 | Top-5 | F1 (weighted) | BBE (norm.) | WBE (norm.) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| row2 train set | EPRI ckt7 | ContrastGNN | 0.593 ± 0.097 | 0.671 ± 0.105 | 0.832 ± 0.035 | 0.621 ± 0.090 | 0.120 ± 0.032 | 0.133 ± 0.036 |
| row2 train set | EPRI ckt7 | GGNN | 0.398 ± 0.068 | 0.472 ± 0.064 | 0.534 ± 0.070 | 0.458 ± 0.065 | 0.185 ± 0.025 | 0.196 ± 0.012 |
| row2 train set | IEEE 37 | ContrastGNN | 0.026 ± 0.001 | 0.071 ± 0.010 | 0.117 ± 0.019 | 0.026 ± 0.001 | 0.346 ± 0.005 | 0.346 ± 0.004 |
| row2 train set | IEEE 37 | GGNN | 0.053 ± 0.007 | 0.091 ± 0.014 | 0.128 ± 0.011 | 0.029 ± 0.016 | 0.369 ± 0.061 | 0.376 ± 0.055 |
| row2 train set | IEEE 37 (lltypes) | ContrastGNN | 0.028 ± 0.003 | 0.070 ± 0.009 | 0.120 ± 0.028 | 0.028 ± 0.003 | 0.346 ± 0.006 | 0.346 ± 0.005 |
| row2 train set | IEEE 37 (lltypes) | GGNN | 0.054 ± 0.011 | 0.091 ± 0.016 | 0.132 ± 0.022 | 0.024 ± 0.010 | 0.363 ± 0.045 | 0.360 ± 0.034 |
| row3 train set | EPRI ckt7 | ContrastGNN | 0.655 ± 0.178 | 0.836 ± 0.029 | 0.873 ± 0.016 | 0.656 ± 0.169 | 0.144 ± 0.126 | 0.144 ± 0.126 |
| row3 train set | EPRI ckt7 | GGNN | 0.423 ± 0.273 | 0.512 ± 0.212 | 0.591 ± 0.164 | 0.463 ± 0.264 | 0.175 ± 0.093 | 0.180 ± 0.088 |
| row3 train set | IEEE 37 | ContrastGNN | 0.026 ± 0.001 | 0.052 ± 0.012 | 0.102 ± 0.011 | 0.021 ± 0.008 | 0.344 ± 0.004 | 0.345 ± 0.005 |
| row3 train set | IEEE 37 | GGNN | 0.039 ± 0.006 | 0.080 ± 0.005 | 0.119 ± 0.005 | 0.022 ± 0.009 | 0.376 ± 0.031 | 0.379 ± 0.032 |
| row3 train set | IEEE 37 (lltypes) | ContrastGNN | 0.026 ± 0.000 | 0.056 ± 0.016 | 0.115 ± 0.017 | 0.023 ± 0.005 | 0.343 ± 0.003 | 0.344 ± 0.004 |
| row3 train set | IEEE 37 (lltypes) | GGNN | 0.038 ± 0.006 | 0.081 ± 0.008 | 0.121 ± 0.011 | 0.021 ± 0.011 | 0.344 ± 0.011 | 0.352 ± 0.016 |

*Table 16. Zero-shot results on feeders no run has seen (EPRI ckt7: 4,904 scenarios, 1,255 locations; IEEE 37: 1,170 scenarios, 39 locations). "lltypes" is the same IEEE 37 SLG scenarios scored with the node-type codes read from the LL fault files instead (ten of 39 codes differ between the two files); it checks whether the type permutation found in the audit explains the result.*

| Train set | Test feeder | ContrastGNN − GGNN, Top-1 | 95% CI (location bootstrap) | Chance (uniform) |
| :--- | :--- | ---: | ---: | ---: |
| row2 train set | EPRI ckt7 | +0.169 | [+0.154, +0.183] | 0.0008 |
| row2 train set | IEEE 37 | -0.027 | [-0.060, -0.004] | 0.0256 |
| row2 train set | IEEE 37 (lltypes) | -0.026 | [-0.066, +0.001] | 0.0256 |
| row3 train set | EPRI ckt7 | +0.311 | [+0.291, +0.333] | 0.0008 |
| row3 train set | IEEE 37 | -0.012 | [-0.032, -0.001] | 0.0256 |
| row3 train set | IEEE 37 (lltypes) | -0.012 | [-0.032, -0.001] | 0.0256 |

*Table 17. Paired Top-1 difference. The statistic is the mean over fault locations of (ContrastGNN − GGNN), each location counted once and averaged over its scenarios and seeds, with a 95 % interval from resampling locations. It is therefore not the same as the difference of the means in Table 16, which weights every scenario equally (for EPRI ckt7, row 3: +0.232 by scenario, +0.311 by location). The interval ignores seed-to-seed variation, which is large here.*

![Figure 12. Top-1 on feeders no run has seen. Dots are seeds; the dashed line is the chance level of picking a node at random. Source: `c07_clean_feeders`.](figures/c07_clean_feeders.png)

On **EPRI ckt7**, ContrastGNN is far above chance (822 times chance of 0.0008 in the row 3 setting) and above the GGNN in every seed pair and in both settings (Top-1 0.593 against 0.398 with four training feeders, 0.655 against 0.423 with five). Seed variance is large for both models (ContrastGNN 0.46–0.82, GGNN 0.19–0.72 in the row 3 setting). On **IEEE 37**, both models are at chance (0.026 against 0.0256 for ContrastGNN; 0.04–0.05 for the GGNN, which is slightly higher in point value and also within a few points of chance). Nothing positive can be claimed there. The audit found that ten of 39 IEEE 37 type codes change between the SLG and the LL files, so the same scenarios were also scored with the type codes read from the LL files ("lltypes" in Table 16). The result is the same chance-level accuracy (0.026 ± 0.000 to 0.003 for ContrastGNN), so the permuted type codes are **not by themselves the explanation**. The cause of the IEEE 37 failure has not been identified.

### 6.7 Ablation: what carries the result?

The ablation separates three layers of the model: the GGNN control, the per-node encoder without any graph ("no edges": Blocks A and B, 43 features, no relational layers, no depth encoding, 69,553 parameters), and the full model.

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

*Table 18. Top-1 as the model is built up from the GGNN control. "Node-encoder step" is the gain from the GGNN to the no-edge model; "graph step" is the further gain from the no-edge model to the full model.*

Reading Table 18 and Figure 10:

- **The node encoder carries most of the gain** (+0.35 and +0.28 Top-1). The no-edge model has no message passing at all and already doubles the GGNN's accuracy. In this protocol, on these two settings, what a node knows about itself *relative to the scenario* matters more than what its neighbours tell it.
- **The graph still adds a substantial amount** (+0.15 and +0.25), and takes Top-3 and Top-5 from 0.97/0.98 and 0.93/0.96 to 0.995 (Tables 6–9). Both the weighted error and the coverage improve with the full model.
- **What the table does not show.** The node-encoder step bundles several changes together (the 43 relative features, the periodic embedding, type-conditioned FiLM, extra capacity: 69,553 against 9,761 parameters). It cannot say which one matters. No run uses raw features in the ContrastGNN architecture, and no run gives the 43 features to the GGNN. The graph step bundles edge-conditioned attention, the whole-scenario summary and the depth encoding. These are open experiments (Section 8).

### 6.8 Controls that must fail

![Figure 13. Top-1 on DISCOp21 for the full model, a model that never sees the eight electrical channels, and a model trained on shuffled labels. Dots are seeds; the dashed line is the 5 % limit set before the runs. Source: `c06_negative_controls`.](figures/c06_negative_controls.png)

With **labels shuffled**, Top-1 is 0.048 ± 0.028 (four feeders) and 0.039 ± 0.005 (five feeders); with **structure only** (electrical channels zeroed), 0.022 and 0.020. DISCOp21 has 75 fault locations, so one location is worth 0.7–2.2 % of Top-1: in the row 2 setting two of three shuffled seeds were just above the 5 % limit set beforehand (maximum 0.068), which is coarse resolution rather than a leak, as the same control stays at 0.035–0.045 in the row 3 setting. The full model is more than 18 times above both controls. These controls were run for ContrastGNN only.

### 6.9 Anatomy of the errors

| Row | Locations | Always right | Mixed | Never right | Wrong share | Median hops when wrong | Wrong within 2 hops | Wrong, same node type | Mean hop error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2  DISCOp21 (four feeders) | 75 | 54 | 18 | 3 | 0.094 | 9.0 | 0.000 | 0.000 | 0.76 |
| 3  DISCOp21 (five feeders) | 75 | 59 | 12 | 4 | 0.068 | 7.5 | 0.018 | 0.000 | 0.47 |
| 4  EPRI ckt24 size transfer | 6,058 | 1,889 | 4,027 | 142 | 0.316 | 60.0 | 0.026 | 0.579 | 18.02 |
| 6  SLG → LLG | 748 | 167 | 547 | 34 | 0.324 | 40.0 | 0.086 | 0.508 | 13.03 |
| 7  LL → LLG | 748 | 75 | 537 | 136 | 0.584 | 46.0 | 0.068 | 0.322 | 26.40 |
| 8  LLL → LLG | 748 | 17 | 617 | 114 | 0.544 | 47.0 | 0.070 | 0.452 | 26.88 |
| 9  LLG → LLL | 716 | 506 | 113 | 97 | 0.212 | 29.0 | 0.173 | 0.511 | 5.66 |

*Table 19. Error structure of ContrastGNN per Table 2 row (all seeds pooled; `error_analysis.json`). "Always / mixed / never right" count fault locations over all scenarios and seeds. "Wrong, same node type" is the share of wrong answers whose node has the same type as the true node.*

![Figure 14. Share of faults answered within *h* hops of the true node, per row. Source: `c02_hop_error_cdf`.](figures/c02_hop_error_cdf.png)

![Figure 15. Top-1 by the type of the true fault node. Source: `c03_top1_by_node_type`.](figures/c03_top1_by_node_type.png)

![Figure 16. Systematic or random errors? Fault locations that are always, sometimes or never answered correctly. Source: `c04_location_consistency`.](figures/c04_location_consistency.png)

- **On DISCOp21 the errors are few but far.** 6.8–9.4 % of the answers are wrong, none of the wrong answers names a node of the same type as the truth (0.000 in both settings), the median wrong answer is 7.5–9 hops away on a feeder of diameter 20, and at most 1.8 % of the wrong answers are within two hops. Of the 75 locations, 54–59 are always right, 3–4 never, and 12–18 sometimes.
- **On the large feeder the errors are far indeed.** On EPRI ckt24, 31.6 % of the answers are wrong, the median error is **60 hops** on a feeder of diameter 171, and only 2.6 % of the wrong answers are within two hops. A small normalised WBE there (0.109) therefore does *not* mean near misses; it reflects the large denominator.
- **Buses are the hardest equipment** (Figure 15): on DISCOp21 Top-1 is 0.71–0.73 for buses against 0.89–0.96 for loads and transformers; on EPRI ckt24 0.41 against 0.74 and 0.72; on LL → LLG 0.18 against 0.49 and 0.61. One plausible reason is that a bus sits electrically between components and carries less distinctive readings than the component behind it, but this has not been tested.
- **Row 7 and row 8 have many locations that are never answered correctly** (136 and 114 of 748), which points to systematic confusion, not noise.

### 6.10 Leakage and sanity checks

| Check | Rule (set before the runs) | Result | Verdict |
|---|---|---|---|
| C1 label shuffle | each seed's Top-1 <= 5% | row 3: max 0.045 (0/3 seeds above 5%); row 2: max 0.068 (2/3 seeds above 5%) | limit exceeded (explained: a lucky location is worth 0.7 to 2.2%) |
| C2 structure only | report only | row 3: 0.020 vs full 0.932; row 2: 0.022 vs full 0.906 | reported |
| C3 node-order invariance | same argmax, relative logit gap < 1e-4 | 18 checkpoint x feeder combinations, worst gap 2.4e-05, argmax identical | pass |
| C4 exact duplicates | 0 with training feeders | {'fresh_ckt7': 0, 'fresh_ieee37': 0} | pass |
| C5 EPRIckt7 | Top-1 >= 10x chance, CI lower bound above chance | 0.655 = 822x chance (chance 0.0008, CI lower 0.636) | pass |
| C5 IEEE37 | Top-1 >= 10x chance, CI lower bound above chance | 0.026 = 1x chance (chance 0.0256, CI lower 0.000) | fail |

*Table 20. Checks defined before the runs (`leakage_checks.md`). C1: labels shuffled; C2: structure only; C3: the answer does not change when the order of the nodes is permuted; C4: no exact duplicates between a test feeder and the training feeders; C5: the zero-shot result must be at least ten times chance with a confidence interval above chance.*

Three checks pass outright (C3, C4 and C5 on EPRI ckt7), C2 is reported only, C1 is exceeded in row 2 for the reason given in Section 6.8, and **C5 fails on IEEE 37**, as already shown. C3 (node-order invariance) holds on all 18 checkpoint-by-feeder combinations, worst relative logit gap 2.4 × 10⁻⁵: the relative features do not depend on how the nodes happen to be numbered.

---

## 7 Discussion

### 7.1 What the evidence says about *why* ContrastGNN works

The design of Section 4 rests on one idea and several supporting choices. The evidence for each differs, and Table 21 keeps them apart.

**Relative evidence beats absolute evidence (supported indirectly).** The per-node encoder alone, with no message passing, doubles the GGNN's Top-1 (Table 18). Section 4.1 showed why absolute readings are a weak signal (the true node changes only 1.07–2.24 times as much as far nodes), and the published GGNN gains 0.114 Top-1 from normalised input features alone (rows 4 and 5 of Chen et al.). These three facts agree; none of them is a clean test, because the no-edge model differs from the GGNN in capacity, embedding and type conditioning as well as in the features.

**The graph adds information beyond the node itself (supported by ablation).** Adding the relational layers, the depth encoding and the scenario summary lifts Top-1 by 0.15 and 0.25 and Top-3/5 to 0.995 (Table 18). That the graph helps once the node is well described, and helps little to build the description, is consistent with the division of labour proposed in G2.

**Why message-schedule changes did not help (consistent, not proven).** SweepGnn changed *how far and in what order* information travels and did not move Top-1 (0.37–0.39 against 0.40). The ablation shows that changing *what* each node knows moves it by 0.28–0.35. This is the argument for ContrastGNN's focus on inputs, but the two experiments differ in more than one respect, so it remains an argument.

### 7.2 Where it fails, and what that suggests

- **Far answers.** When ContrastGNN is wrong it is usually very wrong (median 7.5–9 hops on DISCOp21, 60 hops on EPRI ckt24; Table 19). The model ranks nodes by a scenario-wide comparison; once the true node is not at the top, nothing in the design pulls the answer towards the true neighbourhood. Models that add a coarse, section-level stage (Section 8) target exactly this.
- **Size and fault-type transfer are high-variance** (rows 4, 6–9). Rows 7 and 8 are trained on 3,126 and 1,270 scenarios; a model with 160 k parameters is data-starved there.
- **IEEE 37.** Both models are at chance, also when the scenarios are scored with the alternative type codes (Table 16), so the type-code permutation found in the audit does not explain it on its own. Candidates that have not been tested are the very small feeder (39 nodes and 39 locations, so a node-wise comparison has little to separate) and its distance from the training feeders.
- **Buses.** Bus faults are the least well localised (Figure 15). They also make up a small share of the labels overall (63.4 % of labels are non-bus), so the aggregate numbers hide it.

### 7.3 Threats to validity

1. **Three seeds** and a test set of 75 fault locations on DISCOp21 (one location is 0.7–2.2 % of Top-1). The paired comparison (Table 10) and the location bootstrap (Table 17) help, but a ranking among close models would need more seeds.
2. **Capacity and search are confounded with the architecture.** ContrastGNN has 12–21 times the parameters of the GGNN, a grid over a different dimension (*K* against *T*), a larger hidden size and dropout. A GGNN with matched parameters or a wider grid has not been run. On the other side, the GGNN of row 2 used all 20 epochs in every seed and may be under-trained (Table 5).
3. **The GGNN control is a re-implementation and a re-tuning.** It agrees with the published Top-1 (0.402–0.410 against 0.440 ± 0.053), which is reassuring, but "GGNN control" and "published GGNN" are not the same object.
4. **Published numbers (rows 4–9) are not like-for-like.** Only rows 2–3 and the size transfer have a controlled GGNN here.
5. **The number of graph layers differs between the checkpoints** (K = 1 in row 2, K = 3, 2, 3 in row 3, up to 4 in row 4), and Figure 9 shows the default K = 2.
6. **The "no-edge" ablation removes three things at once** (relational layers, depth encoding, scenario summary).
7. **Operational assumption.** The features need the readings of *all* nodes of the scenario at fault time (full observability, noiseless). Real feeders have few meters. The relative features would have to be computed over the observed nodes only, and this has not been studied.
8. **Statistical features, not physics.** Because the released channels are min-max scaled per feeder, ContrastGNN's contrasts are statistical; it makes no claim about impedance or Kirchhoff residuals.

### 7.4 Positioning against the literature

Every block of ContrastGNN is known: numeric embeddings [18], FiLM [19], GATv2 attention [15], a global node [21]. What we claim is the *combination and the input*: scenario-relative, type-aware features, with attention whose edge features are the differences of those features, for node-level fault localization on unseen feeders. Whether that combination is better than the published heterogeneous [6] or hierarchical [7] designs cannot be said from this report, because those designs were not run on this benchmark (and [7] relies on line impedance that the benchmark does not contain).

| # | Statement | Evidence | Status |
|:---|:---|:---|:---|
| 1 | ContrastGNN is more accurate than the GGNN control, same protocol, on DISCOp21 and EPRI ckt24 | 9 of 9 paired seeds, Tables 6–12 | **Supported** (three seeds; capacity and search confounds) |
| 2 | The graph layers add accuracy beyond the node encoder | Table 18: +0.15, +0.25 | **Supported by ablation** (the no-edge model also lacks depth encoding and scenario summary) |
| 3 | Scenario-relative features are the main reason for the gain | not isolated | *Hypothesis* |
| 4 | Type conditioning (FiLM, within-type z, embedding) matters | not ablated | *Hypothesis* |
| 5 | The periodic numeric embedding matters | not ablated | *Hypothesis* |
| 6 | Edge-conditioned attention beats standard attention, GCN and GraphSAGE | controls B2–B5 not run | **Not tested** |
| 7 | ContrastGNN beats the published GGNN | Table 15 | **Mixed**: higher on rows 3, 4, 6, 9; lower on row 7; mixed on row 8; not like-for-like |
| 8 | ContrastGNN solves long-range localisation on large feeders | median wrong answer 60 hops on EPRI ckt24 | **Not supported** |
| 9 | ContrastGNN generalises to any unseen feeder | EPRI ckt7 yes, IEEE 37 at chance | **Partly supported** |
| 10 | The accuracy is not an artefact of leakage | Table 20, Figure 13 | **Supported**, with the row 2 and IEEE 37 caveats |
| 11 | ContrastGNN is the best model on this benchmark | tree-ensemble baselines are deferred; classical GNN controls not run | **Not claimed**: the comparison set is incomplete |

*Table 21. Ledger of statements and the evidence behind each.*

---

## 8 Directions for improvement

Ordered by what they would teach per unit of effort. The first three need no new model code.

1. **Fine-grained ablation** (switches already exist in `ContrastGnn`: `typed`, `numeric_embedding`, `virtual_node`, `use_depth`, `graph_layers`, `mlp_blocks`). One run each tells which of Table 21 statements 4–5 and the graph step of Table 18 are real. *Question:* which of type conditioning, periodic embedding, scenario summary and depth encoding carries the graph step?
2. **Run the classical controls B2–B6** under the identical protocol, including parameter-matched variants. *Question:* is the edge-conditioned design better than a plain GATv2, SAGE or type-conditioned SAGE of the same size? This turns statement 6 from "not tested" into a result.
3. **A fairer GGNN.** More epochs, a wider *T* grid and a GGNN of 100 k parameters. *Question:* how much of the 0.5 Top-1 gap is capacity?
4. **Isolate the features from the architecture.** (a) ContrastGNN fed the 19 base features only or the raw nine channels; (b) the GGNN fed the 43 features. The first needs a small code switch, the second a changed input width. *Question:* is the relative representation the cause, as the design argues?
5. **Reduce the far answers.** A coarse section-level stage before the node-level readout (the "hop/section readout" of the project hypothesis), calibrated probabilities so that Top-*k* sets come with a coverage guarantee, and training with a hop-aware loss. *Target:* the median wrong answer of 60 hops on EPRI ckt24, and Cov@r at small r.
6. **Understand the zero-shot failure.** The type-code permutation was ruled out as a sole cause (Table 16). Next: leave-one-feeder-out runs that include IEEE 37 in training, checking whether the features (for example the within-type z-scores on a 39-node feeder) or the encoder fail, and adding small feeders to the training set.
7. **Statistics.** At least ten seeds, paired tests, and leave-one-feeder-out across all nine feeders so that DISCOp21's 75 locations are not the only unseen test.
8. **Observability and noise.** Mask nodes and add measurement noise to see how the relative features degrade; this needs data or simulations that the current release does not contain.
9. **Return to the deferred baseline family** (tree ensembles) under a protocol-matched comparison, before any statement of superiority is made (Table 21, statement 11).
10. **Beyond one fault.** The loss and metrics assume a single fault per scenario. Multi-fault cases would need a different objective (for instance a per-node binary loss).

## 9 Conclusion

ContrastGNN answers a specific weakness of the GGNN on this benchmark: its nodes never compare themselves with the rest of the scenario. Replacing raw inputs with 43 scenario-relative features, encoding them with a numeric-embedding network, and adding edge-conditioned attention and a scenario summary moves Top-1 on the unseen feeder DISCOp21 from about 0.40 to 0.91–0.93 under an identical protocol, in every seed, with Top-3 and Top-5 at 0.995 and an average best-guess error under one hop. Between half and 70 % of that gain survives without any graph layer (53 % in the row 3 setting, 70 % in the row 2 setting), and the graph adds the rest. The result is not unconditional: the model fails on one unseen feeder, its errors on large feeders are far from the truth, its transfer across fault types is uneven, and several of its design choices are hypotheses that no run has yet tested. The next step is to turn those hypotheses into ablations and the classical GNN controls into results, before drawing conclusions about superiority.

---

## References

References 1–14 come from the project's literature briefing (`papers-related/ggnn_weakness_architecture_review.md`). References 15–21 are standard sources for the building blocks of the model, added for this report; they were cited from the authors' publications as known to the writer and should be checked against the originals before this report is published.

1. Chen, Botea, Carroll and Ajwani (2026). *Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems.* Energy and AI. DOI 10.1016/j.egyai.2026.100846. Dataset: DOI 10.5281/zenodo.21622987.
2. de Freitas and Coelho (2021). *Fault localization method for power distribution systems based on gated graph neural networks.* Electrical Engineering. DOI 10.1007/s00202-021-01223-7.
3. Li, Tarlow, Brockschmidt and Zemel (2016). *Gated graph sequence neural networks.* ICLR. arXiv:1511.05493.
4. Alon and Yahav (2021). *On the bottleneck of graph neural networks and its practical implications.* ICLR. arXiv:2006.05205.
5. Chen, Hu, Zhang, Yu and He (2018). *Fault location in power distribution systems via deep graph convolutional networks.* IEEE JSAC. DOI 10.1109/JSAC.2019.2951964.
6. Chanda and Soltani (2025). *A heterogeneous graph-based multi-task learning for fault event diagnosis in smart grid.* IEEE Trans. Power Systems. DOI 10.1109/TPWRS.2024.3447533.
7. Wang et al. (2026). *DHMGAT: a dynamic and hierarchical multi-head graph attention network for fault location in distribution networks.* Energies. DOI 10.3390/en19133100.
8. Fan et al. (2024). *Fault location method of distribution network based on VGAE-GraphSAGE.* Processes. DOI 10.3390/pr12102179.
9. Yin et al. (2026). *Fault localization and identification method based on dual-stream multi-task network.* Int. J. Electrical Power and Energy Systems. DOI 10.1016/j.ijepes.2025.111411.
10. Karabulut, Manna and Develder (2025). *Generalization of graph neural network models for distribution grid fault detection.* IEEE SmartGridComm. DOI 10.1109/SmartGridComm65349.2025.11204594.
11. Ngo et al. (2025). *Deep graph neural network for fault detection and identification in distribution systems.* Electric Power Systems Research. DOI 10.1016/j.epsr.2025.111721.
12. Liang et al. (2024). *Fault location method for distribution networks based on multi-head graph attention networks.* Frontiers in Energy Research. DOI 10.3389/fenrg.2024.1395737.
13. Hamilton, Ying and Leskovec (2017). *Inductive representation learning on large graphs.* NeurIPS.
14. IEEE Std C37.114-2014. *IEEE guide for determining fault location on AC transmission and distribution lines.*
15. Brody, Alon and Yahav (2022). *How attentive are graph attention networks?* ICLR. arXiv:2105.14491.
16. Veličković et al. (2018). *Graph attention networks.* ICLR. arXiv:1710.10903.
17. Kipf and Welling (2017). *Semi-supervised classification with graph convolutional networks.* ICLR. arXiv:1609.02907.
18. Gorishniy, Rubachev and Babenko (2022). *On embeddings for numerical features in tabular deep learning.* NeurIPS. arXiv:2203.05556.
19. Perez, Strub, de Vries, Dumoulin and Courville (2018). *FiLM: visual reasoning with a general conditioning layer.* AAAI. arXiv:1709.07871.
20. Ba, Kiros and Hinton (2016). *Layer normalization.* arXiv:1607.06450.
21. Gilmer, Schoenholz, Riley, Vinyals and Dahl (2017). *Neural message passing for quantum chemistry.* ICML. arXiv:1704.01212.
22. Local audit of the released tensors: `reports/step01_02/20261027T021609Z/report.md` and `evidence/claim_assessments.json`.

---

## Appendix A The 43 node features

| # | Feature | Group |
| ---: | :--- | :--- |
| 1 | fault I magnitude | raw channel |
| 2 | fault I angle | raw channel |
| 3 | fault V magnitude | raw channel |
| 4 | fault V angle | raw channel |
| 5 | pre-fault I magnitude | raw channel |
| 6 | pre-fault I angle | raw channel |
| 7 | pre-fault V magnitude | raw channel |
| 8 | pre-fault V angle | raw channel |
| 9 | ΔI magnitude (fault − pre) | signed difference |
| 10 | ΔI angle | signed difference |
| 11 | ΔV magnitude | signed difference |
| 12 | ΔV angle | signed difference |
| 13 | abs(ΔI magnitude) | absolute difference |
| 14 | abs(ΔI angle) | absolute difference |
| 15 | abs(ΔV magnitude) | absolute difference |
| 16 | abs(ΔV angle) | absolute difference |
| 17 | log(1 + V_fault / (V_pre + 10⁻³)) | log ratio |
| 18 | log(1 + V_fault / (V_pre + 10⁻²)) | log ratio |
| 19 | log(1 + I_fault / (I_pre + 10⁻³)) | log ratio |
| 20 | abs(ΔI magnitude): rank in scenario | contrast: rank |
| 21 | abs(ΔI angle): rank in scenario | contrast: rank |
| 22 | abs(ΔV magnitude): rank in scenario | contrast: rank |
| 23 | abs(ΔV angle): rank in scenario | contrast: rank |
| 24 | voltage sag (V_pre − V_fault): rank in scenario | contrast: rank |
| 25 | log ratio V (ε = 10⁻³): rank in scenario | contrast: rank |
| 26 | log ratio V (ε = 10⁻²): rank in scenario | contrast: rank |
| 27 | fault current magnitude: rank in scenario | contrast: rank |
| 28 | abs(ΔI magnitude): ÷ largest in scenario | contrast: ÷ max |
| 29 | abs(ΔI angle): ÷ largest in scenario | contrast: ÷ max |
| 30 | abs(ΔV magnitude): ÷ largest in scenario | contrast: ÷ max |
| 31 | abs(ΔV angle): ÷ largest in scenario | contrast: ÷ max |
| 32 | voltage sag (V_pre − V_fault): ÷ largest in scenario | contrast: ÷ max |
| 33 | log ratio V (ε = 10⁻³): ÷ largest in scenario | contrast: ÷ max |
| 34 | log ratio V (ε = 10⁻²): ÷ largest in scenario | contrast: ÷ max |
| 35 | fault current magnitude: ÷ largest in scenario | contrast: ÷ max |
| 36 | abs(ΔI magnitude): z-score within node type | contrast: z-score |
| 37 | abs(ΔI angle): z-score within node type | contrast: z-score |
| 38 | abs(ΔV magnitude): z-score within node type | contrast: z-score |
| 39 | abs(ΔV angle): z-score within node type | contrast: z-score |
| 40 | voltage sag (V_pre − V_fault): z-score within node type | contrast: z-score |
| 41 | log ratio V (ε = 10⁻³): z-score within node type | contrast: z-score |
| 42 | log ratio V (ε = 10⁻²): z-score within node type | contrast: z-score |
| 43 | fault current magnitude: z-score within node type | contrast: z-score |

*Table A1. Features computed inside ContrastGNN from the nine released channels. "Fault" and "pre" denote the fault-time and pre-fault readings; the first four channels are fault-time and the next four pre-fault, as the code reads them.*

## Appendix B Hyper-parameters

| | GGNN control | ContrastGNN |
|:---|:---|:---|
| Hidden size | 32 | 64 |
| Dropout | 0 | 0.1 |
| Searched on validation | *T* ∈ {4, 8, 16, 32} | *K* ∈ {1, 2, 3, 4} |
| Fixed structure | one GRU cell, linear embed, linear score | periodic embedding (8 frequencies, 8 numbers per feature), 2 residual FiLM blocks, 4 heads, edge size 32, virtual node, depth encoding, typed |
| Parameters | 9,761 | 116,593 (K = 1) to 254,257 (K = 4) |
| Optimiser | Adam, lr 10⁻³ | Adam, lr 10⁻³ |
| Batch | 32 scenarios | 32 scenarios |
| Epochs | cap 20, patience 3 on validation loss | cap 20, patience 3 on validation loss |
| Grid | 8 epochs per cell | 8 epochs per cell |
| Validation | 20 % of the training scenarios | 20 % of the training scenarios |
| Candidate nodes in the softmax | all nodes of the feeder | all nodes of the feeder |
| Seeds | 42, 123, 456 | 42, 123, 456 |

## Appendix C Results seed by seed

#### Row 2 setting (DISCOp21, four training feeders)

| Model | Seed | Params | Epochs | Top-1 | Top-3 | Top-5 | F1 | BBE n. | WBE n. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control, same four feeders) | 42 | 9,761 | 20 | 0.419 | 0.595 | 0.657 | 0.462 | 0.298 | 0.269 |
| GGNN (control, same four feeders) | 123 | 9,761 | 20 | 0.478 | 0.582 | 0.629 | 0.528 | 0.188 | 0.255 |
| GGNN (control, same four feeders) | 456 | 9,761 | 20 | 0.332 | 0.438 | 0.505 | 0.336 | 0.224 | 0.263 |
| SweepGnn v1 | 42 | 11,061 | 20 | 0.495 | 0.591 | 0.627 | 0.559 | 0.197 | 0.218 |
| SweepGnn v1 | 123 | 11,061 | 20 | 0.403 | 0.535 | 0.593 | 0.408 | 0.290 | 0.293 |
| SweepGnn v1 | 456 | 11,061 | 20 | 0.278 | 0.462 | 0.584 | 0.276 | 0.275 | 0.277 |
| ContrastGNN without edges | 42 | 69,553 | 18 | 0.784 | 0.906 | 0.945 | 0.770 | 0.090 | 0.099 |
| ContrastGNN without edges | 123 | 69,553 | 14 | 0.819 | 0.997 | 1.000 | 0.807 | 0.076 | 0.076 |
| ContrastGNN without edges | 456 | 69,553 | 12 | 0.674 | 1.000 | 1.000 | 0.665 | 0.139 | 0.141 |
| ContrastGNN (full) | 42 | 116,593 | 11 | 0.928 | 1.000 | 1.000 | 0.921 | 0.028 | 0.032 |
| ContrastGNN (full) | 123 | 116,593 | 20 | 0.870 | 0.984 | 0.992 | 0.854 | 0.057 | 0.057 |
| ContrastGNN (full) | 456 | 116,593 | 11 | 0.919 | 1.000 | 1.000 | 0.913 | 0.028 | 0.033 |
| ContrastGNN, labels shuffled | 42 | 162,481 | 11 | 0.016 | 0.211 | 0.318 | 0.006 | 0.390 | 0.413 |
| ContrastGNN, labels shuffled | 123 | 162,481 | 9 | 0.060 | 0.081 | 0.220 | 0.012 | 0.398 | 0.414 |
| ContrastGNN, labels shuffled | 456 | 162,481 | 8 | 0.068 | 0.097 | 0.100 | 0.032 | 0.344 | 0.410 |
| ContrastGNN, structure only | 42 | 162,481 | 20 | 0.022 | 0.037 | 0.067 | 0.001 | 0.321 | 0.409 |
| ContrastGNN, structure only | 123 | 162,481 | 9 | 0.022 | 0.052 | 0.075 | 0.001 | 0.321 | 0.408 |
| ContrastGNN, structure only | 456 | 162,481 | 6 | 0.022 | 0.067 | 0.082 | 0.001 | 0.405 | 0.409 |

#### Row 3 setting (DISCOp21, five training feeders)

| Model | Seed | Params | Epochs | Top-1 | Top-3 | Top-5 | F1 | BBE n. | WBE n. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 42 | 9,761 | 20 | 0.418 | 0.551 | 0.580 | 0.441 | 0.260 | 0.297 |
| GGNN (control) | 123 | 9,761 | 17 | 0.447 | 0.574 | 0.616 | 0.491 | 0.293 | 0.285 |
| GGNN (control) | 456 | 9,761 | 10 | 0.340 | 0.388 | 0.416 | 0.344 | 0.228 | 0.286 |
| SweepGnn v1 | 42 | 11,061 | 20 | 0.413 | 0.524 | 0.611 | 0.419 | 0.217 | 0.254 |
| SweepGnn v1 | 123 | 11,061 | 20 | 0.235 | 0.369 | 0.476 | 0.226 | 0.322 | 0.325 |
| SweepGnn v1 | 456 | 11,061 | 20 | 0.471 | 0.565 | 0.637 | 0.472 | 0.217 | 0.254 |
| SweepGnn v2 (direct channels) | 42 | 12,045 | 20 | 0.490 | 0.569 | 0.630 | 0.501 | 0.209 | 0.234 |
| SweepGnn v2 (direct channels) | 123 | 12,045 | 20 | 0.453 | 0.623 | 0.666 | 0.515 | 0.230 | 0.237 |
| SweepGnn v2 (direct channels) | 456 | 12,045 | 20 | 0.226 | 0.288 | 0.373 | 0.230 | 0.236 | 0.271 |
| ContrastGNN without edges | 42 | 69,553 | 11 | 0.666 | 0.895 | 0.913 | 0.654 | 0.147 | 0.142 |
| ContrastGNN without edges | 123 | 69,553 | 20 | 0.613 | 0.895 | 0.962 | 0.601 | 0.167 | 0.166 |
| ContrastGNN without edges | 456 | 69,553 | 11 | 0.775 | 0.984 | 0.993 | 0.761 | 0.093 | 0.093 |
| ContrastGNN (full) | 42 | 208,369 | 17 | 0.935 | 0.993 | 0.993 | 0.926 | 0.023 | 0.034 |
| ContrastGNN (full) | 123 | 162,481 | 20 | 0.916 | 0.993 | 0.993 | 0.909 | 0.032 | 0.031 |
| ContrastGNN (full) | 456 | 208,369 | 13 | 0.946 | 1.000 | 1.000 | 0.938 | 0.015 | 0.022 |
| ContrastGNN, labels shuffled | 42 | 162,481 | 9 | 0.036 | 0.052 | 0.066 | 0.008 | 0.373 | 0.412 |
| ContrastGNN, labels shuffled | 123 | 162,481 | 8 | 0.037 | 0.082 | 0.116 | 0.018 | 0.314 | 0.409 |
| ContrastGNN, labels shuffled | 456 | 162,481 | 4 | 0.045 | 0.077 | 0.096 | 0.015 | 0.317 | 0.410 |
| ContrastGNN, structure only | 42 | 162,481 | 11 | 0.022 | 0.067 | 0.090 | 0.001 | 0.321 | 0.408 |
| ContrastGNN, structure only | 123 | 162,481 | 12 | 0.015 | 0.052 | 0.090 | 0.000 | 0.544 | 0.411 |
| ContrastGNN, structure only | 456 | 162,481 | 18 | 0.022 | 0.067 | 0.082 | 0.001 | 0.321 | 0.409 |

#### Size transfer (EPRI ckt24)

| Model | Seed | Params | Epochs | Top-1 | Top-3 | Top-5 | F1 | BBE n. | WBE n. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN (control) | 42 | 9,761 | 20 | 0.093 | 0.177 | 0.318 | 0.090 | 0.274 | 0.277 |
| GGNN (control) | 123 | 9,761 | 17 | 0.551 | 0.779 | 0.793 | 0.532 | 0.142 | 0.159 |
| GGNN (control) | 456 | 9,761 | 20 | 0.666 | 0.786 | 0.819 | 0.669 | 0.103 | 0.158 |
| SweepGnn v1 | 42 | 11,061 | 20 | 0.526 | 0.620 | 0.632 | 0.503 | 0.151 | 0.185 |
| SweepGnn v1 | 123 | 11,061 | 20 | 0.298 | 0.694 | 0.757 | 0.284 | 0.242 | 0.243 |
| SweepGnn v1 | 456 | 11,061 | 14 | 0.641 | 0.816 | 0.828 | 0.638 | 0.110 | 0.122 |
| ContrastGNN (full) | 42 | 162,481 | 11 | 0.412 | 0.465 | 0.491 | 0.422 | 0.229 | 0.230 |
| ContrastGNN (full) | 123 | 162,481 | 14 | 0.793 | 0.900 | 0.917 | 0.807 | 0.053 | 0.062 |
| ContrastGNN (full) | 456 | 254,257 | 12 | 0.847 | 0.903 | 0.917 | 0.858 | 0.034 | 0.036 |

## Appendix D Reproducibility: where every number comes from

| Item | File |
|:---|:---|
| ContrastGNN, row 2 | `reports/step04_train/20261104T094817Z/contrast_gnn_4feeders/` |
| ContrastGNN, row 3 | `reports/step04_train/20261104T094817Z/contrast_gnn/` |
| ContrastGNN, size transfer and rows 6–9 | `reports/step04_train/20261105T222510Z/contrast_gnn_{size,row6,row7,row8,row9}/` |
| ContrastGNN without edges | `reports/step04_train/20261105T205708Z/contrast_gnn_noedge{,_4feeders}/` |
| Controls (labels shuffled, structure only) | `reports/step04_train/20261106T072116Z/contrast_gnn_{shuffle,structonly}{,_4feeders}/` |
| GGNN control, row 2 | `reports/step04_train/20261104T060039Z/b1_chen_ggnn_4feeders/` |
| GGNN control, row 3 and size transfer | `reports/step04_train/20261029T042653Z/b1_chen_ggnn{,_size}/` |
| SweepGnn v1, v2, size | `reports/step04_train/20261104T060039Z/sweep_gnn_4feeders/`, `20261103T050112Z/sweep_gnn{,_size}/`, `20261103T181701Z/sweep_gnn_direct/` |
| Zero-shot feeders | `reports/fresh_feeders/20261106T072742Z/` (`fresh_feeder_checks.json`, per-seed `metrics.csv`) |
| Published numbers, error analysis, leakage checks | `reports/contrast_table2/20261106T175056Z/` (`table2_contrastgnn.md`, `error_analysis.json`, `leakage_checks.md`) |
| Signal contrast (Table 3a) | `reports/step04_train/20261103T230427Z/tables/signal_contrast.csv` |
| Model code | `models/proposed/contrast_gnn.py`, `models/baselines/ggnn.py`, `models/proposed/sweep_gnn.py`, `models/baselines/{gcn,gat,sage,type_gnn,hierarchical_gat}.py` |
| Architecture figure | `eval/arch_diagram.py` (`contrast_gnn_spec`); `python scripts/run_figures.py --groups model` |

Every table in Sections 5–6 and Appendix C was generated by a script that reads the `metrics.csv`, `coverage_at_r.csv`, `summary.json`, `error_analysis.json` and `fresh_feeder_checks.json` files above; the script is not part of the repository. The runs themselves were produced earlier with `python scripts/run_train.py --experiment configs/experiments/<name>.yaml --include-disabled`, `python scripts/run_contrast_report.py` and `python scripts/run_fresh_feeder_eval.py`; **none of them was re-run for this report.**
