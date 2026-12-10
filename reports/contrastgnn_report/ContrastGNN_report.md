---
title: "Finding the faulted spot in a power-distribution network: how far hand-written rules go, and what a learned model adds"
---

# Finding the faulted spot in a power-distribution network: how far hand-written rules go, and what a learned model adds

*Weekly report · November 2026. Written from existing simulations and model runs; no model was trained for it.*

## Abstract

When a short circuit cuts power on a distribution network, operators must know which piece of equipment failed before they can restore the healthy parts. We ask whether a hand-written rule can find it, or whether a model trained on simulated faults is needed, and we test both on networks that were not used for training. "Top-1" below is the share of faults for which the single best guess is exactly the faulty equipment. Twenty-three hand-written rules, chosen on the training networks and then frozen, reach Top-1 0.664 on DISCO p21 and 0.682 on EPRI ckt24, but only 0.276 on EPRI ckt7 and about chance on IEEE 37, and the best rule changes from network to network. ContrastGNN is a neural network that is given hand-computed comparisons of each piece of equipment with its peers within the same fault, and learns to use them together with the shape of the network. It reaches 0.906 to 0.932 on DISCO p21 and 0.593 to 0.655 on EPRI ckt7, matches the rule on EPRI ckt24, and is also near chance on IEEE 37. A standard graph model, the gated graph neural network (GGNN), which sees only raw readings, scores below the rule on DISCO p21 and EPRI ckt24. The evidence is modest: three training repetitions, simulated data only, a gain on one network whose family also appears in training and a noisier gain on another, a tie on a third, and no comparison yet with other learned models.

| Question | What we expected | What we found |
|:---|:---|:---|
| **Q1.** Can one hand-written rule find the fault on a new network? | It works on some networks and not on others | The best fixed rule has Top-1 0.664 (DISCO p21), 0.682 (EPRI ckt24), 0.276 (EPRI ckt7) and 0.038 (IEEE 37); on the five training networks it ranges from 0.109 to 0.724 |
| **Q2.** Is the faulty equipment the one whose readings change most? | No; what matters is how it compares with its peers | On DISCO p21, the rule "largest voltage change" alone finds 1.4 % of the faults; the rule that compares with peers alone finds 52 % ("alone" = right while the other rule is wrong) |
| **Q3.** Does a model built on peer comparisons do better on new networks? | Yes, where rules fail to carry over | Ahead of the fixed rule by +0.24 and +0.27 on DISCO p21 and +0.32 and +0.38 on EPRI ckt7 (against the best rule picked after the fact: +0.24 and +0.27 and +0.08 and +0.14); level on EPRI ckt24; all near chance on IEEE 37 |
| **Q4.** Does sharing information along the network's lines help? | Yes | Without it the model reaches 0.759 and 0.685 on DISCO p21; with it, 0.906 and 0.932 |

*Table 1. Questions, expectations and findings. "Top-1" is the share of faults for which the model's single best guess is exactly the faulted equipment. Details are in Sections 3 to 5.*

---

## 1 Problem

### 1.1 Value

After a short circuit on a power-distribution network, protection devices cut the power. Crews and remote switching can restore the healthy sections only once they know where the fault is. The smaller the area to search, the shorter the outage. A locator that works on a network it has never seen can be used by an operator without collecting new data first.

### 1.2 Difficulty

- **The network is a large tree.** It branches out from a substation, and in the networks used here the longest chain between two pieces of equipment (the *diameter*) ranges from 15 to 177 hops (Table 3).
- **The fault can be at any kind of equipment**, not only at the connection points (buses): loads, transformers and fuses count too.
- **New networks look different.** A locator is useful only if it works on a network that was not part of its training.

### 1.3 Single fault

Every simulated fault in the data set is **the only fault** in its scenario, and its label is one piece of equipment. We keep this scope for three reasons. First, restoring service starts at the first fault: isolating that section lets the rest be re-energised, and a second fault would be a new event (an operational argument, not a measurement). Second, the single-fault setting does not mean a single guess: the output is a **ranked list**, so a short list (the best three or five) and the distance between guess and truth are also measured. Third, several simultaneous faults would need a different way to train and score, and nothing here claims they are handled. We have no source on how often they occur, so one fault at a time is an assumption.

![Figure 1. The task on a made-up network of 12 pieces of equipment. The model gives every piece a score; the highest score is its answer. A hop is one step along a line. Top-1 is the share of faults whose best guess is exactly right; Top-3 and Top-5 allow the right answer to be among the best three or five. The best-guess error (BBE) is the number of hops between the guess and the truth (here 2); the weighted error (WBE) averages that distance over all pieces, weighted by the model's scores.](figures/f00_glossary.png)

**Terms used below.** A *network* (or *feeder*) is one distribution network, and a *node* is one piece of equipment on it. A *scenario* is one simulated fault, with the voltage and current measured at every node before the fault and during it. A *seed* is one repetition of training from a different random start; every model result is the mean over three seeds, and a *seed pair* compares two models trained with the same seed. *Parameters* are the adjustable numbers a model learns. A *rule* is a hand-written scoring formula with nothing learned.

**Metrics.** Top-1, Top-3 and Top-5 are the shares of faults whose true equipment is the best-scored node, or among the best three or five. The best-guess error (BBE) is the mean number of hops between the best guess and the truth over **all** faults (zero when the guess is right). Cov@r is the share of faults whose best guess is within r hops of the truth; it can be lower than Top-5, which only asks for the truth to be among five guesses. F1 is the weighted F1 score of the best guesses, counting each piece of equipment as a class.

---

## 2 Earlier work

### 2.1 AI models

Researchers have used learned models to locate faults for several years. Table 2 lists examples. Almost all train and test on **one** network, so a high score there says little about a network the model has not seen.

| Work | Kind of model | Network(s) | Tested on a network not used for training? |
|:---|:---|:---|:---|
| de Freitas and Coelho 2021 [2] | gated graph network (GGNN) | one small network | no |
| Chen et al. 2018 [5]; Hu et al. 2023 [6]; Wang et al. 2024 [7] | graph convolution, graph models on waveforms, attention | IEEE 123, 33, 37 | no (changes inside one network only) |
| Chanda and Soltani 2024 [8] | heterogeneous graph network, several tasks | IEEE 123 | no |
| Li and Deka 2021 [9] | physics-preserving graph network | IEEE 123 | adaptation to IEEE 37 reported |
| Petridis et al. 2025 [10] | neural network with transfer learning | IEEE 13, 34, 37, 123 | fine-tuned on each, not tested without retraining |
| Thomas et al. 2023 [12]; Yang et al. 2026 [13] | CNN and Transformer on waveforms | one network each | no |
| Okumus et al. 2020 [14]; Chandrasiri et al. 2026 [15] | random forest, SVM, CNN | one network each | no |
| Chen et al. 2026 [1] | random forest and a reduced GGNN | nine networks | **yes** |

*Table 2. Earlier learned models for fault location, from a literature search of November 2026 (a sample, not a complete survey). Reported scores are not comparable across papers: networks, splits and metrics differ.*

### 2.2 Benchmark

Chen et al. [1] published the first data set large enough to test transfer: **81,646 simulated faults on nine networks** from three families (IEEE, EPRI, DISCO), with four kinds of short circuit, one labelled piece of equipment per fault, and voltage and current readings at every node before and during the fault. It tests an unseen network, a much larger network, and an unseen kind of fault. We use single-phase-to-ground faults (one conductor shorted to ground). Two training sets are used: the **four-network set** (IEEE 123, IEEE 34, EPRI ckt5, DISCO p23) and the **five-network set**, which adds IEEE LV. Four networks are unseen. DISCO p21 and EPRI ckt24 are the test networks of the benchmark; EPRI ckt7 and IEEE 37 appear in no earlier setting and are scored once, with models already trained on one of the two training sets.

| Network | Family | Role | Nodes | Diameter (hops) | Simulated faults |
| :--- | :--- | :--- | ---: | ---: | ---: |
| IEEE 123 | IEEE | training, both sets | 132 | 31 | 1,112 |
| IEEE 34 | IEEE | training, both sets | 56 | 31 | 1,380 |
| EPRI ckt5 | EPRI | training, both sets | 2,998 | 177 | 13,748 |
| DISCO p23 | DISCO | training, both sets | 476 | 82 | 1,702 |
| IEEE LV | IEEE | training, five-network set only | 907 | 165 | 5,442 |
| DISCO p21 | DISCO | unseen (test) | 75 | 20 | 1,340 |
| EPRI ckt24 | EPRI | unseen (test, much larger) | 6,058 | 171 | 15,044 |
| EPRI ckt7 | EPRI | unseen (scored once) | 1,255 | 66 | 4,904 |
| IEEE 37 | IEEE | unseen (scored once) | 39 | 15 | 1,170 |

*Table 3. The nine networks: family, role, number of nodes, diameter (longest chain, in hops) and number of simulated single-phase-to-ground faults. EPRI ckt24 has about 80 times as many nodes as DISCO p21.*

---

## 3 Rule test

**Question (Q1).** Can a hand-written rule, with nothing learned, find the faulted equipment on a network it was not tuned on? **Expectation.** A rule will work on some networks and not on others.

### 3.1 Rules tried

We wrote the list of 23 rules before scoring any of them. Each rule gives every node a score from its readings, and the highest score is the answer:

- **Absolute (8 rules):** the node with the largest raw value of one signal: change in current size or angle, change in voltage size or angle, deepest voltage sag, largest fault current, lowest voltage, largest voltage-drop ratio.
- **Compared with peers (11 rules):** the same signals, but each node is compared with the other nodes of the same kind of equipment in the same fault, and the most unusual one wins; three of the rules add such comparisons together with equal weight.
- **Using the shape of the network (4 rules):** among the 1 % or 5 % of nodes that deviate most, the one closest to the substation, or the centre of that group (the node whose largest distance to a member of the group is smallest).

### 3.2 Selection

Rules are chosen the way a model is: using **training networks only**. For each of the two training sets we keep the rule with the best average Top-1 over its networks, freeze it, and score it once on each unseen network; both training sets pick the same rule. As an upper bound we also report, for each network, the rule that happens to be best on it after the fact.

### 3.3 Results

- **The chosen rule** (comparing voltage sag plus voltage-angle change with peers) reaches Top-1 0.664 on DISCO p21 and 0.682 on EPRI ckt24, but 0.276 on EPRI ckt7 and 0.038 on IEEE 37 (guessing: 0.026). On the five training networks the same rule ranges from 0.109 to 0.724.
- **No rule works everywhere.** Even the rule that happens to be best on each network, chosen after the fact, reaches 0.664, 0.684, 0.518 and 0.068 on the four unseen networks, and it is a different rule on most networks.
- **Peer comparison finds what the largest change misses.** On DISCO p21 the rule that compares each node with its peers alone finds 52 % of the faults, the largest-voltage-change rule alone finds 1.4 %, and both find 14 % (Figure 3).
- **A rule can point the other way on another network.** After seeing Figure 3 we added one check that is not among the 23 rules: pick the node whose voltage changes the *least*. It finds the fault in 67 % of the DISCO p21 faults and 65 % on DISCO p23, but in 1 %, 2 % and 0 % on IEEE 123, IEEE 34 and IEEE 37 (Table 4). We do not know why; it may reflect how the DISCO simulations were set up. It shows that the direction in which a comparison is useful depends on the network family, and that DISCO p21 shares a family with a training network. This check was not used to choose anything.

![Figure 2. Top-1 of every rule on every network. Left: networks used to choose the rule; right: unseen networks. The orange frame marks the rule chosen on the training networks (the same rule for both training sets). The last row is a random guess.](figures/rule_heatmap.png)

| Rule | IEEE 123 | IEEE 34 | EPRI ckt5 | DISCO p23 | IEEE LV | DISCO p21 | EPRI ckt24 | EPRI ckt7 | IEEE 37 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed rule (chosen on training networks) | 0.182 | 0.109 | 0.724 | 0.531 | 0.184 | 0.664 | 0.682 | 0.276 | 0.038 |
| Best rule after the fact | 0.287 | 0.327 | 0.724 | 0.546 | 0.439 | 0.664 | 0.684 | 0.518 | 0.068 |
| Smallest voltage change (added afterwards) | 0.011 | 0.022 | 0.000 | 0.652 | 0.408 | 0.672 | 0.043 | 0.003 | 0.000 |
| Random guess (one in the number of nodes) | 0.008 | 0.018 | 0.000 | 0.002 | 0.001 | 0.013 | 0.000 | 0.001 | 0.026 |

*Table 4. Top-1 of simple choices on every network. "Fixed rule" is the rule chosen on the training networks (sag plus angle change, compared with peers); "best rule after the fact" is the best of the 23 rules on that network, picked after seeing it; "smallest voltage change" was added afterwards; "guess" is the chance level, one in the number of nodes.*

![Figure 3. One simulated fault on DISCO p21. Top: change in voltage size at each node; the largest change (blue) is shared by about twenty nodes and misses the true fault (orange), whose own change is among the smallest. Bottom: the score of the rule that compares each node with its peers; its highest score is the true fault. In 700 of the 1,340 faults on this network only the peer-comparing rule is right (the largest-change rule is wrong), and the largest-change rule is right alone in 1.4 % of them. This scenario is typical of those cases: the true node's change ranks 75th (largest change first) among 75 nodes.](figures/example_scenario.png)

---

## 4 Models compared

### 4.1 GGNN

A graph neural network (GNN) passes information between connected nodes. The gated graph neural network (GGNN) of Chen et al. [1], from de Freitas and Coelho [2] and Li et al. [3], starts from each node's nine raw numbers (current and voltage size and angle during the fault, the same four before it, and a code for the kind of equipment), repeats a fixed number of rounds in which every node adds up what its neighbours say, and then gives each node a score. Chen et al. reduced it from about 40,000 to about 10,000 parameters; our copy has 9,761. Its weak points here: a fixed number of rounds, while the longest chain in the networks ranges from 15 to 177 hops, so news from far away may not arrive [4]; neighbours counted equally whatever their kind of equipment; and no way to compare a node with the rest of its fault. We re-ran it under the same conditions as ContrastGNN (same training and test networks, seeds, validation split, stopping rule and scoring). Top-1 on DISCO p21 is 0.410 and 0.402 (four- and five-network sets); the published value is 0.440 ± 0.053, so the re-run is slightly lower but within that spread.

### 4.2 ContrastGNN

The idea: **describe every node by how it compares with the other nodes of the same fault, then let nodes share information along the network's lines.** The comparisons are computed by fixed formulas; what the network learns is how to use them. In steps:

- **Comparison features.** 43 numbers per node: 19 from the node's own readings (raw values, changes from before the fault, ratios), plus, for each of eight quantities, three comparisons (24 numbers). The eight quantities are the change in current size, current angle, voltage size and voltage angle; the voltage sag; two voltage-drop ratios; and the fault-time current. The three comparisons are the node's rank among all nodes of the fault, its size relative to the largest, and a z-score (how many standard deviations it lies above the average of nodes of the same kind of equipment).
- **Per-node summary.** A small neural network turns those numbers into one summary vector, using the node's kind of equipment and its distance from the substation.
- **Sharing along the lines.** Several rounds in which each node weighs its neighbours' summaries (a learned weighting, called attention), the weights depending on how different the two ends of each line look, and a summary of the whole fault is added to every node.
- **Output.** One score per node; the highest is the answer.

It has 116,593 to 254,257 parameters, 12 to 26 times the GGNN (the number of rounds of sharing, 1 to 4, is chosen on validation data). A block diagram is in the longer versions of this report.

---

## 5 Evidence

All models use the same training and test networks, the same scoring, and three seeds (42, 123, 456). The rule is deterministic and has one value.

### 5.1 Main results

**Question (Q3).** Does a model built on peer comparisons do better than the rule and the GGNN on networks it has not seen? **Expectation.** Yes, where rules fail to carry over.

| Unseen network | Method | Top-1 | Top-3 | Top-5 | F1 | BBE (hops) | WBE (hops) | Cov@1 | Cov@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DISCO p21 | Fixed rule | 0.664 | 0.709 | 0.724 | 0.581 | 2.08 | n/a | 0.672 | 0.813 |
| DISCO p21 | GGNN, 4 training networks | 0.410 ± 0.074 | 0.538 | 0.597 | 0.442 | 4.73 | 5.24 | 0.446 | 0.594 |
| DISCO p21 | **ContrastGNN**, 4 training networks | 0.906 ± 0.031 | 0.995 | 0.997 | 0.896 | 0.76 | 0.81 | 0.906 | 0.936 |
| DISCO p21 | GGNN, 5 training networks | 0.402 ± 0.055 | 0.504 | 0.538 | 0.425 | 5.20 | 5.78 | 0.434 | 0.549 |
| DISCO p21 | **ContrastGNN**, 5 training networks | 0.932 ± 0.015 | 0.995 | 0.995 | 0.924 | 0.47 | 0.58 | 0.934 | 0.964 |
| EPRI ckt24 (80 times larger) | Fixed rule | 0.682 | 0.743 | 0.753 | 0.679 | 34.72 | n/a | 0.682 | 0.684 |
| EPRI ckt24 (80 times larger) | GGNN, 4 training networks | 0.437 ± 0.303 | 0.581 | 0.643 | 0.430 | 29.59 | 33.86 | 0.438 | 0.450 |
| EPRI ckt24 (80 times larger) | **ContrastGNN**, 4 training networks | 0.684 ± 0.237 | 0.756 | 0.775 | 0.696 | 18.02 | 18.72 | 0.684 | 0.696 |
| EPRI ckt7 (never used before) | Fixed rule | 0.276 | 0.332 | 0.350 | 0.262 | 24.56 | n/a | 0.283 | 0.367 |
| EPRI ckt7 (never used before) | GGNN, 4 training networks | 0.398 ± 0.068 | 0.472 | 0.534 | 0.458 | 12.19 | 12.92 | n/a | n/a |
| EPRI ckt7 (never used before) | **ContrastGNN**, 4 training networks | 0.593 ± 0.097 | 0.671 | 0.832 | 0.621 | 7.92 | 8.77 | n/a | n/a |
| EPRI ckt7 (never used before) | GGNN, 5 training networks | 0.423 ± 0.273 | 0.512 | 0.591 | 0.463 | 11.56 | 11.89 | n/a | n/a |
| EPRI ckt7 (never used before) | **ContrastGNN**, 5 training networks | 0.655 ± 0.178 | 0.836 | 0.873 | 0.656 | 9.53 | 9.51 | n/a | n/a |
| IEEE 37 (never used before) | Fixed rule | 0.038 | 0.185 | 0.268 | 0.029 | 5.85 | n/a | 0.119 | 0.446 |
| IEEE 37 (never used before) | GGNN, 4 training networks | 0.053 ± 0.007 | 0.091 | 0.128 | 0.029 | 5.54 | 5.64 | n/a | n/a |
| IEEE 37 (never used before) | **ContrastGNN**, 4 training networks | 0.026 ± 0.001 | 0.071 | 0.117 | 0.026 | 5.19 | 5.19 | n/a | n/a |
| IEEE 37 (never used before) | GGNN, 5 training networks | 0.039 ± 0.006 | 0.080 | 0.119 | 0.022 | 5.64 | 5.68 | n/a | n/a |
| IEEE 37 (never used before) | **ContrastGNN**, 5 training networks | 0.026 ± 0.001 | 0.052 | 0.102 | 0.021 | 5.16 | 5.17 | n/a | n/a |

*Table 5. Every metric on the unseen networks. Top-1 shows the mean ± standard deviation over three seeds for the models; other columns are means. BBE and WBE are the best-guess and weighted errors in hops; Cov@r is the share of faults whose best guess is within r hops of the truth. The rule gives no probabilities, so its WBE is not shown. The EPRI ckt7 and IEEE 37 runs have no coverage values (n/a).*

- **DISCO p21:** ContrastGNN has Top-1 0.906 and 0.932 (four and five training networks) against 0.664 for the rule and 0.410 and 0.402 for the GGNN, and is ahead of the GGNN in all 6 seed pairs. Its Top-3 and Top-5 are 0.995 to 0.997, and its mean best-guess error is 0.47 to 0.76 hops against 2.08 for the rule.
- **EPRI ckt24** (80 times larger): ContrastGNN 0.684 and the rule 0.682 are level, but ContrastGNN varies a lot between seeds (Top-1 of the three seeds: 0.41, 0.79, 0.85); its mean best-guess error over all faults is 18.0 hops against 34.7 for the rule.
- **EPRI ckt7:** ContrastGNN 0.593 and 0.655 (four- and five-network sets) against 0.276 for the rule and 0.398 and 0.423 for the GGNN; ahead of the GGNN in every seed pair, with large differences between seeds.
- **IEEE 37:** every method is near guessing (0.026): ContrastGNN 0.026, rule 0.038, GGNN 0.039 and 0.053. The GGNN is slightly higher than ContrastGNN in all three seeds; the reason for the poor results is not known.
- **When ContrastGNN is wrong it is often far:** counting only wrong answers (all seeds pooled), the median distance to the truth is 7.5 to 9.0 hops on DISCO p21 (diameter 20) and 60 hops on EPRI ckt24 (diameter 171).

### 5.2 Ablation

**Question (Q4).** Does sharing information along the network's lines add anything beyond describing each node by its comparisons? **Expectation.** Yes. To test it we remove the sharing part together with two small related inputs (distance from the substation, whole-fault summary). This was run on DISCO p21 only.

| Setting | Metric | GGNN | ContrastGNN, node summary only | ContrastGNN, full |
| :--- | :--- | ---: | ---: | ---: |
| DISCO p21, 4 training networks | Top-1 | 0.410 | 0.759 | **0.906** |
|  | Top-3 | 0.538 | 0.968 | **0.995** |
|  | Top-5 | 0.597 | 0.982 | **0.997** |
|  | BBE (hops) | 4.73 | 2.03 | **0.76** |
| DISCO p21, 5 training networks | Top-1 | 0.402 | 0.685 | **0.932** |
|  | Top-3 | 0.504 | 0.925 | **0.995** |
|  | Top-5 | 0.538 | 0.956 | **0.995** |
|  | BBE (hops) | 5.20 | 2.71 | **0.47** |

*Table 6. Results as the model is built up from the GGNN. "Node summary only" keeps the 43 comparison features and the per-node network but no sharing along the lines.*

The per-node summary alone reaches Top-1 0.759 and 0.685, against 0.410 and 0.402 for the GGNN. Sharing along the lines adds a further +0.147 and +0.247 and brings Top-5 to 0.995 to 0.997.

---

## 6 Boundaries

### 6.1 Limits

- **Three seeds**, and the spread between seeds is large on the bigger networks.
- **Size.** ContrastGNN has 12 to 26 times the parameters of the GGNN. We do not know how much of its advantage comes from the comparison features and how much from size or structure: no run gives the comparison features to the GGNN. The finding is about peer-comparison features plus network structure, not about a model discovering the comparison by itself.
- **Other learned models are not compared.** Random forests (postponed to a later, protocol-matched run), graph convolution, attention and other graph models are not run here, so we claim that a model built on peer comparisons beats the rules and the GGNN, not that a graph model is necessary.
- **The rule search is limited.** Twenty-three rules is a small family; a better hand-written rule may exist. The best one here is close in spirit to the idea ContrastGNN is built on, and picked after the fact it is close to ContrastGNN on EPRI ckt7 (Table 4).
- **Which network was looked at when.** DISCO p21 was examined while ContrastGNN was designed, comes from the same family as one training network (DISCO p23), and is the only network used for the ablation. EPRI ckt24, EPRI ckt7 and IEEE 37 are from other families and were not used in the design.
- **Assumptions.** One fault at a time; readings at every node; noise-free simulated data.

### 6.2 Next steps

1. **Separate the comparison features from the model:** ContrastGNN on raw readings, and a GGNN given the 43 features.
2. **Compare with other learned models under the same protocol:** random forest, graph convolution, attention, GraphSAGE-type and heterogeneous graph networks [1, 5, 7, 8, 11, 14]. Models that read waveforms [12, 13] cannot be run on this data, which has one reading per node. Published scores from single-network studies must not be set next to results on unseen networks.
3. **A GGNN with as many parameters, and more training**, to separate size from design.
4. **A larger rule search**, including rules found by automatic search on the training networks, and the ablation on the other unseen networks.
5. **More seeds** (at least ten), more networks held out in turn, and an objective for several simultaneous faults.

---

## References

1. Chen, Botea, Carroll and Ajwani (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems. *Energy and AI.* DOI 10.1016/j.egyai.2026.100846.
2. de Freitas and Coelho (2021). Fault localization method for power distribution systems based on gated graph neural networks. *Electrical Engineering.* DOI 10.1007/s00202-021-01223-7.
3. Li, Tarlow, Brockschmidt and Zemel (2016). Gated graph sequence neural networks. *ICLR.* arXiv:1511.05493.
4. Alon and Yahav (2021). On the bottleneck of graph neural networks and its practical implications. *ICLR.* arXiv:2006.05205.
5. Chen, Hu, Zhang, Yu and He (2018). Fault location in power distribution systems via deep graph convolutional networks. *IEEE J. Sel. Areas Commun.* DOI 10.1109/JSAC.2019.2951964.
6. Hu et al. (2023). Fault location and classification for distribution systems based on deep graph learning methods. *J. Modern Power Systems and Clean Energy.*
7. Wang et al. (2024). An enhanced fault localization technique for distribution networks utilizing cost-sensitive graph neural networks. *Processes.*
8. Chanda and Soltani (2024). A heterogeneous graph-based multi-task learning for fault event diagnosis in smart grid. *IEEE Trans. Power Systems.* DOI 10.1109/TPWRS.2024.3447533.
9. Li and Deka (2021). PPGN: physics-preserved graph networks for real-time fault location in distribution systems with limited observation and labels. arXiv:2107.02275.
10. Petridis et al. (2025). Transfer learning for power system fault location using artificial neural networks. *Future Energy.*
11. Karabulut, Manna and Develder (2025). Generalization of graph neural network models for distribution grid fault detection. *IEEE SmartGridComm.* arXiv:2510.03571.
12. Thomas et al. (2023). CNN-based transformer model for fault detection in power system networks. *IEEE Trans. Instrumentation and Measurement.*
13. Yang et al. (2026). Two-stage fault diagnosis of distribution network based on MS-CNN and spatio-temporal dual attention. *Electronics.*
14. Okumus et al. (2020). A random forest-based approach for fault location detection in distribution systems. *Electrical Engineering.*
15. Chandrasiri et al. (2026). A machine learning based approach for detection and classification of fault and fault location in medium voltage power system. *ICARC 2026.*

*Longer versions of this report (10 and 31 pages) give the model block diagram, per-seed tables and further detail.*
