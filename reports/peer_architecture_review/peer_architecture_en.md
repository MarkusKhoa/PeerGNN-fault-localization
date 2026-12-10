# PeerGNN for fault localization in distribution feeders

## Architecture and main findings

PeerGNN augments local message passing with edge features computed from electrical contrasts and a feeder-wide summary of hidden states. We compare it with GraphSAGE-mean, GATv2, and GGNN on the Chen et al. synthetic distribution-feeder benchmark [1, 2]. On the full EPRIckt24 test cohorts without added noise, PeerGNN no-depth led all six metrics for SLG → LLG. GraphSAGE led all six for LL → LLG. For LLL → LLG, GATv2 led five, and GraphSAGE had the lowest expected hop error.

| Model | Node and topology information | Message passing | Feeder context during message passing |
| --- | --- | --- | --- |
| **GraphSAGE-mean f43** | Shared 43 features and feeder adjacency | Mean over all adjacent nodes and a separate projection of the receiving node. Stacked layers use ReLU and dropout. | Context enters through the precomputed features and stacked neighborhood updates. |
| **GATv2 f43** | Shared 43 features and feeder adjacency with self-loops | Dynamic attention over node pairs, with concatenated heads. The baseline uses no explicit edge attributes. | Context enters through the precomputed features and stacked attention layers. |
| **GGNN f43** | Shared 43 features, linear projection, and feeder adjacency | Concatenated incoming and outgoing sums update each node with the same GRU cell at every step. The two sums coincide on the symmetric adjacency used here. | Repeated recurrent steps extend the neighborhood used to update each node. |
| **PeerGNN no-depth** | Shared 43 features, learned periodic encoding, device-type embedding and type-conditioned residual blocks | Edge features condition the attention score and the message value. The edge input comprises eight electrical-contrast differences, eight rank differences, and a parent–child sign, projected from 17 to 32 dimensions. | Each relational layer projects the concatenated feeder-wide mean and max of normalized hidden states and adds the result to every node. |

![Four paths from the same 43 node features to logits for candidate fault locations](figures/fig1_architecture_en.png)

**Figure 1.** Schematic of the implemented operations. Each scorer produces one logit per node and uses a within-scenario node ranking. PeerGNN no-depth omits the absolute distance embedding and retains edge orientation computed from breadth-first-search levels rooted at the source. The baseline feature transform and PeerGNN call the same deterministic feature routine. Its rank, maximum normalization and within-type standardization already use context from the measurement snapshot. [Vector PDF](figures/fig1_architecture_en.pdf) · [Feature code](../../models/baselines/features.py) · [PeerGNN code](../../models/proposed/contrast_gnn.py) · [GGNN code](../../models/baselines/ggnn.py)

## Comparative results and variation across seeds

![Best model variants in eleven clean test scenarios across six localization metrics](figures/fig2_clean_rankings_en.png)

**Figure 2.** Best observed seed mean by scenario and metric. R2 and R3 denote the four- and five-training-feeder protocols, respectively. Test event counts are shown for each cohort. The asterisk marks the R3 Top‑5 tie among PeerGNN batch256 epoch60, PeerGNN scale augmentation, and `contrast_gnn_bs256`. The map reflects the set of variants available for each cohort. [Vector PDF](figures/fig2_clean_rankings_en.pdf) · [Winning values and provenance](clean_metric_leaders.csv) · [Full comparison tables](../current_comparison/peer_comprehensive.md)

| EPRIckt24 clean transfer | Metric | PeerGNN variant, mean ± SD | Strongest baseline on this metric, mean ± SD | Seeds favoring the PeerGNN variant |
| --- | --- | --- | --- | ---: |
| SLG → LLG | Top‑1 ↑ | No-depth, **70.45 ± 5.43%** | GraphSAGE f43, 61.25 ± 7.11% | 3/3 |
| LL → LLG | Top‑1 ↑ | + Depth, 58.20 ± 1.19% | GraphSAGE f43, **64.65 ± 4.52%** | 0/3 |
| LLL → LLG | Top‑1 ↑ | Fixed2, 47.54 ± 3.75% | GATv2 f43, **56.17 ± 7.84%** | 1/3 |
| LLL → LLG | WBE ↓ | Angle dropout, 23.48 ± 0.64 hops | GraphSAGE f43, **23.25 ± 0.81 hops** | 2/3 |

Each row contains 2,928 test events per seed. The PeerGNN variant in this table is selected by the displayed metric on the archived results. The seed counts compare the two named variants. The main figure records leaders across models and metrics, so a model family may lead several columns through different variants. [Archived seed scores](../current_comparison/all_by_seed.csv) · [Additional transfer runs](../current_comparison/peer_cross_fault_clean_by_seed.csv)

![Paired seed scores and PeerGNN minus GraphSAGE differences for three EPRIckt24 comparisons](figures/fig3_paired_seeds_en.png)

**Figure 3.** Points joined by lines use the same seed label and test cohort. Diamonds and bars show the mean and sample SD over seeds 42, 123 and 456. The lower panels show PeerGNN minus GraphSAGE f43. Positive differences favor PeerGNN for Top‑1. Negative differences favor PeerGNN for WBE. Panel B uses the fixed no-depth Gaussian PeerGNN from the matched transfer-to-LL study, archived as `PeerGNN`. All panels use the 2,928-event clean cohort for the stated fault at EPRIckt24. Axis ranges are specific to each panel. [Vector PDF](figures/fig3_paired_seeds_en.pdf) · [Paired seed values and provenance](paired_seed_values.csv) · [Matched transfer-to-LL study](../ll_backbone_compare/full-20261127T024554Z/results.md)

The mean Top‑1 differences in panels A and B are +9.20 and −9.70 percentage points, respectively. Each of the three seed pairs has the corresponding sign. In panel C, the SD bars overlap and the differences are +0.880, −0.002 and −0.177 hops across the three seeds. The first seed accounts for the higher mean WBE of PeerGNN in this comparison. These SD bars describe training-run variability on fixed test cohorts. Inference about uncertainty across fault locations or feeders requires sampling or resampling at those levels.

## Baseline implementation audit

**GraphSAGE-mean and GATv2 are valid task adaptations for this benchmark.** In PyTorch Geometric 2.8.1, the GraphSAGE implementation uses `SAGEConv` with mean aggregation, a root projection, and the full neighborhood at every layer. The adaptation omits the original sampling procedure and layerwise L2 normalization [3]. The attention baseline instantiates `GATv2Conv` with dynamic multi-head attention, concatenated heads, self-loops, and no edge attributes [4]. Use **GATv2** in Methods. The name `GAT f43` in the archived scores maps to that implementation. The original GAT paper documents the architectural lineage [5]. [GraphSAGE source](../../models/baselines/sage.py) · [GATv2 source](../../models/baselines/gat.py) · [Factory](../../models/baselines/factory.py)

| Check | Finding |
| --- | --- |
| Operator and batching | A direct calculation of neighbor mean plus root projection and of two-head GATv2 attention with self-loops matched the batched outputs on small test graphs. Same-feeder batches offset indices to keep scenario copies disconnected. The GATv2 layer adds its self-loops after the common undirected graph construction. |
| Data and target | The f43 baselines use the same parameter-free node-feature transform as PeerGNN and produce logits aligned with the dataset node indices. Training uses cross-entropy over candidate nodes. The inspected transfer runs select checkpoints on source-feeder validation examples and evaluate on held-out feeders. In the LLL source protocol, EPRIckt5 LLL records that exactly duplicate LLG records are filtered. |
| Regression and checkpoint replay | All 33 selected feature, batching, graph, and evaluation tests passed. Both backbones were replayed for three seeds in each of SLG → LL, LL → LLG, and LLL → LLG. This covered 3,518 LL events across EPRIckt24 and DISCOp21 and 2,928 LLG events on EPRIckt24. Top‑k matched the archived or matched-run scores in the checked cohorts. |
| Score reproducibility | In LL → LLG, GATv2 seed 123, two near-equal logits for event 533 led GPU scoring passes to choose nodes 970 and 1290. Both guesses missed target 1047 and had errors of 55 and 20 hops, respectively. The archived aggregate BBE is 10.38046 hops and the event CSV aggregates to 10.36851 hops. A second prediction discrepancy in seed 42 had the same hop error for both guesses. The ranking uses archived aggregates. The detected differences preserve the Top‑k scores and the relevant model rankings. |

The audit covers the implemented operators and the inspected configurations and checkpoints. Use the archived experiment provenance for per-run layer counts, augmentation and fit splits. Shared data and scoring make a benchmark comparison possible. Attributing differences to a single architectural component also requires controlling training settings, capacity and tuning budget. [Dataset and graph protocol](../../configs/protocol.yaml) · [Training dataset](../../training/dataset.py) · [Evaluation](../../training/loop.py) · [Seed-123 aggregate](../step04_train/20261112T042649Z/b3_chen_gat_f43_row7/seed_123/summary.json) · [Seed-123 event table](../step04_train/20261112T042649Z/b3_chen_gat_f43_row7/seed_123/tables/per_scenario.csv)

## Citation suitability

GraphSAGE-mean and GATv2 can be cited as backbone adaptations using Hamilton et al. [3] and Brody et al. [4] in Methods. Li et al. [6] establish gated message passing. The work of de Freitas and Coelho [7] gives a fault-localization precedent, including evaluation on an unseen feeder. Simonovsky and Komodakis [8] establish prior work on edge-conditioned graph operators. The contribution evaluated here is the combination of particular features, operators and context on this benchmark.

| Study | Backbone and measurements | Target and evaluation setting | Use in the manuscript |
| --- | --- | --- | --- |
| Fan et al. (2024) [9] | VGAE–GraphSAGE over electrical features simulated with OpenDSS | Faulted line, IEEE 123-node system, sample-level evaluation | Related Work for GraphSAGE in line localization. |
| Wang et al. (2024) [10] | Cost-sensitive GAT on simulated electrical measurements, with class costs | Fault-location classes, IEEE 33-bus system in MATLAB/Simulink | Related Work for graph attention and class imbalance. |
| de Freitas and Coelho (2021) [7] | GGNN on feeder topology, using electrical, measurement and device information | Fault region on synthesized scenarios from 10 feeders based on actual feeders, including an unseen feeder | Related Work for gated message passing and feeder transfer. |
| Karabulut et al. (2026, preprint) [11] | Temporal GRU combined with GraphSAGE or GATv2, using windows of sparse per-phase RMS voltages | Faulted-bus classes on the IEEE 123-bus feeder and a switched configuration | Related Work for both backbones under partial observability. |

The application papers were located or cross-checked through Consensus. Their published scores describe their own endpoints and cohorts. A numerical head-to-head requires aligned input measurements, target granularity, topology and split, training objective, tuning policy, and metric definitions. For example, the Chen paper reports 81.82% Top‑5 for LL → LLG and 79.92% for LLL → LLG. Those published GGNN scores are reference values alongside the local checkpoint comparisons in Figure 2. [Published benchmark results, Table 2](https://www.sciencedirect.com/science/article/pii/S2666546826001722/pdf) · [Published scores recorded in the repository](../current_comparison/paper_reference.csv)

## Research gaps and evaluation needed

| Gap | Evidence in this study | Test needed to support the claim |
| --- | --- | --- |
| **Attribution to edge conditioning and feeder context** | Shared f43 inputs control the deterministic transform. For SLG on EPRIckt24, PeerGNN no-depth achieved 87.06 ± 0.76% Top‑1 and the no-edge control reached 86.90 ± 2.20%. The no-edge control removes several operations at once. | Under fixed splits, seeds and training budgets, retrain variants that separately disable the typed encoder, the electrical edge differences in scores and messages, the direction sign, and the global summary. Report parameter counts with each contrast. |
| **Transfer across feeders and fault types** | The clean rankings change across source and target faults. The release independently min–max scales eight channels per feeder across its scenarios and nodes. Magnitudes are averaged over available phases, and angles use the first available phase. | Predefine feeders and fault types held out from tuning. Compare the release protocol with fixed source-derived or prefault-only scaling on phase-resolved data. Measure edge contrasts and source distance within strata of fault type, feeder and resistance before using them to explain model performance. |
| **Sparse measurements, noise and computational cost** | GraphSAGE leads Top‑1 in the 40, 30 and 20 dB SLG → LLG EPRIckt24 subsets. In the PeerGNN sparse-meter pilot, all tested variants reached at most 0.05% Top‑1 at unmetered LL fault nodes on EPRIckt24. The EPRIckt24 single-thread FP32 latency profile reported median times of 90.69 ms for PeerGNN no-depth and 16.06 ms for GraphSAGE f43 at batch size one. | Compare models under the same meter masks and noise draws. Report observed and unobserved faults separately, along with Top‑k, hop errors, latency and memory on a common device. |

The release provides pre-fault and fault snapshots under complete simulated observability [2]. The resulting normalized contrasts support empirical tests of local change and spatial smoothness. A causal account based on phase asymmetry, zero sequence or positive sequence requires synchronized phase-resolved quantities. The current feature trials quantify the effect of derived proxies on prediction and motivate targeted measurements. [Release schema and normalization](../../readme.md) · [Noise and additional feeders](../current_comparison/peer_comprehensive.md) · [Feature ablations](../peer_fault_features/to-llg-full/results.md) · [Sparse-meter pilot](../peer_study/full-20261127T000536Z/results.md) · [Latency profile](../current_comparison/latency_by_checkpoint.csv)

## Metrics and reproducibility

SLG denotes a single line-to-ground fault, LL a line-to-line fault, LLG a double line-to-ground fault and LLL a three-phase fault. Top‑k is the fraction of events in which the true node is among the top *k*. Weighted F1 weights each node-class F1 by its test support. BBE measures the hop distance from the highest-scoring node to the true node. WBE is the expected distance under the predicted node probabilities. The normalized errors divide by the feeder diameter. Hops are computed on the undirected adjacency.

The clean matrix uses all test events with equal event weights. The matched transfer-to-LL study also reports an endpoint with equal weight per common fault location. Noise subsets and additional feeder protocols are reported separately. The principal clean results are retrospective comparisons of available runs. For figure generation, means are compared at full precision, with a tolerance of 10⁻¹² for numeric ties. The standard deviation uses the sample denominator, and a deterministic rule contributes one score where available.

From the repository root, run `python -B reports/peer_architecture_review/make_figures.py` to rebuild both sets of images and their source CSVs. The PNGs are exported at 300 dpi and the PDFs preserve vector graphics. To repeat the selected test suite, run `python -B -m pytest -q -p no:cacheprovider tests/models/test_baseline_features.py tests/training/test_batching.py tests/training/test_graphs_pyg.py tests/eval/test_leakage.py`. [Archived scores and run identifiers](../current_comparison/all_by_seed.csv) · [Supplemental scores](../current_comparison/peer_cross_fault_clean_by_seed.csv) · [Frozen deterministic scores](../rule_baselines/20261110T222827Z/tables/frozen_rule_metrics.csv)

## References

1. Chen, Z., Botea, A., Carroll, P., & Ajwani, D. (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems. *Energy and AI, 25*, 100846. [DOI](https://doi.org/10.1016/j.egyai.2026.100846)
2. Chen, Z., Ajwani, D., Carroll, P., & Botea, A. (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems, v1. Zenodo. [Dataset](https://zenodo.org/records/21622987)
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*. [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf)
4. Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *ICLR*. [Paper](https://arxiv.org/abs/2105.14491)
5. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *ICLR*. [Paper](https://doi.org/10.17863/cam.48429)
6. Li, Y., Tarlow, D., Brockschmidt, M., & Zemel, R. (2016). Gated graph sequence neural networks. *ICLR*. [Paper](https://doi.org/10.48550/arXiv.1511.0549)
7. de Freitas, J. T., & Coelho, F. G. F. (2021). Fault localization method for power distribution systems based on gated graph neural networks. *Electrical Engineering, 103*, 2259–2266. [DOI](https://doi.org/10.1007/s00202-021-01223-7)
8. Simonovsky, M., & Komodakis, N. (2017). Dynamic edge-conditioned filters in convolutional neural networks on graphs. *CVPR*. [Paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Simonovsky_Dynamic_Edge-Conditioned_Filters_CVPR_2017_paper.html)
9. Fan, M., Xia, J., Zhang, H., & Zhang, X. (2024). Fault location method of distribution network based on VGAE-GraphSAGE. *Processes, 12*(10), 2179. [DOI](https://doi.org/10.3390/pr12102179)
10. Wang, Z., Huang, B., Zhou, B., Chen, J., & Wang, Y. (2024). An enhanced fault localization technique for distribution networks utilizing cost-sensitive graph neural networks. *Processes, 12*(11), 2312. [DOI](https://doi.org/10.3390/pr12112312)
11. Karabulut, B., Manna, C., & Develder, C. (2026). Robustness of spatio-temporal graph neural networks for fault location in partially observable distribution grids. *arXiv:2604.20403*. [Preprint](https://arxiv.org/abs/2604.20403)
