# Experiment index: PeerGNN and the other GNN models

Top-1 accuracy, mean +- sample std over seeds. Smoke runs are listed but are not results.
PeerGNN = `contrast_gnn` in code and configs (display name only). RF is excluded (not a GNN).
`Epochs ran` lists each seed's epoch count; `cap hits` counts seeds that reached the epoch limit without early stopping.

## PeerGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.906 +- 0.031 | 0.041 +- 0.014 | 20, 11, 11 | 0 | contrast_gnn_4feeders |
| experiment | label-shuffled control | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.048 +- 0.028 | 0.412 +- 0.002 | 9, 11, 8 | 0 | contrast_gnn_shuffle_4feeders |
| experiment | no edges | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.759 +- 0.076 | 0.105 +- 0.033 | 14, 18, 12 | 0 | contrast_gnn_noedge_4feeders |
| experiment | structure-only control | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.022 +- 0.000 | 0.409 +- 0.001 | 9, 20, 6 | 0 | contrast_gnn_structonly_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.932 +- 0.015 | 0.029 +- 0.006 | 20, 17, 13 | 1 | contrast_gnn |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 20 (3, 0.001) | - | 3 | 0.742 +- 0.072 | 0.111 +- 0.029 | 20, 20, 20 | 2 | contrast_gnn_bs256 |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 20 (3, 0.002) | - | 3 | 0.718 +- 0.112 | 0.120 +- 0.052 | 20, 20, 14 | 0 | contrast_gnn_bs256_lr2e3 |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 60 (5, 0.001) | - | 3 | 0.783 +- 0.097 | 0.093 +- 0.040 | 40, 27, 46 | 0 | contrast_gnn_bs256_ep60_a, contrast_gnn_bs256_ep60_b |
| experiment | label-shuffled control | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.039 +- 0.005 | 0.410 +- 0.002 | 8, 9, 4 | 0 | contrast_gnn_shuffle |
| experiment | no edges | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.685 +- 0.083 | 0.134 +- 0.037 | 20, 11, 11 | 0 | contrast_gnn_noedge |
| experiment | structure-only control | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.020 +- 0.004 | 0.409 +- 0.002 | 12, 11, 18 | 0 | contrast_gnn_structonly |
| experiment | base | 4/5 | size_transfer | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.684 +- 0.237 | 0.109 +- 0.105 | 14, 11, 12 | 0 | contrast_gnn_size |
| experiment | base | 6 | fault_slg_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.676 +- 0.056 | 0.084 +- 0.026 | 20, 18, 12 | 0 | contrast_gnn_row6 |
| experiment | base | 7 | fault_ll_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.416 +- 0.114 | 0.159 +- 0.048 | 20, 18, 12 | 1 | contrast_gnn_row7 |
| experiment | base | 8 | fault_lll_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.456 +- 0.047 | 0.162 +- 0.024 | 7, 17, 8 | 0 | contrast_gnn_row8 |
| experiment | base | 9 | fault_llg_to_lll | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.788 +- 0.039 | 0.039 +- 0.013 | 20, 11, 13 | 1 | contrast_gnn_row9 |

## GGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.410 +- 0.074 | 0.262 +- 0.007 | 20, 20, 20 | 3 | b1_chen_ggnn_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.768 +- 0.142 | 0.083 +- 0.045 | 13, 18, 20 | 1 | b1_chen_ggnn_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 1 | 10 (-, 0.001) | - | 0 | n/a | n/a | - | 0 | b1_ggnn |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.402 +- 0.055 | 0.289 +- 0.007 | 17, 20, 10 | 1 | b1_chen_ggnn |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 2 | 0.877 +- 0.082 | 0.042 +- 0.023 | 10, 19 | 0 | b1_chen_ggnn_f43 |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.905 | 0.038 | 20 | 1 | b1_chen_ggnn_f43_seed456 |
| experiment | base | 4/5 | size_transfer | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.437 +- 0.303 | 0.198 +- 0.068 | 17, 20, 20 | 2 | b1_chen_ggnn_size |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.841 +- 0.035 | 0.052 +- 0.021 | 20, 17, 20 | 2 | b1_chen_ggnn_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.603 +- 0.087 | 0.118 +- 0.055 | 20, 18, 20 | 2 | b1_chen_ggnn_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.574 +- 0.114 | 0.171 +- 0.094 | 20, 14, 20 | 2 | b1_chen_ggnn_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.521 +- 0.038 | 0.183 +- 0.053 | 18, 20, 15 | 1 | b1_chen_ggnn_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.720 +- 0.059 | 0.107 +- 0.047 | 14, 15, 20 | 1 | b1_chen_ggnn_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.598 | 0.158 | 1 | 1 | smoke_b1_chen_ggnn_f43 |

## GraphSAGE

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.500 +- 0.126 | 0.231 +- 0.056 | 20, 20, 20 | 3 | b4_chen_sage_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.817 +- 0.122 | 0.069 +- 0.059 | 20, 20, 20 | 3 | b4_chen_sage_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.446 +- 0.129 | 0.249 +- 0.037 | 20, 17, 20 | 2 | b4_chen_sage |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.851 +- 0.040 | 0.078 +- 0.039 | 20, 12, 20 | 2 | b4_chen_sage_f43 |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 256 | 20 (3, 0.001) | - | 3 | 0.891 +- 0.055 | 0.056 +- 0.014 | 20, 20, 20 | 2 | b4_chen_sage_f43_bs256, b4_chen_sage_f43_bs256_seeds123_456 |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.851 +- 0.003 | 0.055 +- 0.016 | 19, 20, 20 | 2 | b4_chen_sage_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.612 +- 0.071 | 0.108 +- 0.044 | 20, 20, 11 | 2 | b4_chen_sage_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.647 +- 0.045 | 0.092 +- 0.025 | 20, 20, 20 | 3 | b4_chen_sage_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.518 +- 0.041 | 0.136 +- 0.005 | 18, 13, 19 | 0 | b4_chen_sage_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.758 +- 0.032 | 0.056 +- 0.014 | 20, 20, 20 | 3 | b4_chen_sage_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 2 | 0.545 +- 0.264 | 0.224 +- 0.156 | 1, 1 | 2 | smoke_b4_chen_sage, smoke_sage_f43 |

## GAT

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.458 +- 0.092 | 0.217 +- 0.020 | 20, 20, 20 | 3 | b3_chen_gat_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.776 +- 0.143 | 0.102 +- 0.081 | 20, 20, 20 | 3 | b3_chen_gat_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.357 +- 0.021 | 0.285 +- 0.019 | 20, 20, 20 | 3 | b3_chen_gat |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.684 +- 0.114 | 0.112 +- 0.053 | 20, 20, 20 | 3 | b3_chen_gat_f43 |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 256 | 20 (3, 0.001) | graph_layers=[3, 4];lr=[0.001] | 3 | 0.736 +- 0.078 | 0.061 +- 0.007 | 20, 20, 20 | 3 | b3_chen_gat_f43_bs256 |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.838 +- 0.025 | 0.071 +- 0.001 | 20, 20, 20 | 3 | b3_chen_gat_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.586 +- 0.014 | 0.154 +- 0.053 | 20, 20, 20 | 3 | b3_chen_gat_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.597 +- 0.080 | 0.116 +- 0.037 | 20, 20, 20 | 3 | b3_chen_gat_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.562 +- 0.078 | 0.142 +- 0.021 | 20, 20, 20 | 3 | b3_chen_gat_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.807 +- 0.012 | 0.040 +- 0.005 | 20, 20, 20 | 3 | b3_chen_gat_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.293 | 0.276 | 1 | 1 | smoke_b3_chen_gat |

## SweepGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.392 +- 0.109 | 0.263 +- 0.040 | 20, 20, 20 | 3 | sweep_gnn_4feeders |
| experiment | 40 epochs (sweep) | 3 | unseen_feeder_ggnn | raw9 | 32 | 40 (8, 0.001) | - | 3 | 0.339 +- 0.191 | 0.244 +- 0.042 | 40, 40, 40 | 3 | sweep_gnn_long |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.373 +- 0.123 | 0.278 +- 0.041 | 20, 20, 20 | 3 | sweep_gnn |
| experiment | direct (sweep) | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.390 +- 0.143 | 0.247 +- 0.020 | 20, 20, 20 | 3 | sweep_gnn_direct |
| experiment | base | 4/5 | size_transfer | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.488 +- 0.175 | 0.183 +- 0.060 | 20, 20, 14 | 2 | sweep_gnn_size |

## Configs with no result yet

- `b1_chen_ggnn_row6`
- `b1_chen_ggnn_row7`
- `b1_chen_ggnn_row8`
- `b1_chen_ggnn_row9`
- `b2_gcn`
- `b3_gat`
- `b4_sage`
- `b5_type_gnn`
- `b6_hierarchical_gat`

