# Experiment index: PeerGNN and the other GNN models

Top-1 accuracy, mean +- sample std over seeds. Smoke runs are listed but are not results.
PeerGNN = `contrast_gnn` in code and configs (display name only). RF is excluded (not a GNN).
`Epochs ran` lists each seed's epoch count; `cap hits` counts seeds that reached the epoch limit without early stopping.

## PeerGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.906 +- 0.031 | 0.995 +- 0.009 | 0.997 +- 0.005 | 0.896 +- 0.036 | 0.038 +- 0.017 | 0.041 +- 0.014 | 20, 11, 11 | 0 | contrast_gnn_4feeders |
| experiment | label-shuffled control | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.048 +- 0.028 | 0.130 +- 0.071 | 0.213 +- 0.109 | 0.017 +- 0.014 | 0.377 +- 0.029 | 0.412 +- 0.002 | 9, 11, 8 | 0 | contrast_gnn_shuffle_4feeders |
| experiment | no edges | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.759 +- 0.076 | 0.968 +- 0.053 | 0.982 +- 0.032 | 0.747 +- 0.074 | 0.101 +- 0.033 | 0.105 +- 0.033 | 14, 18, 12 | 0 | contrast_gnn_noedge_4feeders |
| experiment | structure-only control | 2 | unseen_feeder | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.022 +- 0.000 | 0.052 +- 0.015 | 0.075 +- 0.007 | 0.001 +- 0.000 | 0.349 +- 0.049 | 0.409 +- 0.001 | 9, 20, 6 | 0 | contrast_gnn_structonly_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 12 | 0.869 +- 0.104 | 0.989 +- 0.009 | 0.996 +- 0.005 | 0.860 +- 0.105 | 0.053 +- 0.048 | 0.056 +- 0.045 | 20, 17, 13, 18, 9, 20, 20, 15, 18, 20, 13, 15 | 4 | contrast_gnn, contrast_gnn_angle, contrast_gnn_aug, contrast_gnn_nodepth |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 20 (3, 0.001) | - | 3 | 0.742 +- 0.072 | 0.994 +- 0.007 | 1.000 +- 0.000 | 0.726 +- 0.066 | 0.109 +- 0.032 | 0.111 +- 0.029 | 20, 20, 20 | 2 | contrast_gnn_bs256 |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 20 (3, 0.002) | - | 3 | 0.718 +- 0.112 | 0.978 +- 0.020 | 0.991 +- 0.014 | 0.703 +- 0.112 | 0.123 +- 0.053 | 0.120 +- 0.052 | 20, 20, 14 | 0 | contrast_gnn_bs256_lr2e3 |
| experiment | base | 3 | unseen_feeder_ggnn | 43 (built into model) | 256 | 60 (5, 0.001) | - | 3 | 0.783 +- 0.097 | 0.987 +- 0.015 | 1.000 +- 0.000 | 0.769 +- 0.090 | 0.093 +- 0.042 | 0.093 +- 0.040 | 40, 27, 46 | 0 | contrast_gnn_bs256_ep60_a, contrast_gnn_bs256_ep60_b |
| experiment | label-shuffled control | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.039 +- 0.005 | 0.070 +- 0.016 | 0.092 +- 0.025 | 0.014 +- 0.005 | 0.334 +- 0.033 | 0.410 +- 0.002 | 8, 9, 4 | 0 | contrast_gnn_shuffle |
| experiment | no edges | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.685 +- 0.083 | 0.925 +- 0.052 | 0.956 +- 0.040 | 0.672 +- 0.081 | 0.136 +- 0.039 | 0.134 +- 0.037 | 20, 11, 11 | 0 | contrast_gnn_noedge |
| experiment | structure-only control | 3 | unseen_feeder_ggnn | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.020 +- 0.004 | 0.062 +- 0.009 | 0.087 +- 0.004 | 0.001 +- 0.000 | 0.395 +- 0.129 | 0.409 +- 0.002 | 12, 11, 18 | 0 | contrast_gnn_structonly |
| experiment | base | 4/5 | size_transfer | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.828 +- 0.070 | 0.885 +- 0.048 | 0.909 +- 0.035 | 0.831 +- 0.069 | 0.045 +- 0.025 | 0.059 +- 0.031 | 8, 20, 17 | 1 | contrast_gnn_depthonly_row4 |
| experiment | base | 4/5 | size_transfer | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 21 | 0.779 +- 0.145 | 0.853 +- 0.122 | 0.872 +- 0.119 | 0.786 +- 0.145 | 0.061 +- 0.054 | 0.066 +- 0.053 | 14, 11, 12, 13, 10, 12, 8, 5, 4, 20, 12, 20, 13, 19, 15, 20, 18, 12, 11, 20, 12 | 3 | contrast_gnn_nodepth_row4, contrast_gnn_size, contrast_gnn_size_align, contrast_gnn_size_angle, contrast_gnn_size_aug, contrast_gnn_size_vfeeder, contrast_gnn_size_vloc |
| experiment | no edges | 4/5 | size_transfer | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.869 +- 0.022 | 0.913 +- 0.020 | 0.926 +- 0.021 | 0.868 +- 0.017 | 0.028 +- 0.005 | 0.031 +- 0.003 | 12, 20, 20 | 2 | contrast_gnn_noedge_row4 |
| experiment | base | 6 | fault_slg_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.676 +- 0.056 | 0.784 +- 0.036 | 0.826 +- 0.024 | 0.697 +- 0.039 | 0.076 +- 0.023 | 0.084 +- 0.026 | 20, 18, 12 | 0 | contrast_gnn_row6 |
| experiment | base | 7 | fault_ll_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 15 | 0.490 +- 0.092 | 0.636 +- 0.097 | 0.674 +- 0.095 | 0.504 +- 0.096 | 0.123 +- 0.037 | 0.130 +- 0.037 | 20, 18, 12, 20, 20, 20, 19, 18, 17, 20, 20, 17, 11, 20, 17 | 6 | contrast_gnn_nodepth_row7, contrast_gnn_row7, contrast_gnn_row7_align, contrast_gnn_row7_angle, contrast_gnn_row7_aug |
| experiment | no edges | 7 | fault_ll_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | - | 3 | 0.357 +- 0.053 | 0.517 +- 0.115 | 0.564 +- 0.113 | 0.368 +- 0.023 | 0.144 +- 0.006 | 0.157 +- 0.005 | 20, 16, 20 | 2 | contrast_gnn_noedge_row7 |
| experiment | base | 8 | fault_lll_to_llg | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 5 | 0.452 +- 0.035 | 0.512 +- 0.055 | 0.549 +- 0.063 | 0.543 +- 0.023 | 0.159 +- 0.027 | 0.168 +- 0.019 | 7, 17, 8, 8, 10 | 0 | contrast_gnn_nodepth_row8, contrast_gnn_row8 |
| experiment | base | 9 | fault_llg_to_lll | 43 (built into model) | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.788 +- 0.039 | 0.873 +- 0.034 | 0.912 +- 0.031 | 0.758 +- 0.044 | 0.033 +- 0.007 | 0.039 +- 0.013 | 20, 11, 13 | 1 | contrast_gnn_row9 |

## GGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.410 +- 0.074 | 0.538 +- 0.087 | 0.597 +- 0.081 | 0.442 +- 0.098 | 0.237 +- 0.056 | 0.262 +- 0.007 | 20, 20, 20 | 3 | b1_chen_ggnn_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.768 +- 0.142 | 0.906 +- 0.106 | 0.935 +- 0.071 | 0.759 +- 0.143 | 0.076 +- 0.045 | 0.083 +- 0.045 | 13, 18, 20 | 1 | b1_chen_ggnn_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 1 | 10 (-, 0.001) | - | 1 | 0.567 | 0.710 | 0.776 | 0.560 | 0.190 | 0.192 | - | 0 | b1_ggnn |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.402 +- 0.055 | 0.504 +- 0.101 | 0.538 +- 0.106 | 0.425 +- 0.075 | 0.260 +- 0.032 | 0.289 +- 0.007 | 17, 20, 10 | 1 | b1_chen_ggnn |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.887 +- 0.060 | 0.953 +- 0.031 | 0.973 +- 0.011 | 0.878 +- 0.053 | 0.035 +- 0.020 | 0.041 +- 0.017 | 10, 19, 20 | 1 | b1_chen_ggnn_f43, b1_chen_ggnn_f43_seed456 |
| experiment | base | 4/5 | size_transfer | raw9 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.437 +- 0.303 | 0.581 +- 0.350 | 0.643 +- 0.282 | 0.430 +- 0.303 | 0.173 +- 0.090 | 0.198 +- 0.068 | 17, 20, 20 | 2 | b1_chen_ggnn_size |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.841 +- 0.035 | 0.898 +- 0.011 | 0.912 +- 0.006 | 0.836 +- 0.032 | 0.050 +- 0.021 | 0.052 +- 0.021 | 20, 17, 20 | 2 | b1_chen_ggnn_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.603 +- 0.087 | 0.751 +- 0.018 | 0.786 +- 0.012 | 0.600 +- 0.073 | 0.116 +- 0.062 | 0.118 +- 0.055 | 20, 18, 20 | 2 | b1_chen_ggnn_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.574 +- 0.114 | 0.708 +- 0.034 | 0.741 +- 0.021 | 0.578 +- 0.101 | 0.151 +- 0.110 | 0.171 +- 0.094 | 20, 14, 20 | 2 | b1_chen_ggnn_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.521 +- 0.038 | 0.605 +- 0.029 | 0.632 +- 0.023 | 0.566 +- 0.044 | 0.180 +- 0.059 | 0.183 +- 0.053 | 18, 20, 15 | 1 | b1_chen_ggnn_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | T=[4, 8, 16, 32];lr=[0.001] | 3 | 0.720 +- 0.059 | 0.837 +- 0.031 | 0.869 +- 0.022 | 0.688 +- 0.057 | 0.092 +- 0.047 | 0.107 +- 0.047 | 14, 15, 20 | 1 | b1_chen_ggnn_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.598 | 0.672 | 0.687 | 0.565 | 0.146 | 0.158 | 1 | 1 | smoke_b1_chen_ggnn_f43 |

## GraphSAGE

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.500 +- 0.126 | 0.638 +- 0.128 | 0.679 +- 0.129 | 0.546 +- 0.117 | 0.204 +- 0.066 | 0.231 +- 0.056 | 20, 20, 20 | 3 | b4_chen_sage_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.817 +- 0.122 | 0.929 +- 0.078 | 0.952 +- 0.065 | 0.790 +- 0.136 | 0.057 +- 0.053 | 0.069 +- 0.059 | 20, 20, 20 | 3 | b4_chen_sage_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.446 +- 0.129 | 0.648 +- 0.052 | 0.703 +- 0.032 | 0.474 +- 0.151 | 0.233 +- 0.073 | 0.249 +- 0.037 | 20, 17, 20 | 2 | b4_chen_sage |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.851 +- 0.040 | 0.962 +- 0.019 | 0.980 +- 0.019 | 0.827 +- 0.049 | 0.048 +- 0.017 | 0.078 +- 0.039 | 20, 12, 20 | 2 | b4_chen_sage_f43 |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 256 | 20 (3, 0.001) | - | 3 | 0.891 +- 0.055 | 0.977 +- 0.011 | 0.990 +- 0.005 | 0.876 +- 0.058 | 0.036 +- 0.015 | 0.056 +- 0.014 | 20, 20, 20 | 2 | b4_chen_sage_f43_bs256, b4_chen_sage_f43_bs256_seeds123_456 |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.851 +- 0.003 | 0.911 +- 0.004 | 0.923 +- 0.003 | 0.848 +- 0.001 | 0.055 +- 0.015 | 0.055 +- 0.016 | 19, 20, 20 | 2 | b4_chen_sage_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.612 +- 0.071 | 0.769 +- 0.027 | 0.803 +- 0.022 | 0.603 +- 0.077 | 0.118 +- 0.047 | 0.108 +- 0.044 | 20, 20, 11 | 2 | b4_chen_sage_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.647 +- 0.045 | 0.761 +- 0.011 | 0.782 +- 0.009 | 0.633 +- 0.037 | 0.084 +- 0.022 | 0.092 +- 0.025 | 20, 20, 20 | 3 | b4_chen_sage_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.518 +- 0.041 | 0.582 +- 0.047 | 0.609 +- 0.053 | 0.597 +- 0.031 | 0.121 +- 0.012 | 0.136 +- 0.005 | 18, 13, 19 | 0 | b4_chen_sage_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.758 +- 0.032 | 0.869 +- 0.008 | 0.900 +- 0.014 | 0.715 +- 0.041 | 0.053 +- 0.013 | 0.056 +- 0.014 | 20, 20, 20 | 3 | b4_chen_sage_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 2 | 0.545 +- 0.264 | 0.590 +- 0.274 | 0.631 +- 0.290 | 0.565 +- 0.262 | 0.223 +- 0.201 | 0.224 +- 0.156 | 1, 1 | 2 | smoke_b4_chen_sage, smoke_sage_f43 |

## GAT

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.458 +- 0.092 | 0.652 +- 0.042 | 0.690 +- 0.044 | 0.457 +- 0.114 | 0.180 +- 0.027 | 0.217 +- 0.020 | 20, 20, 20 | 3 | b3_chen_gat_4feeders |
| experiment | base | 2 | unseen_feeder | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.776 +- 0.143 | 0.871 +- 0.136 | 0.934 +- 0.054 | 0.765 +- 0.133 | 0.087 +- 0.082 | 0.102 +- 0.081 | 20, 20, 20 | 3 | b3_chen_gat_f43_4feeders |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.357 +- 0.021 | 0.553 +- 0.024 | 0.609 +- 0.022 | 0.351 +- 0.036 | 0.283 +- 0.039 | 0.285 +- 0.019 | 20, 20, 20 | 3 | b3_chen_gat |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.684 +- 0.114 | 0.849 +- 0.017 | 0.908 +- 0.040 | 0.671 +- 0.116 | 0.093 +- 0.043 | 0.112 +- 0.053 | 20, 20, 20 | 3 | b3_chen_gat_f43 |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 256 | 20 (3, 0.001) | graph_layers=[3, 4];lr=[0.001] | 3 | 0.736 +- 0.078 | 0.919 +- 0.015 | 0.959 +- 0.006 | 0.694 +- 0.113 | 0.042 +- 0.002 | 0.061 +- 0.007 | 20, 20, 20 | 3 | b3_chen_gat_f43_bs256 |
| experiment | base | 4/5 | size_transfer | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.838 +- 0.025 | 0.900 +- 0.010 | 0.912 +- 0.011 | 0.839 +- 0.027 | 0.073 +- 0.001 | 0.071 +- 0.001 | 20, 20, 20 | 3 | b3_chen_gat_f43_size |
| experiment | base | 6 | fault_slg_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.586 +- 0.014 | 0.738 +- 0.002 | 0.776 +- 0.003 | 0.587 +- 0.031 | 0.164 +- 0.047 | 0.154 +- 0.053 | 20, 20, 20 | 3 | b3_chen_gat_f43_row6 |
| experiment | base | 7 | fault_ll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.597 +- 0.080 | 0.721 +- 0.020 | 0.754 +- 0.021 | 0.596 +- 0.064 | 0.098 +- 0.050 | 0.116 +- 0.037 | 20, 20, 20 | 3 | b3_chen_gat_f43_row7 |
| experiment | base | 8 | fault_lll_to_llg | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.562 +- 0.078 | 0.634 +- 0.093 | 0.663 +- 0.104 | 0.620 +- 0.059 | 0.117 +- 0.035 | 0.142 +- 0.021 | 20, 20, 20 | 3 | b3_chen_gat_f43_row8 |
| experiment | base | 9 | fault_llg_to_lll | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3, 4];lr=[0.001] | 3 | 0.807 +- 0.012 | 0.875 +- 0.005 | 0.897 +- 0.011 | 0.779 +- 0.009 | 0.031 +- 0.002 | 0.040 +- 0.005 | 20, 20, 20 | 3 | b3_chen_gat_f43_row9 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.293 | 0.463 | 0.489 | 0.289 | 0.266 | 0.276 | 1 | 1 | smoke_b3_chen_gat |

## Deep-GCN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3];lr=[0.001] | 3 | 0.398 +- 0.045 | 0.521 +- 0.076 | 0.573 +- 0.085 | 0.420 +- 0.052 | 0.256 +- 0.033 | 0.264 +- 0.013 | 15, 18, 16 | 0 | b7_deep_gcn |
| experiment | base | 3 | unseen_feeder_ggnn | relative43 | 32 | 20 (3, 0.001) | graph_layers=[1, 2, 3];lr=[0.001] | 3 | 0.911 +- 0.041 | 0.960 +- 0.018 | 0.976 +- 0.017 | 0.899 +- 0.045 | 0.030 +- 0.015 | 0.039 +- 0.017 | 10, 18, 19 | 0 | b7_deep_gcn_f43 |
| smoke | smoke | 3 | unseen_feeder_ggnn | raw9 | 32 | - (-, nan) | - | 1 | 0.601 | 0.813 | 0.841 | 0.591 | 0.157 | 0.158 | 1 | 1 | smoke_b7_deep_gcn |

## SweepGNN

| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| experiment | base | 2 | unseen_feeder | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.392 +- 0.109 | 0.529 +- 0.065 | 0.601 +- 0.023 | 0.414 +- 0.141 | 0.254 +- 0.050 | 0.263 +- 0.040 | 20, 20, 20 | 3 | sweep_gnn_4feeders |
| experiment | 40 epochs (sweep) | 3 | unseen_feeder_ggnn | raw9 | 32 | 40 (8, 0.001) | - | 3 | 0.339 +- 0.191 | 0.483 +- 0.210 | 0.554 +- 0.197 | 0.339 +- 0.191 | 0.237 +- 0.043 | 0.244 +- 0.042 | 40, 40, 40 | 3 | sweep_gnn_long |
| experiment | base | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.373 +- 0.123 | 0.486 +- 0.104 | 0.575 +- 0.087 | 0.372 +- 0.129 | 0.252 +- 0.061 | 0.278 +- 0.041 | 20, 20, 20 | 3 | sweep_gnn |
| experiment | direct (sweep) | 3 | unseen_feeder_ggnn | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.390 +- 0.143 | 0.493 +- 0.180 | 0.556 +- 0.160 | 0.415 +- 0.161 | 0.225 +- 0.015 | 0.247 +- 0.020 | 20, 20, 20 | 3 | sweep_gnn_direct |
| experiment | base | 4/5 | size_transfer | raw9 | 32 | 20 (3, 0.001) | - | 3 | 0.488 +- 0.175 | 0.710 +- 0.099 | 0.739 +- 0.099 | 0.475 +- 0.179 | 0.168 +- 0.068 | 0.183 +- 0.060 | 20, 20, 14 | 2 | sweep_gnn_size |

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
- `b7_deep_gcn_f43_size`
- `b7_deep_gcn_size`
- `contrast_gnn_nodepth_row6`
- `contrast_gnn_nodepth_row9`

