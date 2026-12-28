# Controllability-Gramian vs. VCReg and SIGReg on Distracted World Models

5-seed benchmark comparing pre-projector `ControllabilityGramRegLoss(controllable_dim=4)` against `pred_only`, `pred_idm` (prediction + inverse dynamics, no regularizer), `VCRegLoss`, and `SlicedEppsPulley` (`SIGReg`). Regularizer weights (`reg_weight`) are tuned independently per `(D_obs, method)` over `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0}` on a disjoint tuning split (`seeds 100/200`) before evaluating across seeds `42..46`.

```bash
python benchmarks/world_model/controllability_gramreg_vs_vcreg_sigreg.py \
    --obs-dims 64 192 --seeds 42 43 44 45 46 \
    --output outputs/gramreg-vs-vcreg-sigreg
```

## Results (5 seeds: `42, 43, 44, 45, 46`, `15x` slow `AR(1)` + Noisy-TV clutter)

### `D_obs = 64 -> D_latent = 16` (`controllable_dim = 4`)

| Method | Tuned `reg_weight` | 15-NN State `R^2` | 5-Step Rollout 15-NN `R^2` | Ridge `R^2` | Emb Std | ms/step (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| `pred_only` | `0.0000` | `+0.870 ± 0.019` | `+0.755 ± 0.032` | `+0.617 ± 0.037` | `0.0101` | `1.72` |
| `pred_idm` | `0.0000` | `+0.920 ± 0.005` | `+0.906 ± 0.009` | `+0.987 ± 0.002` | `0.7988` | `2.20` |
| `vcreg` | `0.0001` | `+0.922 ± 0.005` | `+0.908 ± 0.008` | `+0.987 ± 0.002` | `0.7934` | `5.06` |
| `sigreg` | `0.0001` | `+0.886 ± 0.003` | `+0.872 ± 0.008` | `+0.987 ± 0.004` | `0.9116` | `54.89` |
| **`gramreg`** | **`0.0030`** | **`+0.942 ± 0.004`** | **`+0.929 ± 0.007`** | **`+0.986 ± 0.003`** | **`0.6968`** | **`12.14`** |

### `D_obs = 192 -> D_latent = 16` (`controllable_dim = 4`)

| Method | Tuned `reg_weight` | 15-NN State `R^2` | 5-Step Rollout 15-NN `R^2` | Ridge `R^2` | Emb Std | ms/step (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| `pred_only` | `0.0000` | `+0.516 ± 0.039` | `+0.501 ± 0.051` | `+0.561 ± 0.040` | `0.0231` | `1.88` |
| `pred_idm` | `0.0000` | `+0.629 ± 0.020` | `+0.590 ± 0.033` | `+0.725 ± 0.015` | `1.1541` | `2.11` |
| `vcreg` | `0.0030` | `+0.620 ± 0.019` | `+0.578 ± 0.037` | `+0.719 ± 0.018` | `1.2103` | `3.88` |
| `sigreg` | `0.0003` | `+0.654 ± 0.017` | `+0.608 ± 0.032` | `+0.738 ± 0.013` | `1.1214` | `41.99` |
| **`gramreg`** | **`0.0300`** | **`+0.703 ± 0.020`** | **`+0.695 ± 0.025`** | **`+0.759 ± 0.023`** | **`0.8899`** | **`22.56`** |
