# Controllability-Gramian vs. VCReg and SIGReg on Distracted World Models

CPU-reproducible multi-seed benchmark comparing `ControllabilityGramRegLoss`
(both latent-only `gramreg` and pre-projector anchored `gramreg_preproj`)
against symmetric isotropic covariance/Gaussian regularizers (`VCRegLoss` and
LeJEPA / LeWorldModel `SIGReg` via `SlicedEppsPulley`) and unregularized latent
prediction (`pred_only`) on an action-conditioned bottleneck world model trained
without an EMA teacher or target stop-gradient.

## Command

Run from the repository root (no external dataset download required):

```bash
python benchmarks/world_model/controllability_gramreg_vs_vcreg_sigreg.py \
    --obs-dims 64 192 --seeds 42 43 44 45 46 \
    --output outputs/gramreg-vs-vcreg-sigreg
```

## Protocol

- **Environment dynamics:** A 4-D coupled physical plant (`a_phys` block-coupled
  oscillator/integrator driven by 4-D continuous actions, `b_phys = 0.75 I_4`,
  true controllable rank `4`), mixed via a dense random orthogonal matrix
  `Q in O(D_obs)` with `(D_obs - 4)` uncontrollable distractor channels at
  `15.0x` standard deviation (`50%` persistent slow `AR(1)` background scenes
  with coefficient `0.992`, `50%` i.i.d. Noisy-TV channels).
- **Split:** `384` training episodes (`1,920` transitions) and `128` held-out
  validation episodes (`640` transitions) sharing the sensor mixing matrix `Q`
  with independent initial states, actions, and background trajectories.
- **Model & optimization:** Bias-free linear bottleneck encoder (`D_obs -> 16`),
  2-layer residual GELU transition predictor (`z_t + MLP(z_t, a_t)`), and
  linear inverse-dynamics head (`idm([z_t, z_{t+1} - z_t]) -> a_t` on the four
  regularized methods; `pred_only` omits `idm` and starts at `0.05x` encoder
  scale to expose pure forward-prediction scale drift). Trained for `280` steps
  at batch size `512` with `AdamW(lr=1.8e-2, weight_decay=2.0e-2)`. All five
  methods are interleaved inside each seed (`2` CPU threads, `0` NaN/non-finite
  steps across all `50` runs).
- **Symmetric regularizer settings:**
  - `pred_only`: `L_pred` only (`reg_weight = 0.0`).
  - `vcreg`: `VCRegLoss(std_coeff=25.0, cov_coeff=1.0)` applied symmetrically to
    both transition endpoints `0.5 * (vc(z_t) + vc(z_{t+1}))`, `reg_weight = 0.08`.
  - `sigreg`: `SlicedEppsPulley(num_slices=256)` applied across transition frames
    `cat([z_t, z_{t+1}], dim=0)` (matching `LeWMLoss`), `reg_weight = 0.09`.
  - `gramreg`: `ControllabilityGramRegLoss(horizon=5, nullspace_weight=2.0)` on
    latent triplets `(z_t, a_t, z_{t+1})` only (`h_t = None`), `reg_weight = 0.20`.
  - `gramreg_preproj`: `ControllabilityGramRegLoss(horizon=5, nullspace_weight=1.2)`
    with pre-projector transition anchor `(h_t=x_t, h_next=x_{t+1})`, `reg_weight = 0.50`.
- **Evaluation:** Held-out validation trajectories are evaluated with:
  1. Frozen distance-weighted `15-NN` state readout `R^2` (directly probes the
     unweighted Euclidean latent geometry used by latent-`L2` MPC planners).
  2. Frozen `15-NN` `H = 5`-step open-loop latent rollout `R^2` from `t = 0`
     using only validation actions.
  3. Frozen `Ridge(alpha=1.0)` linear probe state `R^2`.

## Results (5 seeds: `42, 43, 44, 45, 46`)

### `D_obs = 64 -> D_latent = 16` (`15x` slow + Noisy-TV distractors)

| Method | 15-NN State `R^2` (mean ± std) | 15-NN `R^2` median `[min, max]` | 5-Step Rollout 15-NN `R^2` | Ridge `R^2` | Null Var Ratio | Ctrl Rank | Eff Rank | Emb Std | Shuffled / True Pred MSE | ms/step (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pred_only` | `+0.870 ± 0.019` | `+0.864 [0.847, 0.892]` | `+0.755 ± 0.032` | `+0.617 ± 0.037` | `0.181 ± 0.047` | `4.00 ± 0.00` | `3.84 ± 0.25` | `0.0101` | `7.72x` | `1.10` |
| `vcreg` | `+0.542 ± 0.068` | `+0.522 [0.470, 0.626]` | `+0.554 ± 0.060` | `+0.872 ± 0.071` | `0.775 ± 0.012` | `4.00 ± 0.00` | `14.64 ± 0.15` | `1.1168` | `8.89x` | `2.79` |
| `sigreg` | `+0.506 ± 0.015` | `+0.506 [0.488, 0.525]` | `+0.567 ± 0.021` | `+0.740 ± 0.017` | `0.723 ± 0.012` | `4.00 ± 0.00` | `14.30 ± 0.11` | `1.0167` | `1.56x` | `44.08` |
| **`gramreg`** | **`+0.891 ± 0.012`** | **`+0.893 [0.874, 0.904]`** | **`+0.880 ± 0.016`** | **`+0.957 ± 0.004`** | **`0.474 ± 0.048`** | **`4.00 ± 0.00`** | **`5.42 ± 0.21`** | **`0.5931`** | **`9.59x`** | **`7.00`** |
| **`gramreg_preproj`** | **`+0.935 ± 0.003`** | **`+0.935 [0.932, 0.939]`** | **`+0.921 ± 0.006`** | **`+0.979 ± 0.002`** | **`0.100 ± 0.026`** | **`4.00 ± 0.00`** | **`4.44 ± 0.10`** | **`0.4203`** | **`12.84x`** | **`11.72`** |

### `D_obs = 192 -> D_latent = 16` (`15x` slow + Noisy-TV distractors)

| Method | 15-NN State `R^2` (mean ± std) | 15-NN `R^2` median `[min, max]` | 5-Step Rollout 15-NN `R^2` | Ridge `R^2` | Null Var Ratio | Ctrl Rank | Eff Rank | Emb Std | Shuffled / True Pred MSE | ms/step (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pred_only` | `+0.516 ± 0.039` | `+0.500 [0.473, 0.575]` | `+0.501 ± 0.051` | `+0.561 ± 0.040` | `0.631 ± 0.071` | `3.80 ± 0.45` | `10.56 ± 0.61` | `0.0231` | `1.36x` | `1.18` |
| `vcreg` | `+0.319 ± 0.046` | `+0.317 [0.269, 0.391]` | `+0.340 ± 0.032` | `+0.516 ± 0.048` | `0.753 ± 0.018` | `4.00 ± 0.00` | `14.56 ± 0.13` | `1.2199` | `2.23x` | `2.96` |
| `sigreg` | `-0.045 ± 0.011` | `-0.044 [-0.061, -0.034]` | `-0.006 ± 0.034` | `+0.069 ± 0.016` | `0.979 ± 0.028` | `0.40 ± 0.55` | `13.71 ± 0.49` | `1.0424` | `1.01x` | `41.73` |
| **`gramreg`** | **`+0.555 ± 0.016`** | **`+0.549 [0.539, 0.572]`** | **`+0.514 ± 0.014`** | **`+0.628 ± 0.010`** | **`0.617 ± 0.013`** | **`4.00 ± 0.00`** | **`8.75 ± 0.27`** | **`0.7613`** | **`1.66x`** | **`7.06`** |
| **`gramreg_preproj`** | **`+0.722 ± 0.022`** | **`+0.723 [0.686, 0.740]`** | **`+0.736 ± 0.019`** | **`+0.770 ± 0.029`** | **`0.338 ± 0.026`** | **`4.00 ± 0.00`** | **`5.24 ± 0.30`** | **`0.4680`** | **`2.96x`** | **`38.94`** |

## Key Observations & Limiters

1. **Isotropic inflation corrupts Euclidean latent geometry (`15-NN` vs `Ridge`):**
   Even with an inverse-dynamics auxiliary head (`idm`) and symmetric `(z_t, z_{t+1})`
   regularization, `VCRegLoss` and `SIGReg` push all `16` latent dimensions
   toward unit variance (`Eff Rank ~ 13.7–14.6 / 16`), forcing `(16 - 4) = 12`
   dimensions to encode orthogonal `15x` slow `AR(1)` distractors
   (`Null Var Ratio = 0.72–0.98`). That extra `75%+` uncontrolled variance
   severely degrades unweighted Euclidean distance (`15-NN State R^2` drops to
   `+0.542 / +0.506` at `D_obs = 64` and `+0.319 / -0.045` at `D_obs = 192`),
   whereas latent-only `gramreg` reaches **`+0.891` / `+0.555`** (`Ridge R^2`
   **`+0.957` / `+0.628`**) and `gramreg_preproj` reaches **`+0.935` / `+0.722`**
   (`5-Step Rollout 15-NN R^2` **`+0.921` / `+0.736`**).
2. **Scale collapse without regularization (`pred_only`):**
   Without covariance regularization, `pred_only` shrinks `Emb Std` to
   `0.0101` (`D_obs = 64`) and `0.0231` (`D_obs = 192`), degrading regularized
   linear readout (`Ridge R^2 = +0.617` vs `+0.957` for latent-only `gramreg` at
   `D_obs = 64`).
3. **Throughput & limiter:**
   - Latent-only `gramreg` operates strictly on `D_latent x D_latent` (`16 x 16`)
     `float64` `eigh`/`solve` blocks (`7.00–7.06 ms/step` on 2 CPU threads,
     **`~6x` faster** than 256-slice `SIGReg` on `2B = 1024` frames at
     `41.7–44.1 ms/step`, independent of `D_obs`).
   - `gramreg_preproj` whitens and estimates `U_ctrl` on `D_obs x D_obs`
     pre-projector features (`11.72 ms/step` at `D_obs = 64`, `38.94 ms/step`
     at `D_obs = 192`, bound by the `192 x 192` `float64` `eigh` and ridge solve).
     For `gramreg_preproj`, batch size `B` should exceed `D_pre + M` (here
     `B = 512 > 196`, leaving `N_dof = 316` residual degrees of freedom).
