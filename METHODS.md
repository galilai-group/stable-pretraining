# Methods

Full catalog of all SSL methods in `stable-pretraining`.

Methods come in two forms:

- **Forward functions** (`stable_pretraining/forward.py`) — stateless functions used with `spt.Module`. You compose them with a backbone, loss, and callbacks yourself. Best for custom experiments.
- **Method classes** (`stable_pretraining/methods/`) — full `LightningModule` implementations with the backbone, loss, and optimizer pre-wired. Best for reproducing published results quickly.

---

## Complete Method Table

`TeacherStudent†` in the callbacks column means the method requires `TeacherStudentCallback` when using the forward-function approach (EMA teacher updates). Method classes handle this internally.

| Method | Forward fn | Method class | Loss class(es) | Key callbacks | Paper |
|--------|-----------|--------------|----------------|---------------|-------|
| Supervised | `supervised` | — | any | — | — |
| MMCR | `mmcr` | `MMCR` | `MMCRLoss` | — | [Yerxa et al., 2023](https://arxiv.org/abs/2303.03307) |
| SimCLR | `simclr` | `SimCLR` | `NTXEntLoss` | — | [Chen et al., 2020](https://arxiv.org/abs/2002.05709) |
| DirectCLR | `directclr` | `DirectCLR` | `CLIPLoss` | — | [Jing et al., 2022](https://arxiv.org/abs/2110.09348) |
| FLIP | `flip` | `FLIP` | `CLIPLoss` | — | [Li et al., 2023](https://arxiv.org/abs/2212.00794) |
| FlatNCE | `flatnce` | `FlatNCE` | `FlatNCELoss` | — | [Chen et al., 2021](https://arxiv.org/abs/2107.01152) |
| BayesNCL | `bayesncl` | `BayesNCL` | `BayesNCLLoss` | — | [Cui et al., 2026](https://arxiv.org/abs/2605.28441) |
| ADNCE | `adnce` | `ADNCE` | `ADNCELoss` | — | [Wu et al., 2023](https://arxiv.org/abs/2310.11048) |
| RINCE | `simclr` | `RINCE` | `RINCELoss` | — | [Chuang et al., 2022](https://arxiv.org/abs/2201.04309) |
| DCL | `dcl` | `DCL` | `DCLLoss` | — | [Yeh et al., 2022](https://arxiv.org/abs/2110.06848) |
| HCL | `simclr` | `HCL` | `HCLLoss` | — | [Robinson et al., 2021](https://arxiv.org/abs/2010.04592) |
| Poly-View | `poly_view` | `PolyView` | `PVCLoss`, `SufficientStatisticsLoss` | — | [Shidani et al., 2024](https://arxiv.org/abs/2403.05490) |
| SCE | `sce` | `SCE` | `SCELoss` | `TeacherStudent†` | [Denize et al., 2023](https://arxiv.org/abs/2111.14585) |
| SpectralCL | `spectral` | `SpectralCL` | `SpectralContrastiveLoss` | — | [HaoChen et al., 2021](https://arxiv.org/abs/2106.04156) |
| Alignment & Uniformity | `align_uniform` | `AlignUniform` | `AlignUniformLoss` | — | [Wang & Isola, 2020](https://arxiv.org/abs/2005.10242) |
| BYOL | `byol` | `BYOL` | `BYOLLoss` | `TeacherStudent†` | [Grill et al., 2020](https://arxiv.org/abs/2006.07733) |
| DirectPred | `directpred` | `DirectPred` | `BYOLLoss` | `TeacherStudent†` | [Tian et al., 2021](https://arxiv.org/abs/2102.06810) |
| COSTAR | `costar` | `COSTAR` | `COSTARLoss` | `TeacherStudent†` | [Meng et al., 2023](https://arxiv.org/abs/2311.00886) |
| Local DIM (JSD) | `local_dim` | `LocalDIM` | `LocalDIMLoss`, `DIMPriorLoss` | — | [Hjelm et al., 2019](https://arxiv.org/abs/1808.06670) |
| SSL-EY | `ssley` | `SSLEY` | `SSLEYLoss` | — | [Chapman et al., 2024](https://arxiv.org/abs/2310.01012) |
| MSF | `msf` | `MSF` | `MSFLoss` | `TeacherStudent†` | [Koohpayegani et al., 2021](https://arxiv.org/abs/2105.07269) |
| MEC | `mec` | `MEC` | `MECLoss` | `TeacherStudent†` | [Liu et al., 2022](https://arxiv.org/abs/2210.11464) |
| VICReg | `vicreg` | `VICReg` | `VICRegLoss` | — | [Bardes et al., 2022](https://arxiv.org/abs/2105.04906) |
| FroSSL | `frossl` | `FroSSL` | `FroSSLLoss` | — | [Skean et al., 2024](https://arxiv.org/abs/2310.02903) |
| VIbCReg | `vibcreg` | `VIbCReg` | `VIbCRegLoss` | — | [Lee & Aune, 2021](https://arxiv.org/abs/2109.00783) |
| CorInfoMax | `corinfomax` | `CorInfoMax` | `CorInfoMaxLoss` | — | [Ozsoy et al., 2022](https://arxiv.org/abs/2209.07999) |
| Barlow Twins | `barlow_twins` | `BarlowTwins` | `BarlowTwinsLoss` | — | [Zbontar et al., 2021](https://arxiv.org/abs/2103.03230) |
| LFR | `lfr` | `LFR` | `BatchwiseBarlowTwinsLoss` | — | [Sui et al., 2024](https://arxiv.org/abs/2310.07756) |
| SimCo | `simco` | `SimCo` | `SimCoLoss` | — | [Zhang et al., 2022](https://arxiv.org/abs/2203.17248) |
| SwAV | `swav` | `SwAV` | `SwAVLoss` | `OnlineQueue` | [Caron et al., 2020](https://arxiv.org/abs/2006.09882) |
| CPLearn | `cplearn` | `CPLearn` | `CPLearnLoss` | — | [Sansone et al., 2025](https://arxiv.org/abs/2410.04959) |
| Sub-JEPA | `subjepa` | `SubJEPA` | `SubJEPALoss` | — | [Zhao et al., 2026](https://arxiv.org/abs/2605.09241) |
| TWIST | `twist` | `TWIST` | `TWISTLoss` | — | [Wang et al., 2021](https://arxiv.org/abs/2110.07402) |
| NNCLR | `nnclr` | `NNCLR` | `NTXEntLoss` | `OnlineQueue` | [Dwibedi et al., 2021](https://arxiv.org/abs/2104.14548) |
| CMC | `cmc` | `CMC` | `CLIPLoss` | — | [Tian et al., 2020](https://arxiv.org/abs/1906.05849) |
| All4One | `all4one` | `All4One` | `All4OneLoss` | `TeacherStudent†` | [Estepa et al., 2023](https://arxiv.org/abs/2303.09417) |
| ReSA | `resa` | `ReSA` | `ReSALoss` | `TeacherStudent†` | [Weng et al., 2025](https://arxiv.org/abs/2501.18452) |
| DenseCL | `densecl` | `DenseCL` | `DenseCLLoss` | `OnlineQueue` | [Wang et al., 2021](https://arxiv.org/abs/2011.09157) |
| DINO | `dino` | `DINO` | `DINOv1Loss` | `TeacherStudent†` | [Caron et al., 2021](https://arxiv.org/abs/2104.14294) |
| DINOv2 | `dinov2` | `DINOv2` | `DINOv2Loss`, `iBOTPatchLoss` | `TeacherStudent†` | [Oquab et al., 2024](https://arxiv.org/abs/2304.07193) |
| SimDINOv2 | `simdinov2` | `SimDINOv2` | `SimDINOv2Loss` | `TeacherStudent†` | [Wu et al., 2025](https://arxiv.org/abs/2502.10385) |
| SigLIP | `siglip` | `SigLIP` | `SigLIPLoss` | — | [Zhai et al., 2023](https://arxiv.org/abs/2303.15343) |
| CAPI | `capi` | `CAPI` | `CAPILoss` | `CAPIEMA` (automatic for method class) | [Darcet et al., 2025](https://arxiv.org/abs/2502.08769) |
| Point-JEPA | `point_jepa` | `PointJEPA` | — | `TeacherStudent†` | [Saito et al., 2025](https://arxiv.org/abs/2404.16432) |
| LeHami | `lehami` | `LeHami` | `LeHamiLoss` | — | [Yalovetzky et al., 2026](https://arxiv.org/abs/2610.15267) |
| IWM | `iwm` | `IWM` | — | `TeacherStudent†` | [Garrido et al., 2024](https://arxiv.org/abs/2403.00504) |
| λ-JEPA | `lambda_jepa` | `LambdaJEPA` | `SACRegLoss` | `TeacherStudent†` | [Demirel et al., 2026](https://arxiv.org/abs/2609.35288) |
| Rectified LpJEPA | `lpjepa` | `LpJEPA` | `RDMReg`, `SlicedWassersteinDistance` | — | [Kuang et al., 2026](https://arxiv.org/abs/2602.01456) |
| LeWM | `lewm` | `LeWM` | `LeWMLoss` | — | [Maes et al., 2026](https://arxiv.org/abs/2603.19312) |
| LeVLJEPA | `levljepa` | `LeVLJEPA` | `LeVLJEPALoss` | — | [Kuhn et al., 2026](https://arxiv.org/abs/2607.00784) |
| [SFRIK](docs/source/guides/sfrik.md) | `sfrik` | `SFRIK` | `SFRIKLoss` | — | [Zheng et al., 2023](https://arxiv.org/abs/2208.00789) |
| JEM | `jem` | `JEM` | `JEMLoss` | `TeacherStudent†` | [Seitzer et al., 2026](https://arxiv.org/abs/2610.10013) |
| ReSSL | `ressl` | `ReSSL` | `ReSSLLoss` | `TeacherStudent†` | [Zheng et al., 2021](https://arxiv.org/abs/2107.09282) |
| EquiMod | `equimod` | `EquiMod` | `NTXEntLoss` | — | [Devillers & Lefort, 2023](https://arxiv.org/abs/2211.01244) |
| TS2Vec | `ts2vec` | `TS2Vec` | `TS2VecLoss` | `TS2VecAveraging` | [Yue et al., 2022](https://arxiv.org/abs/2106.10466) |
| DIET | `diet` | `DIET` | cross-entropy | — | [Balestriero, 2023](https://arxiv.org/abs/2302.10260) |
| RC-aux | `rcaux` | `RCaux` | `RCauxLoss` | — | [Li et al., 2026](https://arxiv.org/abs/2605.07278) |
| PCL | `pcl` | `PCL` | `ProtoNCELoss` (plus instance InfoNCE) | `TeacherStudent†`, `PCLClusteringCallback` | [Li et al., 2021](https://arxiv.org/abs/2005.04966) |
| RotNet | `rotnet` | `RotNet` | cross-entropy | — | [Gidaris et al., 2018](https://arxiv.org/abs/1803.07728) |
| BEiT | — | `BEiT` | — | — | [Bao et al., 2022](https://arxiv.org/abs/2106.08254) |
| CMAE | — | `CMAE` | — | — | [Huang et al., 2023](https://arxiv.org/abs/2207.13532) |
| CrossMAE | — | `CrossMAE` | — | — | [Fu et al., 2025](https://arxiv.org/abs/2401.14391) |
| Data2Vec | — | `Data2Vec` | — | `TeacherStudent†` | [Baevski et al., 2022](https://arxiv.org/abs/2202.03555) |
| DINOv3 | — | `DINOv3` | `DINOv2Loss` | `TeacherStudent†` | [Siméoni et al., 2025](https://arxiv.org/abs/2309.16588) |
| iBOT | — | `iBOT` | `DINOv1Loss`, `iBOTPatchLoss` | `TeacherStudent†` | [Zhou et al., 2022](https://arxiv.org/abs/2111.07832) |
| iGPT | — | `iGPT` | — | — | [El-Nouby et al., 2024](https://arxiv.org/abs/2401.08541) |
| IJEPA | — | `IJEPA` | — | — | [Assran et al., 2023](https://arxiv.org/abs/2301.08243) |
| LeJEPA | — | `LeJEPA` | — | — | [Balestriero & LeCun, 2025](https://arxiv.org/abs/2511.08544) |
| MAE | — | `MAE` | `MAELoss` | — | [He et al., 2022](https://arxiv.org/abs/2111.06377) |
| MaskFeat | — | `MaskFeat` | — | — | [Wei et al., 2022](https://arxiv.org/abs/2112.09133) |
| MIMRefiner | — | `MIMRefiner` | `DINOv1Loss`, `iBOTPatchLoss` | — | [Lehner et al., 2024](https://arxiv.org/abs/2402.10093) |
| MoCov2 | — | `MoCov2` | `NTXEntLoss` | — | [Chen et al., 2020](https://arxiv.org/abs/2003.04297) |
| MoCov3 | — | `MoCov3` | `NTXEntLoss` | — | [Chen et al., 2021](https://arxiv.org/abs/2104.02057) |
| MSN | — | `MSN` | — | — | [Assran et al., 2022](https://arxiv.org/abs/2204.07141) |
| NEPA | — | `NEPA` | — | — | — |
| PIRL | — | `PIRL` | — | — | [Misra & van der Maaten, 2020](https://arxiv.org/abs/1912.01991) |
| PMSN | — | `PMSN` | — | — | [Assran et al., 2023](https://arxiv.org/abs/2210.07277) |
| SALT | — | `SALT` | — | — | [Li et al., 2025](https://arxiv.org/pdf/2509.24317) |
| SimMIM | — | `SimMIM` | — | — | [Xie et al., 2022](https://arxiv.org/abs/2111.09886) |
| SimSiam | — | `SimSiam` | — | — | [Chen & He, 2021](https://arxiv.org/abs/2011.10566) |
| TiCO | — | `TiCO` | — | — | [Zhu et al., 2022](https://arxiv.org/abs/2206.10698) |
| VICRegL | — | `VICRegL` | `VICRegLoss` | — | [Bardes et al., 2022](https://arxiv.org/abs/2210.01571) |
| VISReg | — | `VISReg` | — | — | [Wu et al., 2026](https://arxiv.org/abs/2606.02572) |
| WMSE | — | `WMSE` | — | — | [Ermolov et al., 2021](https://arxiv.org/abs/2007.06346) |

---

## Using Forward Functions

Forward functions are stateless and work with `spt.Module`. You own the backbone, loss, and callbacks.

```python
from stable_pretraining import Module
from stable_pretraining.forward import simclr
from stable_pretraining.losses import NTXEntLoss
from stable_pretraining.backbone import from_torchvision

module = Module(
    forward=simclr,
    backbone=from_torchvision("resnet50"),
    projector=...,
    simclr_loss=NTXEntLoss(temperature=0.1),
)
```

All forward functions are importable from `stable_pretraining.forward`. They can also be
referenced by dotted path in YAML configs:

```yaml
module:
  _target_: stable_pretraining.Module
  forward: stable_pretraining.forward.simclr
```

---

## Using Method Classes

Method classes are full `LightningModule` subclasses. All are importable from
`stable_pretraining.methods`:

```python
from stable_pretraining.methods import SimCLR, BYOL, DINO, MAE

model = SimCLR(backbone=backbone, projector=projector, temperature=0.1)
```

Each method file (`stable_pretraining/methods/{method}.py`) contains a runnable example
config in its module docstring.

---

## Loss Classes

All loss classes are importable from `stable_pretraining.losses`:

| Loss | Methods that use it |
|------|-------------------|
| `MMCRLoss` | MMCR |
| `NTXEntLoss` | SimCLR, NNCLR, MoCov2, MoCov3 |
| `SpectralContrastiveLoss` | SpectralCL |
| `HCLLoss` | HCL |
| `FlatNCELoss` | FlatNCE |
| `NTXEntLoss` | SimCLR, NNCLR, MoCov2, MoCov3, BayesNCL |
| `ADNCELoss` | ADNCE |
| `NTXEntLoss` | SimCLR, NNCLR, MoCov2, MoCov3, EquiMod |
| `AlignUniformLoss` | Alignment & Uniformity |
| `BYOLLoss` | BYOL, DirectPred |
| `BayesNCLLoss` | BayesNCL |
| `SSLEYLoss` | SSL-EY |
| `MSFLoss` | MSF |
| `MECLoss` | MEC |
| `All4OneLoss` | All4One |
| `VICRegLoss` | VICReg, VICRegL |
| `RDMReg` | Rectified LpJEPA |
| `SlicedWassersteinDistance` | Rectified LpJEPA (used by `RDMReg`) |
| `VIbCRegLoss` | VIbCReg |
| `CorInfoMaxLoss` | CorInfoMax |
| `SFRIKLoss` | SFRIK |
| `BarlowTwinsLoss` | Barlow Twins |
| `SwAVLoss` | SwAV |
| `CPLearnLoss` | CPLearn |
| `SubJEPALoss` | Sub-JEPA (action-conditioned latent world model) |
| `SACRegLoss` | λ-JEPA |
| `TWISTLoss` | TWIST |
| `ReSALoss` | ReSA |
| `DINOv1Loss` | DINO, iBOT, MIMRefiner |
| `DINOv2Loss` | DINOv2, DINOv3 |
| `iBOTPatchLoss` | DINOv2, iBOT, MIMRefiner |
| `SimDINOv2Loss` | SimDINOv2 |
| `JEMLoss` | JEM |
| `MAELoss` | MAE |
| `LocalDIMLoss` | Local DIM |
| `DIMPriorLoss` | Local DIM (optional prior matching) |
| `ReSSLLoss` | ReSSL |
| `ProtoNCELoss` | PCL |
| `DenseCLLoss` | DenseCL |
| `CLIPLoss` | Multimodal CLIP-style objectives |
| `SigLIPLoss` | SigLIP |
| `CLIPLoss` | CLIP and DirectCLR |
| `CLIPLoss` | FLIP, multimodal CLIP-style objectives |
| `CLIPLoss` | Multimodal CLIP-style objectives, CMC |
| `LeHamiLoss` | LeHami |
| `LeVLJEPALoss` | LeVLJEPA |
| `RCauxLoss` | RC-aux latent world models |
| `NegativeCosineSimilarity` | SimSiam, general use |
| `LeWMLoss` | LeWM |
| `SCELoss` | SCE |
| `DCLLoss` | DCL |
| `TS2VecLoss` | TS2Vec |
| `PVCLoss` | Poly-View |
| `SufficientStatisticsLoss` | Poly-View |
