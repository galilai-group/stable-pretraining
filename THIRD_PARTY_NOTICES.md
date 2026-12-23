# Third-party components

<!-- BEGIN GENERATED: method notices (python -m stable_pretraining._generate) -->
## CAPI

The CAPI backbone, loss, prediction head, and schedules adapt code from
[facebookresearch/capi](https://github.com/facebookresearch/capi), commit
`98b4fa17ee8eec8810c17022df9a27a44845368b`, distributed under Apache-2.0.
The full license is in `stable_pretraining/backbone/licenses/CAPI-Apache-2.0.txt`
and is included in built distributions. Adaptations integrate the dict-based
Module API, separate student/clustering optimizers, checkpointed EMA progress,
and reduced-precision and rectangular-grid handling.

## HCL

`official_hcl_criterion` in `stable_pretraining/tests/methods/hcl/test_hcl.py` (a test
reference, not shipped in the package) is adapted from `criterion(...,
estimator="hard")` in `image/main.py` of
[joshr17/HCL](https://github.com/joshr17/HCL), Copyright (c) 2020 Josh Robinson,
distributed under the MIT License. Changes: inputs are L2-normalised inside the
function, the temperature is an argument, and the negative mask is built inline.

## LeHami

`stable_pretraining/methods/lehami/modules.py` adapts the Savitzky-Golay momentum
stencils (`lehami/models/lehami/derivative.py`) and the separable-Hamiltonian
leapfrog step (`lehami/models/lehami/ham_flow.py`) from
[rominay/LeHami](https://github.com/rominay/LeHami), distributed under
Apache-2.0 with the notice "LeHami: Symplectic Latent Dynamics Toward
Long-Horizon Rollouts in World Models. Copyright 2026 Romina Yalovetzky,
Randall Balestriero, and Yann LeCun." The full license is in
`stable_pretraining/methods/lehami/NOTICE` and is included in built
distributions. The rest of stable-pretraining retains its MIT license.

## LeWorldModel

`stable_pretraining/methods/lewm/components/architecture.py` and
`stable_pretraining/methods/lewm/components/jepa.py` adapt `module.py` and
`jepa.py` from [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm), commit
`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`, Copyright (c) 2026 Lucas Maes,
distributed under the MIT License. The full license is in
`stable_pretraining/methods/lewm/components/LICENSE` and is included in built
distributions.

Changes include native reshapes instead of `einops`, an encoder that may be a
HuggingFace ViT or any image-to-feature module, and the pre-projector encoder
features exposed as `encoder_emb`.

## Deep InfoMax (DIM)

`stable_pretraining/backbone/dim.py` (`DIMEmbedding`, after `MI1x1ConvNet`),
`stable_pretraining/methods/dim/loss.py` (the Jensen-Shannon local loss and the
contrastive gradient penalty of the prior discriminator) and the reference
loss port in `stable_pretraining/tests/methods/dim/test_dim.py` adapt code from
[rdevon/DIM](https://github.com/rdevon/DIM), commit
`bac4765a8126746675f517c7bfa1b04b88044d51`, Copyright (c) 2018, Devon Hjelm,
distributed under the BSD 3-Clause License. The full license is in
`stable_pretraining/backbone/licenses/DIM_LICENSE` and is included in built
distributions.

## MEC

The MEC objective in `stable_pretraining/methods/mec/loss.py`
(`MECLoss`) and the reference loss used in
`stable_pretraining/tests/methods/mec/test_mec.py` and
`stable_pretraining/tests/methods/mec/test_mec_loss.py` follow `loss_func` of the
official implementation, [xinliu20/MEC](https://github.com/xinliu20/MEC)
(`main_pretrain.py`), distributed under the MIT License:

```
MIT License

Copyright (c) 2022 xinliu20

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MMCR

The MMCR objective and reference-comparison tests follow
[ThomasYerxa/mmcr](https://github.com/ThomasYerxa/mmcr), commit
`db5a25caca93a55583fba5f9647f6eb36fca2efe`, especially
`mmcr/cifar_stl/loss_mmcr.py`. The integration adds an explicit `[B, V, D]`
contract, input checks, FP32-or-higher spectral operations, differentiable
distributed gathering, and the Module/Manager training interface.

MIT License

Copyright (c) 2024 Thomas Yerxa

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## RC-aux

`stable_pretraining/methods/rcaux/loss.py` follows the reachability head
(`ReachabilityHead`: LayerNorm + SiLU MLP over source, goal, absolute
difference, product and a learned budget embedding), the class-balanced
reachability BCE and the floored planner multiplier of the official RC-aux
code, [Guang000/RC-aux](https://github.com/Guang000/RC-aux) (`module.py`,
`rcaux.py`, `jepa.py`), distributed under the MIT license
(Copyright (c) 2026 Lucas Maes). The pair construction, predicted-source pairs
and module interface were written independently from the paper.

## ReSA reference implementation

`stable_pretraining/tests/methods/resa/test_resa.py` contains a single-process reduction of
the ReSA loss and Sinkhorn-Knopp normalization from
[winci-ai/resa_cifar](https://github.com/winci-ai/resa_cifar) (`method/base.py` and
`method/resa.py`), commit `bc5d70a48ed9`, distributed under Apache-2.0 (Copyright
(c) Winci). The tests use it only as a reference to check that `ReSALoss` matches
the official loss and gradients. The full license is in
`stable_pretraining/tests/unit/licenses/RESA_CIFAR_LICENSE`. Tests are not included
in built distributions.

## RotNet

`stable_pretraining/backbone/nin.py` and `benchmarks/cifar10/rotnet-nin-eval.py`
adapt the Network-in-Network architecture, the frozen-feature classifiers and
their training configurations from
[gidariss/FeatureLearningRotNet](https://github.com/gidariss/FeatureLearningRotNet),
commit `edafaba6561003292017d0a44272414356c959ff`, distributed under the MIT
license. The full license is in `stable_pretraining/backbone/licenses/ROTNET_LICENSE`
and is included in built distributions. The rest of stable-pretraining retains
its MIT license.

Changes include a rewrite for current PyTorch, `BatchNorm1d` in place of the
original `BatchNorm2d` on flat features in the fully connected classifier, and
rotations applied on-device in `forward.rotnet` instead of in the data loader.

## SimDINOv2

`stable_pretraining/methods/simdinov2/loss.py` and the patch-masking helpers in
`stable_pretraining/methods/simdinov2/forward.py` port the coding-rate loss
(`simdinov2/loss/dino_clstoken_loss.py`), the masked-patch cosine loss
(`simdinov2/loss/ibot_patch_loss.py`) and the block-masking generator and
collate logic (`simdinov2/data/masking.py`, `simdinov2/data/collate.py`) from
[RobinWu218/SimDINO](https://github.com/RobinWu218/SimDINO), commit
`8149fc4ed8ee3fd97b7bde900447414e6669e71b`, distributed under the MIT License
(Copyright (c) 2025 Ziyang Wu). Those files carry Meta Platforms, Inc. headers
from DINOv2 (facebookresearch/dinov2), licensed under Apache-2.0. The port is a
re-implementation (vectorised loss, batched bitmask masking) rather than a copy.

## TS2Vec

The TS2Vec encoder, hierarchical loss, crop sampling and SVM evaluation recipe
are adapted from
https://github.com/zhihanyue/ts2vec at commit
`b0088e14a99706c05451316dc6db8d3da9351163`.

MIT License

Copyright (c) 2022 Zhihan Yue

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
<!-- END GENERATED: method notices -->

## Jet

`stable_pretraining/backbone/jet.py` adapts the transformer conditioner and
affine-coupling architecture from [btrude/jet-pytorch](https://github.com/btrude/jet-pytorch),
commit `d71d0dcfdc8b190f9b01795fd188742ce669130d`, distributed under Apache-2.0.
The full license is in `stable_pretraining/backbone/licenses/JET_LICENSE` and is
included in built distributions. The rest of stable-pretraining retains its MIT license.

Changes include BCHW input, indexed permutations, a configurable exponential
scale with a lower floor, FP32-or-higher affine arithmetic and log determinants,
diagnostics, activation checkpointing, and checkpoint configuration validation.
This port uses its own state-dict layout; existing upstream and deepstats
checkpoints require an explicit conversion and cannot be loaded directly.

## IterNorm

`stable_pretraining.backbone.IterNorm` (`stable_pretraining/backbone/nn_modules.py`)
adapts the forward pass of the iterative-normalization layer from
[vturrisi/solo-learn](https://github.com/vturrisi/solo-learn)
(`solo/utils/whitening.py`, MIT License), which in turn derives from the reference
implementation in [huangleiBuaa/IterNorm](https://github.com/huangleiBuaa/IterNorm)
(BSD 2-Clause License). The full licenses are in
`stable_pretraining/backbone/licenses/SOLO_LEARN_LICENSE` and
`stable_pretraining/backbone/licenses/ITERNORM_LICENSE` and are included in built
distributions. Changes include gradients computed by autograd instead of a
hand-written backward pass, float32-or-higher whitening under autocast, and 2-D
inputs only.

## fast-map-dpp

The test helper `reference_fast_map_dpp` in
`stable_pretraining/tests/methods/lfr/test_lfr.py` is adapted from `dpp.py` in
[laming-chen/fast-map-dpp](https://github.com/laming-chen/fast-map-dpp)
(greedy MAP inference for determinantal point processes, Chen et al., NeurIPS
2018), distributed under Apache-2.0
(https://www.apache.org/licenses/LICENSE-2.0). It is used only as a test
reference for LFR's projector selection; the library implementation in
`stable_pretraining/methods/lfr/method.py` is written independently. Changes: wrapped
in a function with an explicit first index and fixed-length output.

## solo-learn and Lightning Bolts (SSL-EY CIFAR-10 benchmark)

`benchmarks/cifar10/ssley_reference_lars.py` and
`benchmarks/cifar10/ssley_reference_scheduler.py`, and the test oracles in
`stable_pretraining/tests/fixtures/ssley_reference/`, are copied from
[jameschapman19/solo-learn](https://github.com/jameschapman19/solo-learn),
commit `11eac929a3cfb8fe28cefa573ef87e08fcf1eb27` (MIT), which in turn copied
the LARS optimizer and warmup/cosine scheduler from
[Lightning-Universe/lightning-bolts](https://github.com/Lightning-Universe/lightning-bolts)
(Apache-2.0). Both licenses are in
`stable_pretraining/tests/fixtures/ssley_reference/` (`LICENSE-solo-learn`,
`LICENSE-lightning-bolts`). They are used only by the benchmark and tests, not
by the library.
