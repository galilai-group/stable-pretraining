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
