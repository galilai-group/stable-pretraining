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
