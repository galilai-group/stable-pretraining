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
