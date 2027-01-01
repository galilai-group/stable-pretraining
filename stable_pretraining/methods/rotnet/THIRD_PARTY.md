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
