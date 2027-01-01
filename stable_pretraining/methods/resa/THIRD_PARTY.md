## ReSA reference implementation

`stable_pretraining/tests/methods/resa/test_resa.py` contains a single-process reduction of
the ReSA loss and Sinkhorn-Knopp normalization from
[winci-ai/resa_cifar](https://github.com/winci-ai/resa_cifar) (`method/base.py` and
`method/resa.py`), commit `bc5d70a48ed9`, distributed under Apache-2.0 (Copyright
(c) Winci). The tests use it only as a reference to check that `ReSALoss` matches
the official loss and gradients. The full license is in
`stable_pretraining/tests/unit/licenses/RESA_CIFAR_LICENSE`. Tests are not included
in built distributions.
