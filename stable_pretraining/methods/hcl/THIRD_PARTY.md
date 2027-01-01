## HCL

`official_hcl_criterion` in `stable_pretraining/tests/methods/hcl/test_hcl.py` (a test
reference, not shipped in the package) is adapted from `criterion(...,
estimator="hard")` in `image/main.py` of
[joshr17/HCL](https://github.com/joshr17/HCL), Copyright (c) 2020 Josh Robinson,
distributed under the MIT License. Changes: inputs are L2-normalised inside the
function, the temperature is an argument, and the negative mask is built inline.
