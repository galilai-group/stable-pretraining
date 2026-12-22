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
