## RC-aux

`stable_pretraining/methods/rcaux/loss.py` follows the reachability head
(`ReachabilityHead`: LayerNorm + SiLU MLP over source, goal, absolute
difference, product and a learned budget embedding), the class-balanced
reachability BCE and the floored planner multiplier of the official RC-aux
code, [Guang000/RC-aux](https://github.com/Guang000/RC-aux) (`module.py`,
`rcaux.py`, `jepa.py`), distributed under the MIT license
(Copyright (c) 2026 Lucas Maes). The pair construction, predicted-source pairs
and module interface were written independently from the paper.
