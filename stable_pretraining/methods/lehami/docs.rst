Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``encoder``: Maps frames to features
- ``projector``: Maps features to positions ``q``
- ``flow``: :class:`~stable_pretraining.methods.lehami.SeparableHamiltonianFlow`
- ``lehami_loss``: :class:`~stable_pretraining.losses.LeHamiLoss`
- ``action_encoder`` (optional): Maps actions to the flow's action embedding
