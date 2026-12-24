
.. toctree::
    :maxdepth: 1
    :hidden:
    :caption: Contents:

    self
    releases
    contributing
    bibliography

.. include:: ../../README.md
    :parser: myst_parser.sphinx_

.. currentmodule:: stable_pretraining

.. toctree::
    :maxdepth: 1
    :caption: Guides

    guides/quickstart
    guides/custom_images
    guides/online_evaluation
    guides/resume
    guides/jet
    guides/agents
    cache_dir
    cli
    tpu
    neuron
    amd

Method-specific guides (for example ADNCE, All4One, CPLearn, DirectCLR, FLIP,
LeVLJEPA, MMCR, SFRIK and SimCo) are on each method's page; see :doc:`api/methods`.

.. note::

   **Tutorial notebook** — ``examples/simclr_cifar10_tutorial.ipynb`` walks through data
   loading, ``Module`` construction, callback setup, and training end-to-end in under
   5 minutes. Open it with ``jupyter notebook examples/simclr_cifar10_tutorial.ipynb``.

.. toctree::
    :maxdepth: 1
    :caption: API

    api/backbone
    api/data
    api/forward
    api/losses
    api/manager
    api/methods
    api/module
    api/monitors
    api/optim
    api/registry
    api/web
