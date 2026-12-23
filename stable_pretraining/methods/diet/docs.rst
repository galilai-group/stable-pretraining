Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``index_classifier``: Bias-free linear classifier with one output per training example
- ``num_samples``: Number of training examples / index classes
- ``label_smoothing``: Cross-entropy label-smoothing value

**Input batch:** ``image`` and, during training, stable ``sample_idx``; ``label`` is
passed through for downstream evaluation callbacks.

Usage notes
~~~~~~~~~~~

DIET learns representations by predicting the stable dataset index assigned to
each training example, using semantic labels only for downstream probes.
