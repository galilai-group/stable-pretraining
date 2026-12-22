"""PCL: Prototypical Contrastive Learning of Unsupervised Representations.

Li, Zhou, Xiong, Hoi, ICLR 2021. https://arxiv.org/abs/2005.04966

Example::

    import stable_pretraining as spt

    model = spt.methods.PCL(encoder_name="resnet18", low_resolution=True)
    clustering = spt.methods.PCLClusteringCallback(cluster_loader, num_clusters=100)
"""

from .callbacks import (  # noqa: F401  (legacy names of stable_pretraining.methods.pcl)
    PCLClusteringCallback,
    estimate_concentrations,
    extract_clustering_features,
    kmeans,
)
from .forward import pcl
from .loss import ProtoNCELoss
from .method import PCL, PCLClusteringState, PCLOutput  # noqa: F401

__all__ = ["PCL", "PCLClusteringCallback", "PCLOutput", "ProtoNCELoss", "pcl"]
