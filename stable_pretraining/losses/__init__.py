"""SSL Losses.

This module provides various self-supervised learning loss functions organized by category:
- DINO losses: Self-distillation methods (DINOLoss, iBOTPatchLoss)
- Joint embedding losses: Contrastive and non-contrastive methods (BYOL, VICReg, Barlow Twins, SimCLR, CPLearn)
- Joint embedding losses: Contrastive and non-contrastive methods (BYOL, VICReg, Barlow Twins, SimCLR, SACReg)
- Deep InfoMax losses: Local mutual information maximization (LocalDIMLoss, DIMPriorLoss)
- Joint embedding losses: Contrastive and non-contrastive methods (BYOL, VICReg, Barlow Twins, SimCLR)
- Joint embedding losses: Contrastive and non-contrastive methods (BYOL, VICReg, Barlow Twins, SimCLR, TWIST)
- Joint embedding losses: Contrastive and non-contrastive methods (BYOL, VICReg, Barlow Twins, SimCLR, ReSA)
- Reconstruction losses: Masked prediction methods (MAE)
- Utilities: Helper functions (sinkhorn_knopp, off_diagonal, NegativeCosineSimilarity)
"""

# DINO self-distillation losses
from .dino import DINOv1Loss, DINOv2Loss, iBOTPatchLoss
from .frossl import FroSSLLoss

# CAPI masked cluster prediction
from .capi import CAPILoss
from .flatnce import FlatNCELoss

# Deep InfoMax losses
from .dim import DIMPriorLoss, LocalDIMLoss

# JEM patch-level alignment and regularizers
from .jem import JEMLoss

# Joint embedding losses
from .costar import COSTARLoss
from .bayesncl import BayesNCLLoss
from .adnce import ADNCELoss
from .all4one import All4OneLoss
from .align_uniform import AlignUniformLoss
from .joint_embedding import (
    BYOLLoss,
    CorInfoMaxLoss,
    MSFLoss,
    MECLoss,
    VICRegLoss,
    VIbCRegLoss,
    BarlowTwinsLoss,
    NTXEntLoss,
    HCLLoss,
    DCLLoss,
    PVCLoss,
    SufficientStatisticsLoss,
    SwAVLoss,
    CPLearnLoss,
    SACRegLoss,
    TWISTLoss,
    RINCELoss,
)
from .subjepa import SubJEPALoss

from .spectral import SpectralContrastiveLoss

# Rectified distribution matching
from .lpjepa import RDMReg, SlicedWassersteinDistance
from .sce import SCELoss
from .lfr import BatchwiseBarlowTwinsLoss

from .ssley import SSLEYLoss

from .sfrik import SFRIKLoss
from .pcl import ProtoNCELoss

# Representation Self-Assignment loss
from .resa import ReSALoss

# DenseCL loss
from .densecl_loss import DenseCLLoss

# Multimodal losses
from .multimodal import CLIPLoss, SigLIPLoss

# World-model losses
from .lehami import LeHamiLoss
from .mmcr import MMCRLoss
from .levljepa import LeVLJEPALoss
from .simco import SimCoLoss

# Reconstruction losses
from .reconstruction import mae, MAELoss

# World model losses
from .world_model import LeWMLoss

# SimDINOv2
from .simdinov2 import SimDINOv2Loss

# ReSSL loss
from .ressl import ReSSLLoss

# Time-series losses
from .ts2vec import TS2VecLoss

# Latent world-model losses
from .rcaux import BudgetConditionedReachabilityHead, RCauxLoss

# Utilities
from .utils import (
    sinkhorn_knopp,
    off_diagonal,
    NegativeCosineSimilarity,
    VCRegLoss,
)

__all__ = [
    # CAPI
    "CAPILoss",
    # DINO
    "DINOv1Loss",
    "DINOv2Loss",
    "iBOTPatchLoss",
    "FroSSLLoss",
    # Deep InfoMax
    "DIMPriorLoss",
    "LocalDIMLoss",
    # JEM
    "JEMLoss",
    # Joint embedding
    "COSTARLoss",
    "BayesNCLLoss",
    "SSLEYLoss",
    "ADNCELoss",
    "All4OneLoss",
    "AlignUniformLoss",
    "BYOLLoss",
    "CorInfoMaxLoss",
    "MSFLoss",
    "MECLoss",
    "VICRegLoss",
    "VIbCRegLoss",
    "SFRIKLoss",
    "BarlowTwinsLoss",
    "BatchwiseBarlowTwinsLoss",
    "NTXEntLoss",
    "SCELoss",
    "HCLLoss",
    "FlatNCELoss",
    "DCLLoss",
    "PVCLoss",
    "SufficientStatisticsLoss",
    "SwAVLoss",
    "SpectralContrastiveLoss",
    "CPLearnLoss",
    "SACRegLoss",
    "TWISTLoss",
    "ProtoNCELoss",
    # ReSA
    "ReSALoss",
    "CLIPLoss",
    "SigLIPLoss",
    # Rectified distribution matching
    "RDMReg",
    "SlicedWassersteinDistance",
    "SubJEPALoss",
    # World models
    "LeHamiLoss",
    "MMCRLoss",
    "LeVLJEPALoss",
    "SimCoLoss",
    "RINCELoss",
    # DenseCL
    "DenseCLLoss",
    # Reconstruction
    "mae",
    "MAELoss",
    # World model
    "LeWMLoss",
    # SimDINOv2
    "SimDINOv2Loss",
    # Time series
    "TS2VecLoss",
    # Latent world models
    "BudgetConditionedReachabilityHead",
    "RCauxLoss",
    # Utils
    "sinkhorn_knopp",
    "off_diagonal",
    "NegativeCosineSimilarity",
    "VCRegLoss",
    # ReSSL
    "ReSSLLoss",
]
