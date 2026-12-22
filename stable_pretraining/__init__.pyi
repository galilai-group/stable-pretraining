# Type stub for stable_pretraining — resolves PEP 562 lazy-loaded names for
# mypy, pyright, and LSP tools (Pylance, Jedi, etc.).
#
# The runtime __init__.py defers all heavy imports via __getattr__ (PEP 562),
# which static analysers cannot follow. This stub gives them an explicit map
# from every public name to its actual type without triggering real imports.

# ---------------------------------------------------------------------------
# Imports (re-exported names)
# ---------------------------------------------------------------------------
from ._config import get_config as get_config
from ._config import set as set

# Core classes
from .manager import Manager as Manager
from .module import Module as Module
from .backbone.utils import TeacherStudentWrapper as TeacherStudentWrapper

# Callbacks
from .callbacks import CAPIEMA as CAPIEMA
from .callbacks import EarlyStopping as EarlyStopping
from .callbacks import ImageRetrieval as ImageRetrieval
from .callbacks import LiDAR as LiDAR
from .callbacks import LoggingCallback as LoggingCallback
from .callbacks import ModuleSummary as ModuleSummary
from .callbacks import OnlineKNN as OnlineKNN
from .callbacks import OnlineProbe as OnlineProbe
from .callbacks import OnlineWriter as OnlineWriter
from .callbacks import RankMe as RankMe
from .callbacks import TeacherStudentCallback as TeacherStudentCallback
from .callbacks import TrainerInfo as TrainerInfo
from .callbacks.checkpoint_sklearn import SklearnCheckpoint as SklearnCheckpoint
from .callbacks.registry import log as log
from .callbacks.registry import log_dict as log_dict

# Loggers
from .loggers import TrackioLogger as TrackioLogger
from .loggers import SwanLabLogger as SwanLabLogger

# Registry
from .registry import RegistryLogger as RegistryLogger
from .registry import open_registry as open_registry

# Method classes (most-used; full catalog: stable_pretraining.methods)
from .methods.adnce import ADNCE as ADNCE
from .methods.align_uniform import AlignUniform as AlignUniform
from .methods.all4one import All4One as All4One
from .methods.barlow_twins import BarlowTwins as BarlowTwins
from .methods.bayesncl import BayesNCL as BayesNCL
from .methods.byol import BYOL as BYOL
from .methods.capi import CAPI as CAPI
from .methods.cmc import CMC as CMC
from .methods.corinfomax import CorInfoMax as CorInfoMax
from .methods.costar import COSTAR as COSTAR
from .methods.cplearn import CPLearn as CPLearn
from .methods.dcl import DCL as DCL
from .methods.densecl import DenseCL as DenseCL
from .methods.diet import DIET as DIET
from .methods.dim import LocalDIM as LocalDIM
from .methods.dino import DINO as DINO
from .methods.dinov2 import DINOv2 as DINOv2
from .methods.directclr import DirectCLR as DirectCLR
from .methods.directpred import DirectPred as DirectPred
from .methods.equimod import EquiMod as EquiMod
from .methods.flatnce import FlatNCE as FlatNCE
from .methods.flip import FLIP as FLIP
from .methods.frossl import FroSSL as FroSSL
from .methods.hcl import HCL as HCL
from .methods.iwm import IWM as IWM
from .methods.jem import JEM as JEM
from .methods.lambda_jepa import LambdaJEPA as LambdaJEPA
from .methods.lehami import LeHami as LeHami
from .methods.levljepa import LeVLJEPA as LeVLJEPA
from .methods.lewm import LeWM as LeWM
from .methods.lfr import LFR as LFR
from .methods.lpjepa import LpJEPA as LpJEPA
from .methods.mae import MAE as MAE
from .methods.mec import MEC as MEC
from .methods.mmcr import MMCR as MMCR
from .methods.msf import MSF as MSF
from .methods.nnclr import NNCLR as NNCLR
from .methods.pcl import PCL as PCL
from .methods.point_jepa import PointJEPA as PointJEPA
from .methods.poly_view import PolyView as PolyView
from .methods.rcaux import RCaux as RCaux
from .methods.resa import ReSA as ReSA
from .methods.ressl import ReSSL as ReSSL
from .methods.rince import RINCE as RINCE
from .methods.rotnet import RotNet as RotNet
from .methods.sce import SCE as SCE
from .methods.sfrik import SFRIK as SFRIK
from .methods.siglip import SigLIP as SigLIP
from .methods.simclr import SimCLR as SimCLR
from .methods.simco import SimCo as SimCo
from .methods.simdinov2 import SimDINOv2 as SimDINOv2
from .methods.spectral_cl import SpectralCL as SpectralCL
from .methods.ssley import SSLEY as SSLEY
from .methods.subjepa import SubJEPA as SubJEPA
from .methods.swav import SwAV as SwAV
from .methods.ts2vec import TS2Vec as TS2Vec
from .methods.twist import TWIST as TWIST
from .methods.vibcreg import VIbCReg as VIbCReg
from .methods.vicreg import VICReg as VICReg

# Sub-packages (re-exported as modules)
from . import backbone as backbone
from . import callbacks as callbacks
from . import data as data
from . import forward as forward
from . import loggers as loggers
from . import losses as losses
from . import methods as methods
from . import module as module
from . import optim as optim
from . import registry as registry
from . import utils as utils

# ---------------------------------------------------------------------------
# Availability flags
# ---------------------------------------------------------------------------
SKLEARN_AVAILABLE: bool
WANDB_AVAILABLE: bool
TRACKIO_AVAILABLE: bool
SWANLAB_AVAILABLE: bool

# ---------------------------------------------------------------------------
# Package metadata
# ---------------------------------------------------------------------------
__author__: str
__license__: str
__summary__: str
__title__: str
__url__: str
__version__: str
