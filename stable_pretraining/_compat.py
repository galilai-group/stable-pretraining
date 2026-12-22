"""Old module paths kept importable after the one-folder-per-method move.

Method-specific code used to live in shared modules (``stable_pretraining.losses.adnce``,
``stable_pretraining.callbacks.capi``, ...). It now lives in the method's folder.
The table below maps each old module path to its new home; a meta-path finder
makes ``import <old path>`` return the new module object, so imports, pickles and
checkpoints that name the old path keep working.

The table is frozen: it only lists paths that existed before the move. New
methods never add entries.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import threading

#: old module path -> new module path
MOVED_MODULES: dict[str, str] = {
    "stable_pretraining.callbacks.capi": "stable_pretraining.methods.capi.callbacks",
    "stable_pretraining.callbacks.ts2vec": "stable_pretraining.methods.ts2vec.callbacks",
    "stable_pretraining.losses.adnce": "stable_pretraining.methods.adnce.loss",
    "stable_pretraining.losses.align_uniform": "stable_pretraining.methods.align_uniform.loss",
    "stable_pretraining.losses.all4one": "stable_pretraining.methods.all4one.loss",
    "stable_pretraining.losses.bayesncl": "stable_pretraining.methods.bayesncl.loss",
    "stable_pretraining.losses.capi": "stable_pretraining.methods.capi.loss",
    "stable_pretraining.losses.costar": "stable_pretraining.methods.costar.loss",
    "stable_pretraining.losses.densecl_loss": "stable_pretraining.methods.densecl.loss",
    "stable_pretraining.losses.dim": "stable_pretraining.methods.dim.loss",
    "stable_pretraining.losses.flatnce": "stable_pretraining.methods.flatnce.loss",
    "stable_pretraining.losses.frossl": "stable_pretraining.methods.frossl.loss",
    "stable_pretraining.losses.jem": "stable_pretraining.methods.jem.loss",
    "stable_pretraining.losses.lehami": "stable_pretraining.methods.lehami.loss",
    "stable_pretraining.losses.levljepa": "stable_pretraining.methods.levljepa.loss",
    "stable_pretraining.losses.lfr": "stable_pretraining.methods.lfr.loss",
    "stable_pretraining.losses.lpjepa": "stable_pretraining.methods.lpjepa.loss",
    "stable_pretraining.losses.mmcr": "stable_pretraining.methods.mmcr.loss",
    "stable_pretraining.losses.pcl": "stable_pretraining.methods.pcl.loss",
    "stable_pretraining.losses.rcaux": "stable_pretraining.methods.rcaux.loss",
    "stable_pretraining.losses.resa": "stable_pretraining.methods.resa.loss",
    "stable_pretraining.losses.ressl": "stable_pretraining.methods.ressl.loss",
    "stable_pretraining.losses.sce": "stable_pretraining.methods.sce.loss",
    "stable_pretraining.losses.sfrik": "stable_pretraining.methods.sfrik.loss",
    "stable_pretraining.losses.simco": "stable_pretraining.methods.simco.loss",
    "stable_pretraining.losses.simdinov2": "stable_pretraining.methods.simdinov2.loss",
    "stable_pretraining.losses.ssley": "stable_pretraining.methods.ssley.loss",
    "stable_pretraining.losses.subjepa": "stable_pretraining.methods.subjepa.loss",
    "stable_pretraining.losses.ts2vec": "stable_pretraining.methods.ts2vec.loss",
    "stable_pretraining.methods.lewm_components": "stable_pretraining.methods.lewm.components",
    "stable_pretraining.methods.lewm_components.architecture": "stable_pretraining.methods.lewm.components.architecture",
    "stable_pretraining.methods.lewm_components.jepa": "stable_pretraining.methods.lewm.components.jepa",
}

#: old module path -> {name: new module path}, for names that moved out of a
#: module that still exists (e.g. one loss class out of ``losses.joint_embedding``).
MOVED_NAMES: dict[str, dict[str, str]] = {
    "stable_pretraining.callbacks": {
        "CAPIEMA": "stable_pretraining.methods.capi.callbacks",
        "TS2VecAveraging": "stable_pretraining.methods.ts2vec.callbacks",
    },
    "stable_pretraining.forward": {
        "_all4one_train_step": "stable_pretraining.methods.all4one.forward",
        "_bayesncl_objective": "stable_pretraining.methods.bayesncl.forward",
        "_cmc_bidirectional_loss": "stable_pretraining.methods.cmc.forward",
        "_costar_encode": "stable_pretraining.methods.costar.forward",
        "_costar_ssl": "stable_pretraining.methods.costar.forward",
        "_diet_index_loss": "stable_pretraining.methods.diet.forward",
        "_find_nearest_neighbors": "stable_pretraining.methods.nnclr.forward",
        "_flip_image": "stable_pretraining.methods.flip.forward",
        "_flip_loss": "stable_pretraining.methods.flip.forward",
        "_flip_text": "stable_pretraining.methods.flip.forward",
        "_gather_pcl_keys": "stable_pretraining.methods.pcl.forward",
        "_iwm_all_idx": "stable_pretraining.methods.iwm.forward",
        "_iwm_embed": "stable_pretraining.methods.iwm.forward",
        "_iwm_encode": "stable_pretraining.methods.iwm.forward",
        "_iwm_step": "stable_pretraining.methods.iwm.forward",
        "_jem_features": "stable_pretraining.methods.jem.forward",
        "_jem_mask": "stable_pretraining.methods.jem.forward",
        "_lambda_jepa_invariance": "stable_pretraining.methods.lambda_jepa.forward",
        "_lehami_objective": "stable_pretraining.methods.lehami.forward",
        "_mec_lambda_inv_scale": "stable_pretraining.methods.mec.forward",
        "_msf_enqueue": "stable_pretraining.methods.msf.forward",
        "_pooled_embedding": "stable_pretraining.methods.siglip.forward",
        "_rotate_batch": "stable_pretraining.methods.rotnet.forward",
        "_rotnet_step": "stable_pretraining.methods.rotnet.forward",
        "_sacreg_generator": "stable_pretraining.methods.lambda_jepa.forward",
        "_sce_step": "stable_pretraining.methods.sce.forward",
        "_ts2vec_crops": "stable_pretraining.methods.ts2vec.forward",
        "select_prototypes": "stable_pretraining.methods.pcl.loss",
        "straight_through_gate": "stable_pretraining.methods.bayesncl.loss",
    },
    "stable_pretraining.losses.joint_embedding": {
        "CPLearnLoss": "stable_pretraining.methods.cplearn.loss",
        "CorInfoMaxLoss": "stable_pretraining.methods.corinfomax.loss",
        "DCLLoss": "stable_pretraining.methods.dcl.loss",
        "HCLLoss": "stable_pretraining.methods.hcl.loss",
        "MECLoss": "stable_pretraining.methods.mec.loss",
        "MSFLoss": "stable_pretraining.methods.msf.loss",
        "PVCLoss": "stable_pretraining.methods.poly_view.loss",
        "RINCELoss": "stable_pretraining.methods.rince.loss",
        "SACRegLoss": "stable_pretraining.methods.lambda_jepa.loss",
        "SufficientStatisticsLoss": "stable_pretraining.methods.poly_view.loss",
        "TWISTLoss": "stable_pretraining.methods.twist.loss",
        "VIbCRegLoss": "stable_pretraining.methods.vibcreg.loss",
        "_PolyViewLoss": "stable_pretraining.methods.poly_view.loss",
        "_entropy_of_global_mean": "stable_pretraining.methods.twist.loss",
        "_kl_divergence": "stable_pretraining.methods.twist.loss",
        "_mean_entropy": "stable_pretraining.methods.twist.loss",
        "_safe_normalize": "stable_pretraining.methods.mec.loss",
    },
}


#: Serialises the lazy imports behind the package ``__getattr__`` hooks, so that
#: threads touching e.g. ``stable_pretraining.SimCLR`` for the first time at the
#: same moment do not import the same modules concurrently.
IMPORT_LOCK = threading.RLock()


def moved_names_getattr(module_name: str):
    """Build a PEP 562 ``__getattr__`` resolving what moved out of ``module_name``.

    That is a name listed in :data:`MOVED_NAMES` for the module, or a submodule
    listed in :data:`MOVED_MODULES` (``stable_pretraining.losses.adnce`` used to
    be an attribute of ``stable_pretraining.losses`` once imported).
    """

    def __getattr__(name: str):
        target = MOVED_NAMES.get(module_name, {}).get(name)
        with IMPORT_LOCK:
            if target is not None:
                return getattr(importlib.import_module(target), name)
            if f"{module_name}.{name}" in MOVED_MODULES:
                return importlib.import_module(f"{module_name}.{name}")
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self._target = target
        self._original_spec = None

    def create_module(self, spec):
        module = importlib.import_module(self._target)
        self._original_spec = module.__spec__
        return module

    def exec_module(self, module):
        # The target module is already executed. The import system has just
        # pointed ``module.__spec__`` at the alias spec; restore the real one so
        # the module keeps its true identity (reload, pickling, introspection).
        module.__spec__ = self._original_spec


class _MovedModuleFinder(importlib.abc.MetaPathFinder):
    """Resolve old module paths listed in :data:`MOVED_MODULES`."""

    def find_spec(self, fullname, path=None, target=None):
        new = MOVED_MODULES.get(fullname)
        if new is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


_FINDER = _MovedModuleFinder()


def install() -> None:
    """Register the finder once (idempotent).

    It goes first on ``sys.meta_path``: an old path such as
    ``methods.lewm_components.architecture`` is a submodule of an aliased package
    whose ``__path__`` is the new folder, so the default path finder would
    otherwise load the file a second time under the old name.
    """
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
