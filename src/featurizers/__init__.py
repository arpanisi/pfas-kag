"""Molecular featurization module.

Quick-start
-----------
>>> from src.featurizers import ECFPFeaturizer, ChemBERTaFeaturizer
>>> smiles = ["CC(=O)O", "c1ccccc1", "C(F)(F)(F)C(F)(F)F"]
>>> features, valid_idx = ECFPFeaturizer().featurize(smiles)
>>> features.shape
(3, 2048)

Registry
--------
Use :func:`get_featurizer` to instantiate any featurizer by name:

>>> from src.featurizers import get_featurizer
>>> feat = get_featurizer("ecfp4_2048")
>>> feat = get_featurizer("chemberta_cls")
"""

from .base import MoleculeFeaturizer

# -- descriptors --
from .descriptors import (
    EStateValuesFeaturizer,
    MordredFeaturizer,
    PaDELFeaturizer,
    RDKit2DDescriptorFeaturizer,
)

# -- fingerprints --
from .fingerprints import (
    AtomPairFeaturizer,
    AvalonFingerprintFeaturizer,
    ECFPFeaturizer,
    EStateFingerprintFeaturizer,
    FCFPFeaturizer,
    MACCSFeaturizer,
    MAP4Featurizer,
    MHFPFeaturizer,
    PatternFingerprintFeaturizer,
    RDKitFingerprintFeaturizer,
    TopologicalTorsionFeaturizer,
)

# -- language models --
from .language_models import (
    ChemBERTaFeaturizer,
    Mol2VecFeaturizer,
    MoLFormerFeaturizer,
    SMOLEBERTFeaturizer,
)

__all__ = [
    # base
    "MoleculeFeaturizer",
    # fingerprints
    "ECFPFeaturizer",
    "FCFPFeaturizer",
    "MACCSFeaturizer",
    "RDKitFingerprintFeaturizer",
    "PatternFingerprintFeaturizer",
    "TopologicalTorsionFeaturizer",
    "AtomPairFeaturizer",
    "AvalonFingerprintFeaturizer",
    "EStateFingerprintFeaturizer",
    "MHFPFeaturizer",
    "MAP4Featurizer",
    # descriptors
    "RDKit2DDescriptorFeaturizer",
    "EStateValuesFeaturizer",
    "MordredFeaturizer",
    "PaDELFeaturizer",
    # language models
    "Mol2VecFeaturizer",
    "ChemBERTaFeaturizer",
    "MoLFormerFeaturizer",
    "SMOLEBERTFeaturizer",
    # registry
    "get_featurizer",
    "list_featurizers",
]

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type[MoleculeFeaturizer]] = {
    # fingerprints
    "ecfp2": ECFPFeaturizer,
    "ecfp4": ECFPFeaturizer,
    "ecfp6": ECFPFeaturizer,
    "fcfp4": FCFPFeaturizer,
    "fcfp6": FCFPFeaturizer,
    "maccs": MACCSFeaturizer,
    "rdkit_fp": RDKitFingerprintFeaturizer,
    "pattern_fp": PatternFingerprintFeaturizer,
    "topological_torsion": TopologicalTorsionFeaturizer,
    "atom_pair": AtomPairFeaturizer,
    "avalon": AvalonFingerprintFeaturizer,
    "estate_fp": EStateFingerprintFeaturizer,
    "mhfp6": MHFPFeaturizer,
    "map4": MAP4Featurizer,
    # descriptors
    "rdkit_2d": RDKit2DDescriptorFeaturizer,
    "estate_values": EStateValuesFeaturizer,
    "mordred": MordredFeaturizer,
    "padel": PaDELFeaturizer,
    # language models
    "mol2vec": Mol2VecFeaturizer,
    "chemberta": ChemBERTaFeaturizer,
    "molformer": MoLFormerFeaturizer,
    "smolebert": SMOLEBERTFeaturizer,
}

_RADIUS_MAP = {"ecfp2": 1, "ecfp4": 2, "ecfp6": 3, "fcfp4": 2, "fcfp6": 3}


def get_featurizer(name: str, **kwargs) -> MoleculeFeaturizer:
    """Instantiate a featurizer by registry key.

    Args:
        name: One of the keys returned by :func:`list_featurizers`.
        **kwargs: Forwarded to the featurizer's constructor.

    Returns:
        A ready-to-use :class:`MoleculeFeaturizer` instance.

    Raises:
        KeyError: When *name* is not found in the registry.
    """
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown featurizer '{name}'. Available: {sorted(_REGISTRY)}")
    cls = _REGISTRY[key]
    if key in _RADIUS_MAP:
        kwargs.setdefault("radius", _RADIUS_MAP[key])
    return cls(**kwargs)


def list_featurizers() -> list[str]:
    """Return all registered featurizer names."""
    return sorted(_REGISTRY)
