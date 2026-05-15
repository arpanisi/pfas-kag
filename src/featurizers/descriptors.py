"""Continuous molecular descriptor featurizers.

Unlike bit-vector fingerprints, descriptors encode physico-chemical properties
as real-valued numbers and are often used in QSAR/QSPR modelling.

Classes
-------
- :class:`RDKit2DDescriptorFeaturizer` — ~210 RDKit built-in 2-D descriptors
- :class:`EStateValuesFeaturizer`      — 79 continuous E-State atom-type values
- :class:`MordredFeaturizer`           — 1 613 Mordred descriptors (2-D only by default)
- :class:`PaDELFeaturizer`             — 1 875 PaDEL descriptors via ``padelpy``

Dependencies
------------
- **rdkit** — required for :class:`RDKit2DDescriptorFeaturizer` and
  :class:`EStateValuesFeaturizer`
- **mordred** — required for :class:`MordredFeaturizer` (``pip install mordred``)
- **padelpy** — required for :class:`PaDELFeaturizer` (``pip install padelpy``)
"""

from __future__ import annotations

import logging

import numpy as np

from .base import MoleculeFeaturizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RDKit 2-D descriptors
# ---------------------------------------------------------------------------


class RDKit2DDescriptorFeaturizer(MoleculeFeaturizer):
    """All RDKit 2-D physico-chemical descriptors (~210 features).

    Descriptors include molecular weight, logP, TPSA, ring counts, H-bond
    donor/acceptor counts, and many others.  Descriptors that raise an
    exception for a given molecule are replaced with ``NaN``.
    """

    def __init__(self) -> None:
        from rdkit.Chem import Descriptors

        self._descriptor_fns = [(name, fn) for name, fn in Descriptors.descList]

    @property
    def name(self) -> str:
        return f"rdkit_2d_{len(self._descriptor_fns)}"

    @property
    def output_dim(self) -> int:
        return len(self._descriptor_fns)

    @property
    def descriptor_names(self) -> list[str]:
        return [name for name, _ in self._descriptor_fns]

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            row = []
            for _name, fn in self._descriptor_fns:
                try:
                    row.append(float(fn(mol)))
                except Exception:
                    row.append(float("nan"))
            features.append(row)
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# E-State values
# ---------------------------------------------------------------------------


class EStateValuesFeaturizer(MoleculeFeaturizer):
    """79-dimensional continuous E-State atom-type index values.

    Each element is the sum of E-State indices for atoms of a given type.
    The companion :class:`~featurizers.fingerprints.EStateFingerprintFeaturizer`
    provides the binary presence/absence version.
    """

    @property
    def name(self) -> str:
        return "estate_values_79"

    @property
    def output_dim(self) -> int:
        return 79

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem.EState.Fingerprinter import FingerprintMol

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            try:
                _, vals = FingerprintMol(mol)
                features.append(np.array(vals, dtype=np.float32))
                valid.append(i)
            except Exception:
                logger.debug("E-State computation failed for: %s", smi)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# Mordred descriptors
# ---------------------------------------------------------------------------


class MordredFeaturizer(MoleculeFeaturizer):
    """Mordred molecular descriptors.

    Computes all descriptors registered in the ``mordred`` package.  With
    ``ignore_3d=True`` (default) only 2-D descriptors are computed, yielding
    1 613 features.  Setting ``ignore_3d=False`` adds 3-D descriptors but
    requires a conformer to be embedded in the molecule first.

    Requires: ``pip install mordred``
    """

    def __init__(self, ignore_3d: bool = True) -> None:
        self._ignore_3d = ignore_3d
        self._calculator = None

    @property
    def name(self) -> str:
        suffix = "2d" if self._ignore_3d else "2d3d"
        return f"mordred_{suffix}"

    @property
    def output_dim(self) -> int | None:
        # 1613 for 2-D only; depends on mordred version
        return None

    @property
    def descriptor_names(self) -> list[str]:
        return [str(d) for d in self._get_calculator().descriptors]

    def _get_calculator(self):
        if self._calculator is None:
            try:
                from mordred import Calculator
                from mordred import descriptors as mordred_descs
            except ImportError as exc:
                raise ImportError("pip install mordred") from exc
            self._calculator = Calculator(mordred_descs, ignore_3D=self._ignore_3d)
        return self._calculator

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit import Chem

        calc = self._get_calculator()
        n_descs = len(calc.descriptors)

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                logger.debug("Skipping invalid SMILES: %s", smi)
                continue
            try:
                result = calc(mol)
                row = [
                    float(v) if not isinstance(v, Exception) else float("nan")
                    for v in result.values()
                ]
                if len(row) != n_descs:
                    logger.debug("Unexpected Mordred output length for: %s", smi)
                    continue
                features.append(row)
                valid.append(i)
            except Exception:
                logger.debug("Mordred computation failed for: %s", smi)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# PaDEL descriptors
# ---------------------------------------------------------------------------


class PaDELFeaturizer(MoleculeFeaturizer):
    """PaDEL-Descriptor features via ``padelpy`` (1 875 descriptors).

    Each molecule is processed individually; failures are logged and skipped.

    Requires: ``pip install padelpy``

    Note
    ----
    PaDEL spawns a Java subprocess per call, so this featurizer is slow for
    large datasets.  Consider caching results or running in parallel.
    """

    EXPECTED_DIM = 1875

    @property
    def name(self) -> str:
        return f"padel_{self.EXPECTED_DIM}"

    @property
    def output_dim(self) -> int:
        return self.EXPECTED_DIM

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        try:
            from padelpy import from_smiles as padel_from_smiles
        except ImportError as exc:
            raise ImportError("pip install padelpy") from exc

        features, valid = [], []
        for i, smi in enumerate(smiles):
            try:
                desc = padel_from_smiles(smi)
                if len(desc) != self.EXPECTED_DIM:
                    logger.debug("Unexpected PaDEL output for: %s", smi)
                    continue
                row = []
                for v in desc.values():
                    try:
                        row.append(float(v))
                    except (ValueError, TypeError):
                        row.append(float("nan"))
                features.append(row)
                valid.append(i)
            except Exception:
                logger.debug("PaDEL computation failed for: %s", smi)

        if not features:
            return np.empty((0, self.EXPECTED_DIM), dtype=np.float32), valid

        return np.array(features, dtype=np.float32), valid
