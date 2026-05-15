"""Bit-vector and hash-based molecular fingerprints.

All featurizers follow the same contract: ``featurize(smiles)`` returns a
``(features, valid_indices)`` pair so callers can keep auxiliary arrays
(labels, identifiers, …) in sync.

Dependencies
------------
- **rdkit** — required for all classes in this module
- **mhfp** — required for :class:`MHFPFeaturizer` (``pip install mhfp``)
- **map4** — required for :class:`MAP4Featurizer` (``pip install map4``)
"""

from __future__ import annotations

import logging

import numpy as np

from .base import MoleculeFeaturizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Morgan / ECFP family
# ---------------------------------------------------------------------------


class ECFPFeaturizer(MoleculeFeaturizer):
    """Extended Connectivity Fingerprint (ECFP) as a folded bit vector.

    ``radius=2`` gives ECFP4, ``radius=3`` gives ECFP6, etc.
    """

    def __init__(self, radius: int = 2, n_bits: int = 2048) -> None:
        self._radius = radius
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"ecfp{self._radius * 2}_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import rdMolDescriptors

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol, self._radius, nBits=self._n_bits
            )
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


class FCFPFeaturizer(MoleculeFeaturizer):
    """Feature-based Circular Fingerprint (FCFP) as a folded bit vector.

    Uses pharmacophoric atom invariants instead of atomic identity.
    ``radius=2`` gives FCFP4, ``radius=3`` gives FCFP6, etc.
    """

    def __init__(self, radius: int = 2, n_bits: int = 2048) -> None:
        self._radius = radius
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"fcfp{self._radius * 2}_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import rdMolDescriptors

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol, self._radius, nBits=self._n_bits, useFeatures=True
            )
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# MACCS Keys
# ---------------------------------------------------------------------------


class MACCSFeaturizer(MoleculeFeaturizer):
    """167-bit MACCS structural keys."""

    @property
    def name(self) -> str:
        return "maccs_167"

    @property
    def output_dim(self) -> int:
        return 167

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import MACCSkeys

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = MACCSkeys.GenMACCSKeys(mol)  # type: ignore[attr-defined]
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# RDKit path-based fingerprints
# ---------------------------------------------------------------------------


class RDKitFingerprintFeaturizer(MoleculeFeaturizer):
    """RDKit Daylight-style path-based fingerprint."""

    def __init__(self, n_bits: int = 2048) -> None:
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"rdkit_fp_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import RDKFingerprint

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = RDKFingerprint(mol, fpSize=self._n_bits)
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


class PatternFingerprintFeaturizer(MoleculeFeaturizer):
    """RDKit pattern (SMARTS-based) fingerprint."""

    def __init__(self, n_bits: int = 2048) -> None:
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"pattern_fp_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem.rdmolops import PatternFingerprint

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = PatternFingerprint(mol, fpSize=self._n_bits)
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# Topological / atom-pair fingerprints
# ---------------------------------------------------------------------------


class TopologicalTorsionFeaturizer(MoleculeFeaturizer):
    """Hashed Topological Torsion fingerprint (folded to a bit vector)."""

    def __init__(self, n_bits: int = 2048) -> None:
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"topological_torsion_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import rdMolDescriptors

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
                mol, nBits=self._n_bits
            )
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


class AtomPairFeaturizer(MoleculeFeaturizer):
    """Hashed Atom Pair fingerprint (folded to a bit vector)."""

    def __init__(self, n_bits: int = 2048) -> None:
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"atom_pair_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        from rdkit.Chem import rdMolDescriptors

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=self._n_bits)
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# Avalon fingerprint
# ---------------------------------------------------------------------------


class AvalonFingerprintFeaturizer(MoleculeFeaturizer):
    """Avalon fingerprint (requires rdkit with Avalon support).

    Avalon encodes both structural and pharmacophoric features and is commonly
    used in virtual screening pipelines.
    """

    def __init__(self, n_bits: int = 512) -> None:
        self._n_bits = n_bits

    @property
    def name(self) -> str:
        return f"avalon_{self._n_bits}"

    @property
    def output_dim(self) -> int:
        return self._n_bits

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        try:
            from rdkit.Avalon.pyAvalonTools import GetAvalonFP
        except ImportError as exc:
            raise ImportError(
                "Avalon tools not found in your RDKit build. "
                "Install a full RDKit distribution: conda install -c conda-forge rdkit"
            ) from exc

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            fp = GetAvalonFP(mol, nBits=self._n_bits)
            features.append(self._bitvect_to_array(fp))
            valid.append(i)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# E-State fingerprint
# ---------------------------------------------------------------------------


class EStateFingerprintFeaturizer(MoleculeFeaturizer):
    """79-bit E-State fingerprint (atom-type presence indicators).

    Each bit indicates whether a given atom type (classified by E-State index)
    is present in the molecule.  The companion :class:`EStateValuesFeaturizer`
    in the descriptors module provides the continuous E-State values.
    """

    @property
    def name(self) -> str:
        return "estate_fp_79"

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
                bits, _ = FingerprintMol(mol)
                features.append(np.array(bits, dtype=np.float32))
                valid.append(i)
            except Exception:
                logger.debug("E-State fingerprinting failed for: %s", smi)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# MinHash fingerprint (MHFP)
# ---------------------------------------------------------------------------


class MHFPFeaturizer(MoleculeFeaturizer):
    """MinHash Fingerprint (MHFP6).

    A locality-sensitive hashing fingerprint based on circular substructures.
    Requires the ``mhfp`` package: ``pip install mhfp``.
    """

    def __init__(self, n_permutations: int = 2048, radius: int = 3) -> None:
        self._n_permutations = n_permutations
        self._radius = radius
        self._encoder = None

    @property
    def name(self) -> str:
        return f"mhfp{self._radius * 2}_{self._n_permutations}"

    @property
    def output_dim(self) -> int:
        return self._n_permutations

    def _get_encoder(self):
        if self._encoder is None:
            try:
                from mhfp.encoder import MHFPEncoder
            except ImportError as exc:
                raise ImportError("pip install mhfp") from exc
            self._encoder = MHFPEncoder(self._n_permutations)
        return self._encoder

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        encoder = self._get_encoder()
        features, valid = [], []
        for i, smi in enumerate(smiles):
            try:
                fp = encoder.encode(smi, radius=self._radius, kekulize=True)
                features.append(np.array(fp, dtype=np.float32))
                valid.append(i)
            except Exception:
                logger.debug("MHFP encoding failed for: %s", smi)
        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# MAP4 fingerprint
# ---------------------------------------------------------------------------


class MAP4Featurizer(MoleculeFeaturizer):
    """MinHashed Atom-Pair Fingerprint (MAP4).

    A topological fingerprint that encodes pairs of circular substructures
    along the shortest path between them.  Requires the ``map4`` package:
    ``pip install map4``.

    Args:
        dimensions: Length of the output bit vector (folded).
        radius: Circular substructure radius.
    """

    def __init__(self, dimensions: int = 1024, radius: int = 2) -> None:
        self._dimensions = dimensions
        self._radius = radius
        self._calculator = None

    @property
    def name(self) -> str:
        return f"map4_r{self._radius}_{self._dimensions}"

    @property
    def output_dim(self) -> int:
        return self._dimensions

    def _get_calculator(self):
        if self._calculator is None:
            try:
                from map4 import MAP4
            except ImportError as exc:
                raise ImportError("pip install map4") from exc
            self._calculator = MAP4(dimensions=self._dimensions, radius=self._radius)
        return self._calculator

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        calc = self._get_calculator()
        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            try:
                fp = calc.calculate(mol)
                features.append(np.array(fp, dtype=np.float32))
                valid.append(i)
            except Exception:
                logger.debug("MAP4 computation failed for: %s", smi)
        return np.array(features, dtype=np.float32), valid
