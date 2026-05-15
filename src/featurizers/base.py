from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


class MoleculeFeaturizer(ABC):
    """Abstract base for all molecular featurizers.

    Every subclass must implement :meth:`featurize`, which accepts a list of
    SMILES strings and returns a 2-D NumPy array together with the indices of
    the input molecules that were successfully processed.  Callers can use those
    indices to keep auxiliary arrays (labels, identifiers, …) aligned with the
    feature matrix.
    """

    @abstractmethod
    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        """Compute features for a list of SMILES strings.

        Args:
            smiles: SMILES representations of the molecules to featurize.

        Returns:
            features: float32 array of shape ``(n_valid, output_dim)``.
            valid_indices: positions in *smiles* that produced a valid feature
                vector.  Molecules that cannot be parsed or featurized are
                silently skipped and their indices are absent from this list.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, unique identifier used in logs and serialization."""

    @property
    def output_dim(self) -> int | None:
        """Fixed output dimensionality, or *None* when it varies by molecule."""
        return None

    # ------------------------------------------------------------------
    # Protected helpers shared by subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(smi: str):
        """Parse a SMILES string; returns *None* and logs on failure."""
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            logger.debug("Skipping invalid SMILES: %s", smi)
        return mol

    @staticmethod
    def _bitvect_to_array(fp) -> np.ndarray:
        """Convert an RDKit bit-vector fingerprint to a float32 NumPy array."""
        from rdkit import DataStructs

        arr = np.zeros(fp.GetNumBits(), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
