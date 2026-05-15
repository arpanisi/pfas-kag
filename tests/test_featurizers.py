"""Smoke tests for src/featurizers — all featurizers.

Each test checks:
  - featurize() returns a 2-tuple of (np.ndarray, list[int])
  - the feature array has shape (n_valid, expected_dim)
  - valid_indices is a list with one entry per valid SMILES
  - an intentionally invalid SMILES is skipped

LM-based featurizers (ChemBERTa, MoLFormer, SMOLEBERT) download model weights
on first run and are marked ``slow``; skip them with ``pytest -m "not slow"``.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.featurizers import (
    AtomPairFeaturizer,
    AvalonFingerprintFeaturizer,
    ChemBERTaFeaturizer,
    ECFPFeaturizer,
    EStateFingerprintFeaturizer,
    EStateValuesFeaturizer,
    FCFPFeaturizer,
    MACCSFeaturizer,
    MAP4Featurizer,
    MHFPFeaturizer,
    Mol2VecFeaturizer,
    MoLFormerFeaturizer,
    MordredFeaturizer,
    PaDELFeaturizer,
    PatternFingerprintFeaturizer,
    RDKit2DDescriptorFeaturizer,
    RDKitFingerprintFeaturizer,
    SMOLEBERTFeaturizer,
    TopologicalTorsionFeaturizer,
)

# ---------------------------------------------------------------------------
# Test molecules — mix of PFAS-relevant structures + one deliberate bad entry
# ---------------------------------------------------------------------------

SMILES = [
    "C(F)(F)(F)C(F)(F)F",  # perfluoroethane
    "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)(F)O",  # PFOA-like
    "CC(=O)O",  # acetic acid
    "c1ccccc1",  # benzene
    "O=S(=O)(O)C(F)(F)C(F)(F)F",  # perfluoroethanesulfonic acid
    "INVALID_SMILES_XYZ",  # must be skipped
]

N_VALID = sum(1 for s in SMILES if s != "INVALID_SMILES_XYZ")  # 5

# ---------------------------------------------------------------------------
# Featurizer registry for parametrize
# (instance, expected_output_dim)  — None means dim is version-dependent
# ---------------------------------------------------------------------------

FEATURIZER_CASES = [
    # -- fingerprints (rdkit) --
    (ECFPFeaturizer(radius=2, n_bits=2048), 2048),
    (ECFPFeaturizer(radius=3, n_bits=1024), 1024),
    (FCFPFeaturizer(radius=2, n_bits=2048), 2048),
    (MACCSFeaturizer(), 167),
    (RDKitFingerprintFeaturizer(n_bits=2048), 2048),
    (PatternFingerprintFeaturizer(n_bits=2048), 2048),
    (TopologicalTorsionFeaturizer(n_bits=2048), 2048),
    (AtomPairFeaturizer(n_bits=2048), 2048),
    (AvalonFingerprintFeaturizer(n_bits=512), 512),
    (EStateFingerprintFeaturizer(), 79),
    # -- fingerprints (external) --
    (MHFPFeaturizer(n_permutations=2048, radius=3), 2048),
    (MAP4Featurizer(dimensions=1024, radius=2), 1024),
    # -- descriptors --
    (RDKit2DDescriptorFeaturizer(), None),  # ~217, version-dependent
    (EStateValuesFeaturizer(), 79),
    (MordredFeaturizer(), None),  # 1613, version-dependent
    (PaDELFeaturizer(), 1875),
    # -- learned embeddings --
    (Mol2VecFeaturizer(), 300),
    # -- transformer LMs (download weights on first run) --
    pytest.param(ChemBERTaFeaturizer(), None, marks=pytest.mark.slow),
    pytest.param(
        MoLFormerFeaturizer(),
        None,
        marks=[
            pytest.mark.slow,
            pytest.mark.xfail(
                reason="IBM MoLFormer remote code imports transformers.onnx "
                "which was removed in transformers>=4.42",
                strict=True,
            ),
        ],
    ),
    pytest.param(SMOLEBERTFeaturizer(), None, marks=pytest.mark.slow),
]


def _ids():
    ids = []
    for case in FEATURIZER_CASES:
        feat = case.values[0] if hasattr(case, "values") else case[0]
        ids.append(feat.name)
    return ids


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("featurizer,expected_dim", FEATURIZER_CASES, ids=_ids())
def test_featurizer_shape(featurizer, expected_dim):
    features, valid_idx = featurizer.featurize(SMILES)

    assert isinstance(features, np.ndarray), "features must be a numpy array"
    assert isinstance(valid_idx, list), "valid_indices must be a list"
    assert features.ndim == 2, f"expected 2-D array, got shape {features.shape}"
    assert features.shape[0] == N_VALID, f"expected {N_VALID} rows, got {features.shape[0]}"
    if expected_dim is not None:
        assert features.shape[1] == expected_dim, (
            f"expected dim={expected_dim}, got {features.shape[1]}"
        )
    assert len(valid_idx) == N_VALID
    assert SMILES.index("INVALID_SMILES_XYZ") not in valid_idx


@pytest.mark.parametrize("featurizer,expected_dim", FEATURIZER_CASES, ids=_ids())
def test_featurizer_dtype(featurizer, expected_dim):
    features, _ = featurizer.featurize(SMILES)
    assert features.dtype == np.float32, f"expected float32, got {features.dtype}"


@pytest.mark.parametrize("featurizer,expected_dim", FEATURIZER_CASES, ids=_ids())
def test_featurizer_empty_input(featurizer, expected_dim):
    features, valid_idx = featurizer.featurize([])
    assert features.ndim >= 1
    assert valid_idx == []


@pytest.mark.parametrize("featurizer,expected_dim", FEATURIZER_CASES, ids=_ids())
def test_featurizer_all_invalid(featurizer, expected_dim):
    features, valid_idx = featurizer.featurize(["BAD1", "BAD2"])
    assert valid_idx == []
    assert features.shape[0] == 0
