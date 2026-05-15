"""Smoke tests for src/classifier.

Each test checks:
  - classify() returns a ClassificationResult for valid and invalid inputs
  - Known PFAS classes are identified correctly
  - Non-PFAS molecules return is_pfas=False
  - Invalid SMILES returns is_valid=False
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.classifier import ClassificationResult, classify

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check(smiles: str) -> ClassificationResult:
    r = classify(smiles)
    assert isinstance(r, ClassificationResult)
    return r


# ---------------------------------------------------------------------------
# Validity checks
# ---------------------------------------------------------------------------


def test_invalid_smiles_returns_not_valid() -> None:
    r = _check("INVALID_SMILES_XYZ")
    assert not r.is_valid
    assert not r.is_pfas
    assert r.pfas_class == "Invalid SMILES"


def test_valid_smiles_returns_is_valid() -> None:
    r = _check("CC(=O)O")
    assert r.is_valid


# ---------------------------------------------------------------------------
# PFAAs
# ---------------------------------------------------------------------------

_PFOA = "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
_PFOS = "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
_PFHXS = "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"


@pytest.mark.parametrize(
    "smiles,expected_class,expected_sub",
    [
        (_PFOA, "PFAAs", "PFCAs"),
        (_PFOS, "PFAAs", "PFSAs"),
        (_PFHXS, "PFAAs", "PFSAs"),
    ],
)
def test_pfaas(smiles: str, expected_class: str, expected_sub: str) -> None:
    r = _check(smiles)
    assert r.is_pfas
    assert r.pfas_class == expected_class
    assert r.pfas_subclass == expected_sub


# ---------------------------------------------------------------------------
# Perfluoroalkanes / polyfluoroalkanes
# ---------------------------------------------------------------------------


def test_perfluoroethane_is_pfas() -> None:
    r = _check("C(F)(F)(F)C(F)(F)F")
    assert r.is_pfas
    assert r.pfas_class == "Other PFASs"
    assert r.pfas_subclass == "Perfluoroalkanes"


# ---------------------------------------------------------------------------
# Non-PFAS molecules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "smiles,label",
    [
        ("CC(=O)O", "acetic acid"),
        ("c1ccccc1", "benzene"),
        ("O", "water"),
        ("CCO", "ethanol"),
    ],
)
def test_non_pfas(smiles: str, label: str) -> None:
    r = _check(smiles)
    assert not r.is_pfas, f"{label} should not be PFAS"
    assert r.pfas_class == "Non-PFAS"


# ---------------------------------------------------------------------------
# PFAA precursors
# ---------------------------------------------------------------------------


def test_pfas_precursor_is_pfas() -> None:
    # Perfluorooctane sulfonyl fluoride (POSF) — a classic PASF
    posf = "O=S(=O)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    r = _check(posf)
    assert r.is_pfas
    assert r.pfas_class == "PFAA precursors"
    assert r.pfas_subclass == "PASFs"


# ---------------------------------------------------------------------------
# Cyclic structures
# ---------------------------------------------------------------------------


def test_cyclic_flag_set_for_ring_smiles() -> None:
    # Perfluorocyclohexane — cyclic perfluoroalkane
    pfcyclohexane = "FC1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F"
    r = _check(pfcyclohexane)
    assert r.is_valid
    assert r.is_cyclic


# ---------------------------------------------------------------------------
# Aromatic PFAS
# ---------------------------------------------------------------------------


def test_aromatic_pfas_classified() -> None:
    # 4-(trifluoromethyl)benzoic acid — aromatic with CF3 side chain
    smiles = "O=C(O)c1ccc(C(F)(F)F)cc1"
    r = _check(smiles)
    assert r.is_valid
    assert r.is_pfas


# ---------------------------------------------------------------------------
# ClassificationResult contract
# ---------------------------------------------------------------------------


def test_result_fields_populated() -> None:
    r = classify(_PFOA)
    assert r.smiles == _PFOA
    assert isinstance(r.is_valid, bool)
    assert isinstance(r.is_pfas, bool)
    assert isinstance(r.pfas_class, str)
    assert isinstance(r.pfas_subclass, str)
    assert isinstance(r.is_cyclic, bool)


def test_result_is_frozen() -> None:
    r = classify(_PFOA)
    with pytest.raises((AttributeError, TypeError)):
        r.pfas_class = "hack"  # type: ignore[misc]


def test_classify_empty_string_returns_non_pfas() -> None:
    # RDKit parses "" as an empty (zero-atom) molecule; it's valid but not PFAS.
    r = classify("")
    assert r.is_valid
    assert not r.is_pfas
