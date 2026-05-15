"""PFAS classification pipeline.

Main entry point: :func:`classify`.
"""

from __future__ import annotations

import logging

from rdkit import Chem

from ._fluorotelomers import classify_fluorotelomers
from ._others import classify_others
from ._pfaas import classify_pfaas
from ._polyfaas import classify_polyfaas
from ._precursors import classify_precursors
from ._result import ClassificationResult
from ._side_chain import classify_side_chain

logger = logging.getLogger(__name__)

# SMARTS / substructure patterns used in the gating stage
_CF3 = Chem.MolFromSmiles("C(F)(F)F")
_CF2_PATTERNS = [
    Chem.MolFromSmiles(f"{a}C(F)(F){b}")
    for a in ("C", "O", "N", "P", "S")
    for b in ("C", "O", "N", "P", "S")
    if Chem.MolFromSmiles(f"{a}C(F)(F){b}") is not None
]
_DOUBLE_BOND_ATOMS = ("C", "O", "N", "P", "S", "F")
_DBL_PATTERNS = [
    Chem.MolFromSmiles(f"C=C(F){a}")
    for a in _DOUBLE_BOND_ATOMS
    if Chem.MolFromSmiles(f"C=C(F){a}") is not None
] + [
    Chem.MolFromSmiles(f"O=C(F){a}")
    for a in _DOUBLE_BOND_ATOMS
    if Chem.MolFromSmiles(f"O=C(F){a}") is not None
]

# Ring closure digits used in SMILES notation
_RING_DIGITS = frozenset("12345")


def _has_perfluoro_unit(mol: Chem.Mol, smiles: str) -> bool:
    """Return True if the molecule contains a CF3 or internal CF2 unit."""
    if mol.HasSubstructMatch(_CF3):
        return True
    return any(mol.HasSubstructMatch(p) for p in _CF2_PATTERNS)


def _has_double_bond_unit(mol: Chem.Mol) -> bool:
    return any(mol.HasSubstructMatch(p) for p in _DBL_PATTERNS)


def _replace_halogens(smiles: str) -> str:
    return smiles.replace("Cl", "F").replace("Br", "F").replace("I", "F")


def _is_aromatic(smiles: str) -> bool:
    return "c" in smiles


def _is_cyclic(smiles: str) -> bool:
    return any(d in smiles for d in _RING_DIGITS)


def _linearize_cyclic(smiles: str) -> str:
    """Replace ring closure digits with '(F)' to produce a linear analogue."""
    for d in _RING_DIGITS:
        smiles = smiles.replace(d, "(F)")
    return smiles


def _classify_aliphatic(smiles: str) -> list[str] | None:
    result = classify_pfaas(smiles)
    if result is not None:
        return result
    result = classify_precursors(smiles)
    if result is not None:
        return result
    result = classify_fluorotelomers(smiles)
    if result is not None:
        return result
    return classify_polyfaas(smiles)


def _is_pfas_label(pfas_class: str) -> bool:
    return pfas_class not in {
        "Non-PFAS",
        "Not PFAS",
        "PFAS derivatives",
        "Invalid SMILES",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify(smiles: str) -> ClassificationResult:
    """Classify a PFAS molecule from its SMILES string.

    The classification follows a cascading decision tree:

    1. Validate the SMILES with RDKit.
    2. Check for a perfluoro unit (CF3 or internal XC(F)(F)Y).
    3. If absent, attempt to classify as a PFAS derivative; else "Non-PFAS".
    4. If aromatic, attempt side-chain classifier then fall back to
       "Aromatic PFASs".
    5. If cyclic (non-aromatic), linearise the ring closure SMILES and
       attempt aliphatic classification.
    6. Attempt full aliphatic cascade: PFAAs → precursors → fluorotelomers
       → polyFAAs → others.
    7. Fall back to "Other PFASs / others".

    Parameters
    ----------
    smiles:
        Input SMILES string.

    Returns
    -------
    ClassificationResult
        A frozen dataclass with fields ``is_valid``, ``is_pfas``,
        ``pfas_class``, ``pfas_subclass``, and ``is_cyclic``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ClassificationResult.invalid(smiles)

    canonical = Chem.MolToSmiles(mol)

    # ----- Gate 1: does the molecule have a perfluoro unit? -----
    if not _has_perfluoro_unit(mol, canonical):
        replaced = _replace_halogens(canonical)
        replaced_mol = Chem.MolFromSmiles(replaced)
        if replaced_mol is not None and _has_perfluoro_unit(replaced_mol, replaced):
            cls, sub = "Other PFASs", "PFAS derivatives"
        elif _is_aromatic(canonical) and "F" in canonical:
            cls, sub = "Other PFASs", "PFAS derivatives"
        elif _has_double_bond_unit(mol):
            cls, sub = "Other PFASs", "PFAS derivatives"
        else:
            cls, sub = "Non-PFAS", "Non-PFAS"
        return ClassificationResult(
            smiles=smiles,
            is_valid=True,
            is_pfas=cls != "Non-PFAS",
            pfas_class=cls,
            pfas_subclass=sub,
            is_cyclic=False,
        )

    # ----- Gate 2: aromatic? -----
    if _is_aromatic(canonical):
        result = classify_side_chain(canonical)
        if result is None:
            result = ["Other PFASs", "Aromatic PFASs"]
        return ClassificationResult(
            smiles=smiles,
            is_valid=True,
            is_pfas=True,
            pfas_class=result[0],
            pfas_subclass=result[1],
            is_cyclic=False,
        )

    # ----- Gate 3: cyclic (non-aromatic)? -----
    cyclic = _is_cyclic(canonical)
    working_smiles = _linearize_cyclic(canonical) if cyclic else canonical

    # ----- Aliphatic cascade -----
    result = _classify_aliphatic(working_smiles)
    if result is None:
        result = classify_others(canonical)
    if result is None:
        result = ["Other PFASs", "others"]

    cls_label = result[0] + (", cyclic" if cyclic else "")
    sub_label = result[1] + (", cyclic" if cyclic else "")

    return ClassificationResult(
        smiles=smiles,
        is_valid=True,
        is_pfas=_is_pfas_label(result[0]),
        pfas_class=cls_label,
        pfas_subclass=sub_label,
        is_cyclic=cyclic,
    )
