"""Miscellaneous PFAS classifiers.

Covers perfluoroalkyl-tert-amines, PFPEs, PTFE-like, PVDF-like, FEP-like,
PFA-like polymers, and other fluorinated substances not fitting other categories.
"""

from __future__ import annotations

from rdkit import Chem

from ._atoms import count_atoms


def _perfluoroalkyl_tert_amines(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    if x["C"] + x["N"] + x["F"] != x["nums"]:
        return False
    cond1 = x["C"] + 1 - (x["F"] - x["N"]) / 2 == 0
    cond2 = "N1" in smiles and x["C"] + 1 - (x["F"] - x["N"]) / 2 == 1
    return cond1 or cond2


def _perfluoropolyethers(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("FC(C)(F)OC")
    return mol.HasSubstructMatch(patt)


def _pfa(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("CC(F)(OC(F)(C(F)(C(F)(F)F)F)F)C(F)(C)F")
    patt2 = Chem.MolFromSmiles("FC(C(F)(C)F)(F)C")
    return mol.HasSubstructMatch(patt1) and mol.HasSubstructMatch(patt2)


def _fep(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("FC(C(F)(C)F)(F)C")
    patt2 = Chem.MolFromSmiles("FC(F)(F)C(C)(C(F)(C)F)F")
    return mol.HasSubstructMatch(patt1) and mol.HasSubstructMatch(patt2)


def _pvdf(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CCC(F)(C)F")
    return mol.HasSubstructMatch(patt)


def _ptfes(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("FC(C(F)(C)F)(F)C")
    return mol.HasSubstructMatch(patt)


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def classify_others(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a miscellaneous PFAS type.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if _perfluoroalkyl_tert_amines(smiles):
        return ["Other PFASs", "Perfluoroalkyl-tert-amines"]
    if _pfa(smiles):
        return ["Other PFASs", "others"]
    if _fep(smiles):
        return ["Other PFASs", "others"]
    if _perfluoropolyethers(smiles):
        return ["Other PFASs", "PFPEs"]
    if _pvdf(smiles):
        return ["Other PFASs", "others"]
    if _ptfes(smiles):
        return ["Other PFASs", "others"]
    return None
