"""Perfluoroalkyl acid (PFAA) classifiers.

Covers PFCAs, PFSAs, PFSIAs, PFECAs, PFESAs, PFPAs, PFPIAs, PFdiCAs,
PFdiSAs, PFCA-anhydrides, PFCA-ester derivatives, and PFSA derivatives.
"""

from __future__ import annotations

import re

from rdkit import Chem

from ._atoms import count_atoms


def _pfcas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        (x["C"] - 1) * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] == 2
        and x["C"] + x["H"] + x["F"] + x["O"] == x["nums"]
        and smiles.startswith("O=C(O)")
    )


def _pfsas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] == 3
        and x["S"] == 1
        and x["C"] + x["H"] + x["F"] + x["O"] + x["S"] == x["nums"]
        and smiles.startswith("O=S(=O)(O)")
    )


def _pfsias(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] == 2
        and x["S"] == 1
        and x["C"] + x["H"] + x["F"] + x["O"] + x["S"] == x["nums"]
        and smiles.startswith("O=S(O)")
    )


def _pfecas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        (x["C"] - 1) * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] > 2
        and x["C"] + x["H"] + x["F"] + x["O"] == x["nums"]
        and smiles.startswith("O=C(O)")
    )


def _pfesas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] > 3
        and x["S"] == 1
        and x["C"] + x["H"] + x["F"] + x["O"] + x["S"] == x["nums"]
        and smiles.startswith("O=S(=O)(O)")
    )


def _pfpas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["H"] == 2
        and x["O"] == 3
        and x["P"] == 1
        and x["C"] + x["H"] + x["F"] + x["O"] + x["P"] == x["nums"]
        and smiles.startswith("O=P(O)(O)")
    )


def _pfpias(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 2 == x["F"]
        and x["H"] == 1
        and x["O"] == 2
        and x["P"] == 1
        and x["C"] + x["H"] + x["F"] + x["O"] + x["P"] == x["nums"]
        and smiles.startswith("O=P(O)")
    )


def _pfdicas(smiles: str) -> bool:
    return bool(re.search(r"O=C\(O\)(C\(F\)\(F\))+C\(=O\)O", smiles))


def _pfdisas(smiles: str) -> bool:
    return bool(re.search(r"O=S\(=O\)\(O\)(C\(F\)\(F\))+S\(=O\)\(=O\)O", smiles))


def _pfca_anhydrides(smiles: str) -> bool:
    return bool(
        re.search(r"O=C\(OC\(=O\)(C\(F\)\(F\))+F\)(C\(F\)\(F\))+F", smiles)
    )


def _pfca_esters(smiles: str) -> bool:
    patterns = [
        re.compile(r"COC\(=O\)(C\(F\)\(F\))+C\(=O\)OC"),
        re.compile(r".*COC\(=O\)(C\(F\)\(F\))+F"),
        re.compile(r".*OC\(=O\)(C\(F\)\(F\))+C\(=O\)O.*"),
        re.compile(r".*COC\(=O\)(C\(F\)\(F\))+C\(F\)F"),
        re.compile(r"OC\(=O\)(C\(F\)\(F\))+F"),
    ]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_peroxide = Chem.MolFromSmiles("COOC")
    patt_dbl = Chem.MolFromSmiles("C=C")
    if mol.HasSubstructMatch(patt_peroxide) or mol.HasSubstructMatch(patt_dbl):
        return False
    if smiles.endswith("C(F)F"):
        return False
    x = count_atoms(smiles)
    if x is None:
        return False
    if x["C"] + x["H"] + x["F"] + x["O"] != x["nums"]:
        return False
    return any(p.search(smiles) for p in patterns)


def _pfsa_derivatives(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("O=S(OC)(C(F)(C)F)=O")
    patt2 = Chem.MolFromSmiles("FC(C)(S(=O)(O)=O)F")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["H"] + x["F"] + x["O"] + x["S"] == x["nums"]
        and (mol.HasSubstructMatch(patt1) or mol.HasSubstructMatch(patt2))
    )


def classify_pfaas(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a PFAA or close derivative.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if "Si" in smiles or "[Si]" in smiles:
        return ["Other PFASs", "Si PFASs"]

    metals = {"Hg", "Sb", "Se", "Ge", "Sn"}
    if "Br" not in smiles and any(m in smiles for m in metals):
        return ["Other PFASs", "(Hg,Sn,Ge,Sb,Se,B) PFASs"]
    if "Br" not in smiles and ("B" in smiles or "[B]" in smiles):
        return ["Other PFASs", "(Hg,Sn,Ge,Sb,Se,B) PFASs"]

    if _pfcas(smiles):
        return ["PFAAs", "PFCAs"]
    if _pfsas(smiles):
        return ["PFAAs", "PFSAs"]
    if _pfsias(smiles):
        return ["PFAAs", "PFSIAs"]
    if _pfecas(smiles):
        return ["PFAAs", "PFECAs"]
    if _pfesas(smiles):
        return ["PFAAs", "PFESAs"]
    if _pfpas(smiles):
        return ["PFAAs", "PFPAs"]
    if _pfpias(smiles):
        return ["PFAAs", "PFPIAs"]
    if _pfdicas(smiles):
        return ["PFAAs", "PFdiCAs"]
    if _pfdisas(smiles):
        return ["PFAAs", "PFdiSAs"]
    if _pfca_anhydrides(smiles):
        return ["PFAAs", "PFCA-anhydrides"]
    if _pfca_esters(smiles):
        return ["PFAAs", "PFCA-ester derivatives"]
    if _pfsa_derivatives(smiles):
        return ["PFAAs", "PFSA derivatives"]
    return None
