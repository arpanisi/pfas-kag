"""Polyfluoroalkyl acid (polyFAA) classifiers.

Covers PolyFCAs, PolyFECAs, PolyFESAs, PolyFAenes, PolyFCA derivatives,
acid chlorides, sulfonyl chlorides, PolyFSA derivatives, and PolyFAC derivatives.
"""

from __future__ import annotations

import re

from rdkit import Chem

from ._atoms import count_atoms


def _ccffhbr(smiles: str) -> bool:
    """PolyFAenes — polyfluoroalkenes with H/halogens."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_dbl = Chem.MolFromSmiles("C=C")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["Cl"] + x["Br"] + x["H"] + x["I"] == x["nums"]
        and (x["Br"] + x["Cl"] + x["I"] + x["H"] >= 1)
        and "#" not in smiles
        and mol.HasSubstructMatch(patt_dbl)
        and x["C"] + 1 - (x["F"] + x["Cl"] + x["Br"] + x["H"] + x["I"]) / 2 == 1
    )


def _ployfcas(smiles: str) -> bool:
    """PolyFCAs — polyfluorocarboxylic acids."""
    if not smiles.startswith("O=C(O)"):
        return False
    candidate = smiles.replace("O=C(O)", "F", 1)
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["F"] + x["H"] + x["C"] + x["Br"] + x["Cl"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"]) / 2 == 0
    )


def _polyfecas(smiles: str) -> bool:
    """PolyFECAs — polyfluoroether carboxylic acids."""
    if not smiles.startswith("O=C(O)"):
        return False
    candidate = smiles.replace("O=C(O)", "F", 1)
    mol_cand = Chem.MolFromSmiles(candidate)
    if mol_cand is None:
        return False
    patt_ether = Chem.MolFromSmiles("COC")
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["F"] + x["H"] + x["C"] + x["Br"] + x["Cl"] + x["O"] + x["I"] == x["nums"]
        and x["O"] >= 1
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"]) / 2 == 0
        and mol_cand.HasSubstructMatch(patt_ether)
    )


def _polyfesas(smiles: str) -> bool:
    """PolyFESAs — polyfluoroether sulfonic acids."""
    if not smiles.startswith("O=S(=O)(O)"):
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_methyl_sulf = Chem.MolFromSmiles("COS(=O)(=O)O")
    if mol.HasSubstructMatch(patt_methyl_sulf):
        return False
    candidate = smiles.replace("O=S(=O)(O)", "F", 1)
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["F"] + x["H"] + x["C"] + x["Br"] + x["Cl"] + x["Br"] + x["I"] + x["O"]
        == x["nums"]
        and x["O"] >= 1
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"]) / 2 == 0
    )


def _polyosoo(smiles: str) -> bool:
    """PolyFSA derivatives — sulfonate esters."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("COS(C)(=O)=O")
    patt2 = re.compile(r"(C(\((F|(Cl)|(I)|(Br))\)){0,2})+")
    return mol.HasSubstructMatch(patt) and patt2.search(smiles) is not None


def _soclco(smiles: str) -> bool:
    """Sulfonyl chlorides."""
    if "O=S(=O)(Cl)" not in smiles:
        return False
    candidate = smiles.replace("O=S(=O)(Cl)", "F")
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"] == x["nums"]
        and x["H"] + x["Cl"] + x["Br"] + x["I"] + x["F"] == 2 * x["C"] + 2
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"]) / 2 == 0
    )


def _ooff(smiles: str) -> bool:
    """PolyFCA derivatives — polyfluorocarboxylic acid esters."""
    p1 = re.compile(r".*C\(=O\)O(C\(F\)\(F\))+C+C\(F\)\(F\)F")
    p2 = re.compile(r".*C\(=O\)O(C\(F\)\(F\))+C\(F\)CC\(F\)\(F\)F")
    p3 = re.compile(r".*C\(=O\)OC\(F\)(C\(F\)\(F\))+CF")
    p4 = re.compile(r".*C\(=O\)O(C\(F\)\(F\))+F.*")
    p5 = re.compile(r"C\(=O\)OC+(C\(F\)\(F\))+")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_sulf = Chem.MolFromSmiles("CS(=O)(O)=O")
    if mol.HasSubstructMatch(patt_sulf):
        return False
    return any(
        p.search(smiles) is not None for p in (p1, p2, p3, p4, p5)
    )


def _oclfff(smiles: str) -> bool:
    """Acid chlorides."""
    if not smiles.startswith("O=C(Cl)"):
        return False
    candidate = smiles.replace("O=C(Cl)", "F")
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"]) / 2 == 0
    )


def _misuan(smiles: str) -> bool:
    """PolyFCA derivatives — mixed ester/acid compounds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("COC")
    patt2 = Chem.MolFromSmiles("CC(=O)O")
    patt3 = Chem.MolFromSmiles("CC(=O)OC(C)=O")
    patt4 = Chem.MolFromSmiles("O=C(C)C(OC)=O")
    if not (
        mol.HasSubstructMatch(patt1)
        and mol.HasSubstructMatch(patt2)
        and not mol.HasSubstructMatch(patt3)
        and not mol.HasSubstructMatch(patt4)
    ):
        return False
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] + x["O"] == x["nums"]
        and x["O"] >= 3
    )


def _polyoh(smiles: str) -> bool:
    """PolyFACs — polyfluoroalkyl alcohols."""
    pattern = re.compile(r"^O(C(\((F|(Cl)|(I)|(Br))\)){0,2})+")
    return (
        pattern.search(smiles) is not None
        and "=" not in smiles
        and "S" not in smiles
        and "#" not in smiles
        and "N" not in smiles
    )


def _polyohderi(smiles: str) -> bool:
    """PolyFAC derivatives."""
    pattern = re.compile(r"^O(C(\((F|(Cl)|(I)|(Br))\)){0,2})+")
    return pattern.search(smiles) is not None


def _polycooh(smiles: str) -> bool:
    """PolyFCA derivatives — carboxylic acid compounds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("COC(C)=O")
    patt2 = Chem.MolFromSmiles("CC(=O)O")
    patt3 = Chem.MolFromSmiles("COC(=O)O")
    patt4 = Chem.MolFromSmiles("COOC")
    pattern = re.compile(r"(C(\((F|(Cl)|(I)|(Br))\)){0,2})+")
    has_ester = (
        mol.HasSubstructMatch(patt1)
        or mol.HasSubstructMatch(patt2)
        or mol.HasSubstructMatch(patt3)
        or mol.HasSubstructMatch(patt4)
    )
    return has_ester and pattern.search(smiles) is not None


def _polyccco(smiles: str) -> bool:
    """PFAK derivatives — polyfluoroalkyl ketone derivatives."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(C)=O")
    pattern = re.compile(r"(C(\((F|(Cl)|(I)|(Br))\)){0,2})+")
    return mol.HasSubstructMatch(patt) and pattern.search(smiles) is not None


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def classify_polyfaas(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a polyfluoroalkyl substance.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if _ccffhbr(smiles):
        return ["PFAA precursors", "PolyFAenes"]
    if _ployfcas(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCAs"]
    if _polyfecas(smiles):
        return ["Polyfluoroalkyl acids", "PolyFECAs"]
    if _polyfesas(smiles):
        return ["Polyfluoroalkyl acids", "PolyFESAs"]
    if _polyosoo(smiles):
        return ["Polyfluoroalkyl acids", "PolyFSA derivatives"]
    if _soclco(smiles):
        return ["PFAA precursors", "Sulfonyl chloride"]
    if _ooff(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCA derivatives"]
    if _oclfff(smiles):
        return ["PFAA precursors", "Acid chloride"]
    if _misuan(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCA derivatives"]
    if _polyoh(smiles):
        return ["PFAA precursors", "PolyFACs"]
    if _polyohderi(smiles):
        return ["PFAA precursors", "PolyFAC derivatives"]
    if _polycooh(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCA derivatives"]
    if _polyccco(smiles):
        return ["PFAA precursors", "PFAK derivatives"]
    return None
