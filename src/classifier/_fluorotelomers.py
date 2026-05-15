"""Fluorotelomer PFAA precursor classifiers.

Covers n:2 FTIs, FTOHs, FTACs, FTMACs, monoPAPs, diPAPs, FTALs, FTUALs,
FTCAs, FTUCAs, FTSAs, SFAenes, n:3 acids, n:1 FTOHs, and several other
fluorotelomer-based substances.
"""

from __future__ import annotations

import re

from rdkit import Chem

from ._atoms import count_atoms
from ._precursors import _pfais


def _is_perfluoroalkane_chain(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["nums"] == x["C"] + x["F"]
        and x["C"] * 2 + 2 == x["F"]
    )


def _is_pure_alkyl(smiles: str) -> bool:
    return len(set(smiles)) == 1 and "C" in smiles


# ---------------------------------------------------------------------------
# Individual detectors
# ---------------------------------------------------------------------------


def _ftis(smiles: str) -> bool:
    """n:2 Fluorotelomer iodides."""
    if "CCI" not in smiles:
        return False
    return _is_perfluoroalkane_chain(smiles.replace("CCI", "F", 1))


def _ftohs(smiles: str) -> bool:
    """n:2 Fluorotelomer alcohols."""
    if not smiles.startswith("OC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O", "F", 1))


def _ftacs(smiles: str) -> bool:
    """n:2 Fluorotelomer acrylates."""
    if not smiles.startswith("C=CC(=O)OCCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("C=CC(=O)OCC", "F", 1))


def _ftmacs(smiles: str) -> bool:
    """n:2 Fluorotelomer methacrylates."""
    if not smiles.startswith("C=C(C)C(=O)OCCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("C=C(C)C(=O)OCC", "F", 1))


def _monoesters(smiles: str) -> bool:
    """n:2 Polyfluoroalkyl phosphoric acid monoesters."""
    if not smiles.startswith("O=P(O)(O)OCCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=P(O)(O)OCC", "F", 1))


def _diesters(smiles: str) -> bool:
    """n:2 Polyfluoroalkyl phosphoric acid diesters."""
    if not smiles.startswith("O=P(O)(OCCC"):
        return False
    candidate = smiles.replace("O=P(O)(OCC", "", 1)
    parts = candidate.split(")OCC", 1)
    if len(parts) != 2 or len(set(parts)) != 1:
        return False
    return _is_perfluoroalkane_chain("F" + parts[0])


def _ftals(smiles: str) -> bool:
    """n:2 Fluorotelomer aldehydes."""
    if not smiles.startswith("O=CCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=CC", "F", 1))


def _ftuals(smiles: str) -> bool:
    """n:2 Fluorotelomer unsaturated aldehydes."""
    for prefix, _replacement in [
        (r"O=C/C=C(\F)C", "O=C/C=C(\\F)"),
        ("O=CC=C(F)C", "O=CC=C(F)"),
    ]:
        if smiles.startswith(prefix.replace("\\\\", "\\")):
            candidate = smiles.replace(prefix.replace("\\\\", "\\"), "F", 1)
            if _is_perfluoroalkane_chain(candidate):
                return True
    return False


def _ftcas(smiles: str) -> bool:
    """n:2 Fluorotelomer carboxylic acids."""
    if not smiles.startswith("O=C(O)CC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=C(O)C", "F", 1))


def _ftucas(smiles: str) -> bool:
    """n:2 Fluorotelomer unsaturated carboxylic acids."""
    if not smiles.startswith("O=C(O)C=C(F)C"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=C(O)C=C(F)", "F", 1))


def _ftsas(smiles: str) -> bool:
    """n:2 Fluorotelomer sulfonic acids."""
    if not smiles.startswith("O=S(=O)(O)CCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=S(=O)(O)CC", "F", 1))


def _sfaenes(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    if x["C"] + x["F"] + x["H"] != x["nums"] or x["H"] == 0:
        return False
    for pattern, pfx in [("C=CC", "C=C"), ("/C=C/C", "/C=C/")]:
        if pattern in smiles:
            parts = smiles.split(pfx, 1)
            if len(parts) == 2:
                alkyl = parts[0]
                pfai = "F" + parts[1]
                if _is_pure_alkyl(alkyl) and _is_perfluoroalkane_chain(pfai):
                    return True
    return False


def _three_acids(smiles: str) -> bool:
    """n:3 Fluorotelomer carboxylic acids."""
    if not smiles.startswith("O=C(O)CCC"):
        return False
    return _is_perfluoroalkane_chain(smiles.replace("O=C(O)CC", "F", 1))


def _n1_ftohs(smiles: str) -> bool:
    """n:1 Fluorotelomer alcohols."""
    if not smiles.startswith("OCC"):
        return False
    return _pfais(smiles.replace("OC", "I"))


def _scfff(smiles: str) -> bool:
    return bool(re.search(r".*SCC(C\(F\)\(F\))+F", smiles))


def _fiif(smiles: str) -> bool:
    p1 = re.compile(r"F(C\(F\)\(F\))+CC\(I\)C+\(I\)C(C\(F\)\(F\))+F")
    p2 = re.compile(r"F(C\(F\)\(F\))+C+(C\(F\)\(F\))+F")
    return bool(p1.search(smiles) or p2.search(smiles))


def _ifcl(smiles: str) -> bool:
    p1 = re.compile(r".*C+\(I\)C(C\(F\)\(F\))+Cl")
    p2 = re.compile(r"FC\(F\)\(Cl\)(C\(F\)\(F\))+C+I")
    return bool(p1.search(smiles) or p2.search(smiles))


def _poooh(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)CC(O)COP(=O)(O)O")
    return mol.HasSubstructMatch(patt)


def _chun(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("CC(F)(F)CC(O)COC=O")
    patt2 = Chem.MolFromSmiles("COC(=O)O")
    return mol.HasSubstructMatch(patt1) and not mol.HasSubstructMatch(patt2)


def _n2oh(smiles: str) -> bool:
    return bool(re.search(r"^OC+C\(I\)C(C\(F\)\(F\))+F$", smiles))


def _ohi(smiles: str) -> bool:
    pattern = re.compile(r"^C+\(I\)C(C\(F\)\(F\))+F$")
    x = count_atoms(smiles)
    if x is None or pattern.search(smiles) is None:
        return False
    return (
        x["I"] + x["F"] + x["C"] + x["H"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"] + x["I"]) / 2 == 0
    )


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def classify_fluorotelomers(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a fluorotelomer-based substance.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if _ftis(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ftohs(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ftacs(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ftmacs(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _monoesters(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _diesters(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ftals(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ftcas(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCAs"]
    if _ftsas(smiles):
        return ["Polyfluoroalkyl acids", "PolyFSAs"]
    if _sfaenes(smiles):
        return ["PFAA precursors", "SFAenes"]
    if _three_acids(smiles):
        return ["Polyfluoroalkyl acids", "PolyFCAs"]
    if _n1_ftohs(smiles):
        return ["PFAA precursors", "n:1 FTOHs"]
    if _ohi(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _scfff(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _fiif(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _ifcl(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _poooh(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _chun(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    if _n2oh(smiles):
        return ["PFAA precursors", "n:2 fluorotelomer-based substances"]
    return None
