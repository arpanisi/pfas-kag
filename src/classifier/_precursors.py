"""PFAA precursor classifiers.

Covers PASFs, FASAs, PAFs, PFAIs, PFALs, SFAs, HFCs, HFEs, HFOs, PFACs,
PFAKs, PFAenes, PAECFs, PolyFEAenes, PolyFEACs, perfluoroalkanes,
polyfluoroalkanes, and amide derivatives.
"""

from __future__ import annotations

import re

from rdkit import Chem

from ._atoms import count_atoms

# ---------------------------------------------------------------------------
# Helper — is this a bare perfluoroalkane (CnF(2n+2))?
# ---------------------------------------------------------------------------


def _is_perfluoroalkane_chain(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] == x["nums"]
        and x["C"] * 2 + 2 == x["F"]
        and x["C"] + 1 - x["F"] / 2 == 0
    )


def _is_pure_alkyl(smiles: str) -> bool:
    return len(set(smiles)) == 1 and "C" in smiles


# ---------------------------------------------------------------------------
# Individual detectors
# ---------------------------------------------------------------------------


def _pasfs(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("O=S(F)(C)=O")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 2 == x["F"]
        and "S1" not in smiles
        and x["O"] == 2
        and x["S"] == 1
        and mol.HasSubstructMatch(patt)
        and x["C"] + x["F"] + x["S"] + x["O"] == x["nums"]
        and not smiles.startswith("O=S1(=O)")
        and (smiles.startswith("O=S(=O)(F)") or smiles.startswith("O=S(F)(=O)"))
    )


def _fasas(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["H"] == 2
        and x["O"] == 2
        and x["N"] == 1
        and x["S"] == 1
        and x["C"] + x["F"] + x["S"] + x["O"] + x["N"] + x["H"] == x["nums"]
        and smiles.startswith("NS(=O)(=O)")
    )


def _pafs(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("O=C(C)F")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 == x["F"]
        and x["O"] == 1
        and x["C"] + x["F"] + x["O"] == x["nums"]
        and mol.HasSubstructMatch(patt)
        and smiles.startswith("O=C(F)")
    )


def _pfais(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 + 1 == x["F"]
        and x["I"] == 1
        and x["C"] + x["F"] + x["I"] == x["nums"]
        and ("I" in smiles)
    )


def _pfals(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_ketone = Chem.MolFromSmiles("CC(C)=O")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        (x["C"] - 1) * 2 + 1 == x["F"]
        and x["H"] == 1
        and x["O"] == 1
        and x["C"] + x["F"] + x["O"] + x["H"] == x["nums"]
        and smiles.startswith("O=C")
        and not smiles.startswith("O=C(F)")
        and not mol.HasSubstructMatch(patt_ketone)
    )


def _sfas(smiles: str) -> bool:
    pattern = re.compile(r"^C+(C\(F\)\(F\))+F$")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 0
        and x["H"] == x["F"]
        and pattern.search(smiles) is not None
    )


def _hfcs(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] == x["nums"]
        and x["H"] >= 1
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 0
    )


def _hfes(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("COC")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        mol.HasSubstructMatch(patt)
        and not smiles.startswith("OC")
        and "C(O)" not in smiles
        and x["C"] + x["O"] + x["F"] + x["H"] == x["nums"]
        and x["O"] >= 1
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 0
    )


def _hfos(smiles: str) -> bool:
    if smiles.startswith("C=CC"):
        candidate = smiles.replace("C=C", "F", 1)
        return _is_perfluoroalkane_chain(candidate)
    return False


def _perfluoroalkenes(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 == x["F"]
        and x["C"] + x["F"] == x["nums"]
        and x["C"] > 2
        and "=" in smiles
        and x["C"] + 1 - x["F"] / 2 == 1
    )


def _ccfcc(smiles: str) -> bool:
    return bool(re.search(r"C=C+(C\(F\)\(F\))+C+=C", smiles))


def _paecfs(smiles: str) -> bool:
    if "O=C(F)" not in smiles:
        return False
    candidate = smiles.replace("O=C(F)", "F")
    x = count_atoms(candidate)
    if x is None:
        return False
    return (
        x["F"] + x["C"] + x["O"] == x["nums"]
        and x["C"] + 1 - x["F"] / 2 == 0
    )


def _pfacs(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["nums"] == x["C"] + x["F"] + x["O"] + x["H"]
        and "=" not in smiles
        and x["H"] == 1
        and x["O"] == 1
        and smiles.startswith("OC")
    )


def _pfaks(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_acyl_f = Chem.MolFromSmiles("O=C(C)F")
    patt_ketone = Chem.MolFromSmiles("O=C(C)C")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] * 2 == x["F"] + x["H"]
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 1
        and x["nums"] == x["C"] + x["F"] + x["O"] + x["H"]
        and x["O"] == 1
        and not mol.HasSubstructMatch(patt_acyl_f)
        and mol.HasSubstructMatch(patt_ketone)
        and "=" in smiles
        and smiles.startswith("O=C")
    )


def _polyfea_enes(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt_ester = Chem.MolFromSmiles("O=C(C)O")
    patt_methyl_ester = Chem.MolFromSmiles("O=C(C)OC")
    p1 = re.compile(r"FC\(F\)=C\(F\)O(C\(F\)\(F\))+")
    p2 = re.compile(r"(C\(F\)\(F\))+OC\(F\)=C\(F\)F")
    p3 = re.compile(r"^C+O(C\(F\)\(F\))+F$")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] + x["O"] + x["Br"] + x["Cl"] + x["I"] == x["nums"]
        and "=" in smiles
        and not mol.HasSubstructMatch(patt_ester)
        and not mol.HasSubstructMatch(patt_methyl_ester)
        and (
            p1.search(smiles) is not None
            or p2.search(smiles) is not None
            or p3.search(smiles) is not None
        )
    )


def _amide_deri(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("O=C(N)C(F)(C)F")
    return mol.HasSubstructMatch(patt)


def _polyfea_cs(smiles: str) -> bool:
    """PolyFEACs — HFE-type alcohols (duomi in original)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("COC")
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        mol.HasSubstructMatch(patt)
        and "Cl" not in smiles
        and x["C"] + x["F"] + x["H"] + x["O"] == x["nums"]
        and x["O"] >= 1
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 0
    )


def _perfluoroalkanes(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] == x["nums"]
        and x["C"] * 2 + 2 == x["F"]
        and x["C"] + 1 - x["F"] / 2 == 0
    )


def _polyfluoroalkanes(smiles: str) -> bool:
    x = count_atoms(smiles)
    if x is None:
        return False
    return (
        x["C"] + x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"] + x["Cl"] + x["Br"] + x["I"]) / 2 == 0
    )


# ---------------------------------------------------------------------------
# Alkyl-FASA compound families (N-alkyl sulfonamide precursors)
# ---------------------------------------------------------------------------


def _alkyl_fasas(smiles: str) -> bool:
    if "NS(=O)(=O)" not in smiles:
        return False
    parts = smiles.split("NS(=O)(=O)", 1)
    alkyl = parts[0]
    fasa = "NS(=O)(=O)" + parts[1]
    return _is_pure_alkyl(alkyl) and _fasas(fasa)


def _alkyl_fases(smiles: str) -> bool:
    if "N(CCO)S(=O)(=O)" in smiles:
        parts = smiles.split("N(CCO)S(=O)(=O)", 1)
        alkyl = parts[0]
        fasa = "NS(=O)(=O)" + parts[1]
        return _is_pure_alkyl(alkyl) and _fasas(fasa)
    if smiles.startswith("O=S(=O)(NCCO)"):
        fasa = "NS(=O)(=O)" + smiles.split("O=S(=O)(NCCO)", 1)[1]
        return _fasas(fasa)
    return False


def _alkyl_fasacs(smiles: str) -> bool:
    if not (smiles.startswith("C=CC(=O)OCCN") and "S(=O)(=O)" in smiles):
        return False
    rest = smiles.split("C=CC(=O)OCCN", 1)[1]
    parts = rest.split("S(=O)(=O)", 1)
    alkyl = parts[0].strip("()")
    if alkyl == parts[0]:
        return False
    fasa = "NS(=O)(=O)" + parts[1]
    return _is_pure_alkyl(alkyl) and _fasas(fasa)


def _alkyl_fasmacs(smiles: str) -> bool:
    if not (smiles.startswith("C=C(C)C(=O)OCCN") and "S(=O)(=O)" in smiles):
        return False
    rest = smiles.split("C=C(C)C(=O)OCCN", 1)[1]
    parts = rest.split("S(=O)(=O)", 1)
    alkyl = parts[0].strip("()")
    if alkyl == parts[0]:
        return False
    fasa = "NS(=O)(=O)" + parts[1]
    return _is_pure_alkyl(alkyl) and _fasas(fasa)


def _alkyl_fasaas(smiles: str) -> bool:
    if "N(CC(=O)O)S(=O)(=O)" in smiles:
        parts = smiles.split("N(CC(=O)O)S(=O)(=O)", 1)
        alkyl = parts[0]
        fasa = "NS(=O)(=O)" + parts[1]
        return _is_pure_alkyl(alkyl) and _fasas(fasa)
    if smiles.startswith("O=C(O)CNS(=O)(=O)"):
        fasa = "NS(=O)(=O)" + smiles.split("O=C(O)CNS(=O)(=O)", 1)[1]
        return _fasas(fasa)
    return False


def _soo_pattern(smiles: str) -> bool:
    p1 = re.compile(r".*N.*S\(=O\)\(=O\)(C\(F\)\(F\))+F")
    p2 = re.compile(r"O=S\(=O\).*N.*(C\(F\)\(F\))+F")
    return bool(p1.search(smiles) or p2.search(smiles))


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def classify_precursors(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a PFAA precursor or related compound.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if _perfluoroalkanes(smiles):
        return ["Other PFASs", "Perfluoroalkanes"]

    mol = Chem.MolFromSmiles(smiles)
    patt_ether = Chem.MolFromSmiles("FC(F)(OC(F)(C)F)C")
    if mol is not None and mol.HasSubstructMatch(patt_ether):
        x = count_atoms(smiles)
        if x is not None and (
            x["C"] + x["F"] + x["O"] == x["nums"]
            and x["C"] * 2 + 2 == x["F"]
            and x["O"] >= 1
            and x["C"] + 1 - x["F"] / 2 == 0
        ):
            return ["Other PFASs", "Perfluoroalkylethers"]

    if _alkyl_fasas(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _alkyl_fases(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _alkyl_fasacs(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _alkyl_fasmacs(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _alkyl_fasaas(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _soo_pattern(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _pasfs(smiles):
        return ["PFAA precursors", "PASFs"]
    if _fasas(smiles):
        return ["PFAA precursors", "PASF-based substances"]
    if _pafs(smiles):
        return ["PFAA precursors", "PACFs"]
    if _pfais(smiles):
        return ["PFAA precursors", "PFAIs"]
    if _pfals(smiles):
        return ["PFAA precursors", "PFALs"]
    if _sfas(smiles):
        return ["PFAA precursors", "SFAs"]
    if _hfcs(smiles):
        return ["PFAA precursors", "HFCs"]
    if _hfes(smiles):
        return ["PFAA precursors", "HFEs"]
    if _hfos(smiles):
        return ["PFAA precursors", "HFOs"]
    if _ccfcc(smiles):
        return ["PFAA precursors", "HFOs"]
    if _perfluoroalkenes(smiles):
        return ["PFAA precursors", "PFAenes"]
    if _paecfs(smiles):
        return ["PFAA precursors", "PAECFs"]
    if _pfacs(smiles):
        return ["PFAA precursors", "PFACs"]
    if _pfaks(smiles):
        return ["PFAA precursors", "PFAKs"]
    if _polyfea_enes(smiles):
        return ["PFAA precursors", "PolyFEAenes"]
    if _amide_deri(smiles):
        return ["Other PFASs", "Amide derivatives"]
    if _polyfea_cs(smiles):
        return ["PFAA precursors", "PolyFEACs"]
    if _polyfluoroalkanes(smiles):
        return ["Other PFASs", "Polyfluoroalkanes"]
    return None
