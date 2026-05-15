"""Side-chain fluorinated aromatic classifiers.

Covers a large family of aromatic scaffolds with perfluoroalkyl side chains,
including benzoic acid esters, sulfones, amides, phosphines, heterocycles,
and related derivatives.
"""

from __future__ import annotations

import re

from rdkit import Chem

from ._atoms import count_atoms


def _oso(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)S(=O)(=O)c1ccccc1")
    return mol.HasSubstructMatch(patt)


def _cfcoo(smiles: str) -> bool:
    return bool(re.search(r"O=C\(O\)c1ccc\((C\(F\)\(F\))+F\)cc1", smiles))


def _oosof(smiles: str) -> bool:
    p1 = re.compile(r"Cc1ccc\(S\(=O\)\(=O\)OC+(C\(F\)\(F\))+F\)cc1")
    p2 = re.compile(r"Cc1ccc\(S\(=O\)\(=O\)OC(C\(F\)\(F\))+C\(F\)F\)cc1")
    p3 = re.compile(
        r"Cc1ccc\(S\(=O\)\(=O\)OC+(C\(F\)\(F\))+COS\(=O\)\(=O\)c2ccc\(C\)cc2\)cc1"
    )
    return bool(p1.search(smiles) or p2.search(smiles) or p3.search(smiles))


def _ffoncc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmarts("CC(F)(F)C(=O)Nc1ccccc1")
    p1 = re.compile(r"Cc1cc\(C\(F\)\((C\(F\)\(F\)F\))+cc\(C\)c1NC\(=O\)c1c+")
    p2 = re.compile(r"c2c+")
    return mol.HasSubstructMatch(patt) or (
        p1.search(smiles) is not None and p2.search(smiles) is not None
    )


def _coffoc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmarts("O=C(CF)c1ccccc1")
    patt2 = Chem.MolFromSmiles("CC(F)(F)C(=O)CC(=O)c1ccccc1")
    return mol.HasSubstructMatch(patt1) or mol.HasSubstructMatch(patt2)


def _sooocff(smiles: str) -> bool:
    p1 = re.compile(r"c1c(.*?)OS\(=O\)\(=O\)(C\(F\)\(F\))+F")
    p2 = re.compile(r"O=S\(=O\)\(Oc1c.*?\)(C\(F\)\(F\))+F")
    return bool(p1.search(smiles) or p2.search(smiles))


def _ffooc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)C(=O)Oc1ccccc1")
    p1 = re.compile(r"COC\(=O\)c1ccc\((C\(F\)\(F\))+F\)cc1")
    p2 = re.compile(r"COC\(=O\)c1cccc\((C\(F\)\(F\))+F\)c1")
    return (
        mol.HasSubstructMatch(patt)
        or p1.search(smiles) is not None
        or p2.search(smiles) is not None
    )


def _nncff(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1cnc[nH]1")
    return mol.HasSubstructMatch(patt)


def _hoofs(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(=O)CC(=O)c1cccs1")
    pat = re.compile(r"C\(=O\)(C\(F\)\(F\))+")
    return mol.HasSubstructMatch(patt) and pat.search(smiles) is not None


def _cccsf(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1cccs1")
    return mol.HasSubstructMatch(patt)


def _osonc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CNC(=O)C(F)F")
    return mol.HasSubstructMatch(patt)


def _cscco(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CSc1c(C)ccc(C(=O)O)c1C")
    pattern = re.compile(r"c\(C\(F\)\(C\(F\)\(F\)F\)C\(F\)\(F\)F\)c")
    return mol.HasSubstructMatch(patt) and pattern.search(smiles) is not None


def _ffccfc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("c1ccc2c(c1)CCC2")
    return mol.HasSubstructMatch(patt)


def _fccfoc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("C/C(F)=C(/F)Oc1ccccc1")
    p1 = re.compile(r"=C\(F\)(C\(F\)\(F\))+F")
    p2 = re.compile(r"=C\(\\F\)(C\(F\)\(F\))+F")
    return mol.HasSubstructMatch(patt) and (
        p1.search(smiles) is not None or p2.search(smiles) is not None
    )


def _cfccc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("FC(F)(c1ccccc1)C(F)(F)c1ccccc1")
    return mol.HasSubstructMatch(patt)


def _cnff(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)c1ccccn1")
    return mol.HasSubstructMatch(patt)


def _fnnh(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1cc[nH]n1")
    return mol.HasSubstructMatch(patt)


def _nff(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1ccc[nH]1")
    return mol.HasSubstructMatch(patt)


def _cffcn(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)CNc1ccccc1")
    return mol.HasSubstructMatch(patt)


def _cccnnf(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("CC(F)(F)c1nc(C(C)(F)F)nc(C(C)(F)F)n1")
    patt2 = Chem.MolFromSmiles("CC(F)(F)COc1ncncn1")
    return mol.HasSubstructMatch(patt1) or mol.HasSubstructMatch(patt2)


def _fsoon(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("CC(F)(F)S(=O)(=O)Nc1ccccc1")
    patt2 = Chem.MolFromSmiles("CN(CCOC(N)=O)S(=O)(=O)C(C)(F)F")
    patt3 = Chem.MolFromSmiles(
        "CO/C(O)=N/c1cccc(/N=C(\\O)OCCCCN(C)S(=O)(=O)C(C)(F)F)c1"
    )
    patt4 = Chem.MolFromSmarts("CC(F)(F)S(=O)(=O)NCc1ccccc1")
    return (
        mol.HasSubstructMatch(patt1)
        or mol.HasSubstructMatch(patt2)
        or (patt3 is not None and mol.HasSubstructMatch(patt3))
        or mol.HasSubstructMatch(patt4)
    )


def _fnnfc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1nc2ccccc2[nH]1")
    return mol.HasSubstructMatch(patt)


def _fonon(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)c1c[nH]c(=O)[nH]c1=O")
    return mol.HasSubstructMatch(patt)


def _nnoffc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)C(=O)N/N=C/c1ccccc1")
    return mol.HasSubstructMatch(patt)


def _cnof(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles(
        "O=C(Nc1ccccc1)C1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F"
    )
    return mol.HasSubstructMatch(patt)


def _sscf(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("FC1(F)C(c2ccsc2)=C(c2ccsc2)C(F)(F)C1(F)F")
    return mol.HasSubstructMatch(patt)


def _foccnno(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("C/C(=C\\C(=O)C(C)(F)F)NNC(=O)c1ccccc1")
    return mol.HasSubstructMatch(patt)


def _fffc(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("FC(F)(F)C(F)(c1ccccc1)C(F)(F)F")
    x = count_atoms(smiles)
    if mol.HasSubstructMatch(patt):
        return True
    if x is None:
        return False
    return (
        x["C"] + x["H"] + x["F"] == x["nums"]
        and x["C"] + 1 - (x["F"] + x["H"]) / 2 == 4
    )


def _ppfpff(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("c1ccc(P(c2ccccc2)c2ccccc2)cc1")
    return mol.HasSubstructMatch(patt)


def _scf(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt = Chem.MolFromSmiles("CC(F)(F)Sc1ccccc1")
    return mol.HasSubstructMatch(patt)


def _occof(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    patt1 = Chem.MolFromSmiles("FC(F)COc1ccccc1")
    patt2 = Chem.MolFromSmiles("FC(F)Oc1ccccc1")
    patt3 = Chem.MolFromSmiles("CC(F)(F)CCCOc1ccccc1")
    return (
        mol.HasSubstructMatch(patt1)
        or mol.HasSubstructMatch(patt2)
        or mol.HasSubstructMatch(patt3)
    )


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------

_LABEL = ["other PFASs", "side-chain fluorinated aromatics"]


def classify_side_chain(smiles: str) -> list[str] | None:
    """Try to classify *smiles* as a side-chain fluorinated aromatic.

    Returns ``[class, subclass]`` on match, ``None`` otherwise.
    """
    if _ppfpff(smiles):
        return _LABEL
    if _oso(smiles):
        return _LABEL
    if _nncff(smiles):
        return _LABEL
    if _hoofs(smiles):
        return _LABEL
    if _cccsf(smiles):
        return _LABEL
    if _sooocff(smiles):
        return _LABEL
    if _osonc(smiles):
        return _LABEL
    if _coffoc(smiles):
        return _LABEL
    if _cscco(smiles):
        return _LABEL
    if _cfcoo(smiles):
        return _LABEL
    if _oosof(smiles):
        return _LABEL
    if _ffoncc(smiles):
        return _LABEL
    if _ffooc(smiles):
        return _LABEL
    if _ffccfc(smiles):
        return _LABEL
    if _fccfoc(smiles):
        return _LABEL
    if _cfccc(smiles):
        return _LABEL
    if _cnff(smiles):
        return _LABEL
    if _fnnh(smiles):
        return _LABEL
    if _cffcn(smiles):
        return _LABEL
    if _nff(smiles):
        return _LABEL
    if _cccnnf(smiles):
        return _LABEL
    if _fsoon(smiles):
        return _LABEL
    if _fnnfc(smiles):
        return _LABEL
    if _fonon(smiles):
        return _LABEL
    if _nnoffc(smiles):
        return _LABEL
    if _cnof(smiles):
        return _LABEL
    if _sscf(smiles):
        return _LABEL
    if _foccnno(smiles):
        return _LABEL
    if _fffc(smiles):
        return _LABEL
    if _scf(smiles):
        return _LABEL
    if _occof(smiles):
        return _LABEL
    return None
