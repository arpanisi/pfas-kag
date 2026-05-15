"""Atom counting utilities for PFAS classification."""

from __future__ import annotations

from rdkit import Chem

_TRACKED = ("C", "H", "F", "O", "N", "S", "Cl", "Br", "I", "P")


def count_atoms(smiles: str) -> dict[str, int] | None:
    """Return a per-element atom count for *smiles*.

    The returned dictionary has keys for each element in ``_TRACKED`` plus
    ``'nums'`` which is the total heavy-atom count plus implicit/explicit H's
    (mirroring the behaviour of the original ``count_Atom`` helper).

    Returns ``None`` if the SMILES is invalid or empty.
    """
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    counts: dict[str, int] = {el: 0 for el in _TRACKED}
    total_h = 0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        total_h += atom.GetTotalNumHs()

    counts["H"] = total_h
    counts["nums"] = mol.GetNumAtoms() + total_h
    return counts
