"""Classification result type."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationResult:
    """Structured result from :func:`classify`.

    Attributes
    ----------
    smiles:
        The input SMILES string.
    is_valid:
        ``True`` if RDKit could parse the SMILES.
    is_pfas:
        ``True`` for any PFAS class; ``False`` for Non-PFAS / Not-PFAS entries.
    pfas_class:
        Top-level category (e.g. ``"PFAAs"``, ``"PFAA precursors"``,
        ``"Non-PFAS"``).
    pfas_subclass:
        Finer-grained sub-category (e.g. ``"PFCAs"``, ``"PASFs"``).
    is_cyclic:
        ``True`` if a cyclic (ring-containing) SMILES was detected and the
        linear analogue was used during classification.
    """

    smiles: str
    is_valid: bool
    is_pfas: bool
    pfas_class: str
    pfas_subclass: str
    is_cyclic: bool

    @classmethod
    def invalid(cls, smiles: str) -> ClassificationResult:
        return cls(
            smiles=smiles,
            is_valid=False,
            is_pfas=False,
            pfas_class="Invalid SMILES",
            pfas_subclass="Invalid SMILES",
            is_cyclic=False,
        )
