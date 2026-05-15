"""PFAS molecular classifier.

Public API
----------
.. code-block:: python

    from src.classifier import classify, ClassificationResult

    result = classify("O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
    print(result.pfas_class)    # "PFAAs"
    print(result.pfas_subclass) # "PFCAs"
    print(result.is_pfas)       # True

Classification hierarchy
------------------------
- **PFAAs**: PFCAs, PFSAs, PFSIAs, PFECAs, PFESAs, PFPAs, PFPIAs, PFdiCAs,
  PFdiSAs, PFCA-anhydrides, PFCA-ester derivatives, PFSA derivatives
- **PFAA precursors**: PASFs, PASF-based substances, PACFs, PFAIs, PFALs,
  SFAs, HFCs, HFEs, HFOs, PFAenes, PAECFs, PFACs, PFAKs, PolyFEAenes,
  PolyFEACs, n:2/n:1 fluorotelomer-based substances, SFAenes, PolyFAenes,
  Sulfonyl chloride, Acid chloride
- **Polyfluoroalkyl acids**: PolyFCAs, PolyFECAs, PolyFESAs, PolyFSAs,
  PolyFSA derivatives, PolyFCA derivatives
- **Other PFASs**: Perfluoroalkanes, Polyfluoroalkanes, Perfluoroalkylethers,
  Perfluoroalkyl-tert-amines, PFPEs, Si PFASs, Aromatic PFASs, Amide
  derivatives, PFAS derivatives, side-chain fluorinated aromatics
- **Non-PFAS**: molecules without a fluorocarbon unit
"""

from ._pipeline import classify
from ._result import ClassificationResult

__all__ = ["classify", "ClassificationResult"]
