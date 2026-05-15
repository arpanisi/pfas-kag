"""Language-model and BERT-based molecular featurizers.

Each featurizer takes SMILES strings as input, tokenizes them with the
model's own tokenizer, and extracts a fixed-size embedding vector per
molecule via CLS-token or mean-pooling over the token sequence.

Models are lazy-loaded on the first call to :meth:`featurize` and cached for
subsequent calls.  All models are downloaded automatically from the
HuggingFace Hub on first use.

Classes
-------
- :class:`Mol2VecFeaturizer`   — Word2Vec over molecular substructure "sentences" (300-dim)
- :class:`ChemBERTaFeaturizer` — RoBERTa pre-trained on 77 M SMILES from PubChem
- :class:`MoLFormerFeaturizer` — IBM linear-attention transformer on 1.1 B SMILES
- :class:`SMOLEBERTFeaturizer` — BERT pre-trained on augmented SMILES strings

Dependencies
------------
:class:`Mol2VecFeaturizer`:
    pip install mol2vec gensim

Transformer-based classes:
    pip install transformers torch

GPU / Apple Silicon is used automatically when available.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from .base import MoleculeFeaturizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mol2Vec
# ---------------------------------------------------------------------------

_MOL2VEC_MODEL_URL = (
    "https://raw.githubusercontent.com/samoturk/mol2vec/master/examples/models/model_300dim.pkl"
)
_MOL2VEC_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "pfas_featurizers", "mol2vec")
_MOL2VEC_MODEL_FILE = os.path.join(_MOL2VEC_CACHE_DIR, "model_300dim.pkl")


class Mol2VecFeaturizer(MoleculeFeaturizer):
    """Mol2Vec: Word2Vec embeddings over molecular substructure sentences (300-dim).

    Molecules are tokenized into "substructure sentences" using circular Morgan
    environments at a given radius.  Each sentence is then embedded using a
    pre-trained Word2Vec model, and the embedding is the sum of token vectors.

    The pre-trained model (300-dim, radius 1, trained on ~20 M molecules) is
    downloaded automatically on first use from the DeepChem S3 bucket and
    cached in ``~/.cache/pfas_featurizers/mol2vec/``.

    Args:
        model_path: Path to a custom ``gensim`` Word2Vec model file.  When
            *None* (default) the canonical pre-trained model is downloaded
            automatically.
        radius: Substructure radius used to build Morgan sentences.  Must
            match the radius the Word2Vec model was trained with (default 1).
        unseen: Token substituted for substructures absent from the model
            vocabulary.  ``"UNK"`` is the conventional choice.

    Requires:
        pip install mol2vec gensim
    """

    OUTPUT_DIM = 300

    def __init__(
        self,
        model_path: str | None = None,
        radius: int = 1,
        unseen: str = "UNK",
    ) -> None:
        self._model_path = model_path
        self._radius = radius
        self._unseen = unseen
        self._model: Any = None

    @property
    def name(self) -> str:
        return "mol2vec_300"

    @property
    def output_dim(self) -> int:
        return self.OUTPUT_DIM

    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from gensim.models import word2vec
        except ImportError as exc:
            raise ImportError("pip install mol2vec gensim") from exc

        path = self._model_path or self._ensure_pretrained()
        logger.info("Loading Mol2Vec model from %s …", path)
        self._model = word2vec.Word2Vec.load(path)

    @staticmethod
    def _ensure_pretrained() -> str:
        if os.path.exists(_MOL2VEC_MODEL_FILE):
            return _MOL2VEC_MODEL_FILE

        import urllib.request

        os.makedirs(_MOL2VEC_CACHE_DIR, exist_ok=True)
        logger.info("Downloading Mol2Vec pre-trained model …")
        urllib.request.urlretrieve(_MOL2VEC_MODEL_URL, _MOL2VEC_MODEL_FILE)
        return _MOL2VEC_MODEL_FILE

    # ------------------------------------------------------------------

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        self._load_model()

        try:
            from mol2vec.features import mol2alt_sentence
        except ImportError as exc:
            raise ImportError("pip install mol2vec gensim") from exc

        wv = self._model.wv
        # Gensim 4 replaced wv.vocab with wv.key_to_index
        vocab = set(wv.key_to_index)
        unseen_vec = wv[self._unseen] if self._unseen in vocab else np.zeros(wv.vector_size)

        features, valid = [], []
        for i, smi in enumerate(smiles):
            mol = self._parse(smi)
            if mol is None:
                continue
            try:
                sentence = mol2alt_sentence(mol, self._radius)
                vecs = [wv[tok] if tok in vocab else unseen_vec for tok in sentence]
                if not vecs:
                    logger.debug("Empty sentence for: %s", smi)
                    continue
                features.append(np.sum(vecs, axis=0).astype(np.float32))
                valid.append(i)
            except Exception:
                logger.debug("Mol2Vec failed for: %s", smi)

        if not features:
            return np.empty((0, self.OUTPUT_DIM), dtype=np.float32), valid

        return np.array(features, dtype=np.float32), valid


# ---------------------------------------------------------------------------
# Shared HuggingFace base
# ---------------------------------------------------------------------------


class _HuggingFaceFeaturizer(MoleculeFeaturizer):
    """Internal base for transformer-based featurizers.

    Handles lazy model loading, device selection, batched inference, and
    two pooling strategies (CLS token or mean over all tokens).
    """

    #: Override in subclasses with the default HuggingFace model identifier.
    DEFAULT_MODEL_ID: str

    def __init__(
        self,
        model_id: str | None = None,
        pooling: str = "cls",
        batch_size: int = 32,
        device: str = "auto",
        trust_remote_code: bool = False,
        revision: str | None = None,
    ) -> None:
        if pooling not in ("cls", "mean"):
            raise ValueError("pooling must be 'cls' or 'mean'")
        self._model_id = model_id or self.DEFAULT_MODEL_ID
        self._pooling = pooling
        self._batch_size = batch_size
        self._device = self._resolve_device(device)
        self._trust_remote_code = trust_remote_code
        self._revision = revision  # pin a commit/tag for reproducible inference
        self._tokenizer: Any = None
        self._model: Any = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def output_dim(self) -> int | None:
        if self._model is None:
            return None
        return self._model.config.hidden_size

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("pip install transformers torch") from exc

        logger.info("Loading %s onto %s …", self._model_id, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            revision=self._revision,
            trust_remote_code=self._trust_remote_code,
        )
        self._model = (
            AutoModel.from_pretrained(
                self._model_id,
                revision=self._revision,
                trust_remote_code=self._trust_remote_code,
            )
            .to(self._device)
            .eval()
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        import torch

        inputs = self._tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        hidden = outputs.last_hidden_state  # (B, L, H)

        if self._pooling == "cls":
            emb = hidden[:, 0, :]
        else:
            # mean over non-padding tokens
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

        return emb.cpu().float().numpy()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def featurize(self, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
        self._load()

        embeddings, valid = [], []
        for batch_start in range(0, len(smiles), self._batch_size):
            batch_smiles = smiles[batch_start : batch_start + self._batch_size]
            # Validate SMILES before sending to the tokenizer
            batch_valid_local, batch_valid_global, batch_clean = [], [], []
            for local_i, smi in enumerate(batch_smiles):
                mol = self._parse(smi)
                if mol is not None:
                    batch_valid_local.append(local_i)
                    batch_valid_global.append(batch_start + local_i)
                    batch_clean.append(smi)

            if not batch_clean:
                continue

            try:
                embs = self._embed_batch(batch_clean)
                embeddings.append(embs)
                valid.extend(batch_valid_global)
            except Exception as exc:
                logger.warning(
                    "Batch [%d:%d] failed (%s); skipping.",
                    batch_start,
                    batch_start + self._batch_size,
                    exc,
                )

        if not embeddings:
            return np.empty((0,), dtype=np.float32), valid

        return np.concatenate(embeddings, axis=0).astype(np.float32), valid

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"


# ---------------------------------------------------------------------------
# ChemBERTa
# ---------------------------------------------------------------------------


class ChemBERTaFeaturizer(_HuggingFaceFeaturizer):
    """ChemBERTa: RoBERTa pre-trained on 77 million SMILES from PubChem.

    The *MTR* (Multi-Task Regression) variant is used by default; it was
    fine-tuned on multiple physicochemical property tasks and produces more
    informative embeddings than the plain MLM pre-training variant.

    Args:
        model_id: HuggingFace model identifier.  Useful alternatives:
            - ``"DeepChem/ChemBERTa-77M-MLM"`` — masked language model only
            - ``"seyonec/ChemBERTa-zinc-base-v1"`` — original zinc-trained model
        pooling: ``"cls"`` (default) or ``"mean"`` pooling over tokens.
        batch_size: Number of SMILES per forward pass.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.
    """

    DEFAULT_MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"

    @property
    def name(self) -> str:
        return f"chemberta_{self._pooling}"


# ---------------------------------------------------------------------------
# MoLFormer
# ---------------------------------------------------------------------------


class MoLFormerFeaturizer(_HuggingFaceFeaturizer):
    """MoLFormer-XL: IBM linear-attention transformer trained on 1.1 B SMILES.

    MoLFormer uses a linear-attention mechanism that scales efficiently to long
    SMILES sequences.  The ``ibm/MoLFormer-XL-both-10pct`` checkpoint was
    trained on 10 % of the full dataset (ZINC + PubChem) and is publicly
    available.

    Args:
        model_id: HuggingFace model identifier.
        pooling: ``"cls"`` (default) or ``"mean"`` pooling over tokens.
        batch_size: Number of SMILES per forward pass.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.

    Note
    ----
    This model requires ``trust_remote_code=True`` because IBM ships custom
    modelling code alongside the checkpoint.
    """

    DEFAULT_MODEL_ID = "ibm/MoLFormer-XL-both-10pct"

    def __init__(self, model_id: str | None = None, **kwargs) -> None:
        # MoLFormer ships custom modeling code; remote code must be trusted.
        kwargs.setdefault("trust_remote_code", True)
        super().__init__(model_id=model_id, **kwargs)

    @property
    def name(self) -> str:
        return f"molformer_{self._pooling}"


# ---------------------------------------------------------------------------
# SMOLE-BERT
# ---------------------------------------------------------------------------


class SMOLEBERTFeaturizer(_HuggingFaceFeaturizer):
    """SMOLE-BERT: BERT pre-trained on SMILES with augmentation.

    Trained on canonical and enumerated (augmented) SMILES strings, making it
    robust to non-canonical SMILES inputs.  Hidden size: 768 (BERT-base).

    Args:
        model_id: HuggingFace model identifier.
            Alternative: ``"jonghyunlee/ChemBERT_ChEMBL_pretrained"``
        pooling: ``"cls"`` (default) or ``"mean"`` pooling over tokens.
        batch_size: Number of SMILES per forward pass.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.
    """

    DEFAULT_MODEL_ID = "unikei/bert-base-smiles"

    @property
    def name(self) -> str:
        return f"smolebert_{self._pooling}"
