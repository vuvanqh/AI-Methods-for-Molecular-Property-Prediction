import gc
import threading
from pathlib import Path

import numpy as np
import torch

from ..config import chemeleonSettings
from ..models.chemeleon import ChemeleonRepr
from .base_embeddings import BaseEmbeddings


class ChemeleonEmbeddings(BaseEmbeddings):
    name = "mol-chemeleon"

    def __init__(
        self,
        device: str = "cpu",
        checkpoint: str | None = chemeleonSettings.checkpoint,
    ):
        super().__init__(device)
        self.checkpoint = checkpoint
        # stored vectors are keyed by version, so a fine-tuned model must never share the pretrained one's
        self.version = (
            "chemeleon" if checkpoint is None else f"chemeleon-ft-{Path(checkpoint).parent.name}"
        )
        self._lock = threading.Lock()
        self._unload_timer: threading.Timer | None = None

    def load(self):
        """
        Load the CheMeleon model into memory.
        """
        if self.model is None:
            self.model = ChemeleonRepr(
                pretrained_model_path=self.checkpoint,
                batch_size=chemeleonSettings.batch_size,
                use_cuda=torch.cuda.is_available() and self.device == "cuda",
            )
        return self.model

    def unload(self):
        """
        Unload the CheMeleon model from memory to free up resources.
        """
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            if self.model is not None:
                del self.model
                self.model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _restart_unload_timer(self):
        if self._unload_timer is not None:
            self._unload_timer.cancel()
        self._unload_timer = threading.Timer(
            chemeleonSettings.idle_unload_seconds, self.unload
        )
        self._unload_timer.daemon = True
        self._unload_timer.start()

    def embedd(self, smiles: str) -> np.ndarray:
        """
        Generate embeddings for a given SMILES string using the CheMeleon model.

        Args:
            smiles (str): The SMILES string of the molecule.
        """
        return self.embedd_batch([smiles])[0]

    def embedd_batch(self, smiles: list[str]) -> np.ndarray:
        with self._lock:
            model = self.load()
            embeddings = np.asarray(model.get_repr(smiles), dtype=np.float32)
            self._restart_unload_timer()

        return embeddings
