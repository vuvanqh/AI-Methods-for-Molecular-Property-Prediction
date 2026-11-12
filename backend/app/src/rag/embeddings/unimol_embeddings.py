import gc
from pathlib import Path

import torch
from unimol_tools import UniMolRepr
from ..config import unimolSettings
import numpy as np
from .base_embeddings import BaseEmbeddings
import threading


class UniMolEmbeddings(BaseEmbeddings):
    name = "unimol"

    def __init__(
        self, device: str = "cuda", checkpoint: str | None = unimolSettings.unimol_checkpoint
    ):
        self.device = device
        self.checkpoint = checkpoint
        # stored vectors are keyed by version, so a fine-tuned model must never share the pretrained one's
        self.version = (
            unimolSettings.model_name
            if checkpoint is None
            else f"{unimolSettings.model_name}-ft-{Path(checkpoint).parent.name}"
        )
        self.model = None
        self._lock = threading.Lock()
        self._unload_timer: threading.Timer | None = None

    def load(self):
        """
        Load the UniMol model into memory.
        """
        if self.model is None:
            self.model = UniMolRepr(
                use_cuda=torch.cuda.is_available() and self.device == "cuda",
                model_name=unimolSettings.model_name,
                remove_hs=unimolSettings.remove_hydrogens,
                batch_size=unimolSettings.batch_size,
                pretrained_model_path=self.checkpoint,  # dict.txt is read from the same folder
            )
        return self.model

    def unload(self):
        """
        Unload the UniMol model from memory to free up resources.
        """
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
                gc.collect()
                torch.cuda.empty_cache()

    def _restart_unload_timer(self):
        if self._unload_timer is not None:
            self._unload_timer.cancel()
        self._unload_timer = threading.Timer(
            unimolSettings.idle_unload_seconds, self.unload
        )
        self._unload_timer.daemon = True
        self._unload_timer.start()

    def embedd(self, smiles: str) -> np.ndarray:
        """
        Generate embeddings for a given SMILES string using the UniMol model.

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


unimol_embeddings = UniMolEmbeddings()
