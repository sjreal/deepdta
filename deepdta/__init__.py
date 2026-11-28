"""DeepDTA — PyTorch port for Apple Silicon.

Faithful reimplementation of the ``build_combined_categorical`` model from
https://github.com/hkmztrk/DeepDTA (Öztürk et al., 2018, Bioinformatics),
so it runs natively on Apple Silicon (M1/MPS) instead of TensorFlow 1.x.
"""

from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.graphdta import GINConvNet
from deepdta.model import DeepDTA

__all__ = ["DeepDTA", "DeepDTAGenAffinity", "GINConvNet"]
