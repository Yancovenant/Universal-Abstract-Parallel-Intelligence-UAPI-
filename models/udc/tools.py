from __future__ import annotations
import numpy as np

from PIL import Image
from io import BytesIO
import zlib
import hashlib


# Utility: convert input to raw bytes
def convert_to_raw_bytes(data, mode='auto'):
    """
    Accepts:
     - bytes object => returns it
     - str => encoded as utf-8 bytes
     - PIL Image => saved as PNG bytes
     - file-like (BytesIO) => getvalue()
    """
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode('utf-8')
    if hasattr(data, 'read'):
        # file-like
        return data.read()
    if isinstance(data, Image.Image):
        out = BytesIO()
        data.save(out, format='PNG')
        return out.getvalue()
    raise ValueError("Unsupported data type for to_raw_bytes; provide bytes, str, PIL.Image, or file-like.")


# Primitive number sequence (0-255)
def _get_byte_sequence(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.uint8).astype(np.int32)


# Compute 256-d histogram (counts normalized)
def _byte_histogram(seq: np.ndarray) -> np.ndarray:
    hist = np.bincount(seq, minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return hist
    return hist / total

def histogram(data:bytes) -> np.ndarray:
    """
    Accepts raw bytes, returns normalized 256-d histogram.
    """
    seq = _get_byte_sequence(data)
    hist = _byte_histogram(seq)
    return hist


# Shannon entropy (in bits) of byte distribution
def shannon_entropy(hist: np.ndarray) -> float:
    """Compute Shannon entropy of histogram."""
    p = hist[hist > 0]
    return -np.sum(p * np.log2(p))


# zlib compression ratio (smaller = more compressible)
def compression_ratio(data: bytes) -> float:
    compressed = zlib.compress(data)
    if len(data) == 0:
        return 1.0
    return len(compressed) / len(data)


# Simple rolling hash (sha256 of whole bytes) -> hex digest as feature
# Future will add more complex rolling hash
# this is still not a rolling hash, just a placeholder
def rolling_hash_hex(b: bytes):
    return hashlib.sha256(b).hexdigest()
