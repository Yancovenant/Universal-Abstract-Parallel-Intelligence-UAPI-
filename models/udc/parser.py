from __future__ import annotations
import numpy as np
import os
import glob

from .tools import convert_to_raw_bytes, histogram, shannon_entropy, compression_ratio, rolling_hash_hex


def _histogram_to_signature(hist: np.ndarray, k: int = 16, svd_basis: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        If svd_basis is None, perform SVD on 256x256 identity-ish basis (simple PCA approximation).
        For prototype, we will compute an on-the-fly orthonormal basis using SVD of identity (stable) or allow passing a precomputed basis.
        """
        # For reproducibility: build a deterministic basis using DCT-like transform (discrete cosine basis)
        # But simplest: use truncated SVD of 256x256 DCT matrix; here we'll use np.fft.rfft on identity for basis-like behavior.
        # For prototype, we'll compute PCA from the single vector by embedding into circulant shifts (cheap trick).
        v = hist.astype(np.float64)
        if svd_basis is None:
            # Construct circulant matrix of shifted histograms for a small basis and do SVD.
            # This is an inexpensive way to generate a basis capturing local variations.
            shifts = []
            for shift in range(16):  # build 16 shifted versions
                shifts.append(np.roll(v, shift))
            M = np.stack(shifts, axis=0)  # 16 x 256
            # SVD on M -> left singular vectors U, singular values s, right singular vectors Vt (Vt shape 256x256)
            U, s, Vt = np.linalg.svd(M, full_matrices=False)
            basis = Vt[:k, :]  # k x 256
        else:
            basis = svd_basis  # user-provided basis
        sig = basis.dot(v)  # k-d signature (may be negative/positive)
        # normalize signature
        if np.linalg.norm(sig) > 0:
            sig = sig / np.linalg.norm(sig)
        return sig, basis


# Top-level function: compute UDC signature and primitives
def signature(data, k=16, svd_basis=None):
    b = convert_to_raw_bytes(data)
    while not isinstance(b, bytes):
         b = convert_to_raw_bytes(b)
    
    # 1. Get the value of entropy and histogram.
    # used for enrihching the signature info

    hist = histogram(b)

    # For byte distributions:
    # ~0–2 bits → very structured (text, code, XML, JSON)
    # 3–5 bits → partially structured (bitmap, CSV, logs)
    # 6–7 bits → typical images, audio, executables
    # 7.5–8 bits → highly random (crypto, compressed data)
    entropy = shannon_entropy(hist)
    
    # 2. Compression ratio
    # another enrichment metric
    cr = compression_ratio(b)

    # 3. Rolling hash (sha256 hex digest)
    rhash = rolling_hash_hex(b)

    sig, basis = _histogram_to_signature(hist, k=k, svd_basis=svd_basis)
    # Sig == UAR, Universal Abstraction Representation
    # Basis == the SVD basis used to compute the signature

    info = {
        'size_bytes': len(b),
        'entropy_bits': float(entropy),
        'compression_ratio': float(cr),
        'sha256': rhash,
        'hist_mean_top5': float(np.mean(np.sort(hist)[-5:])),
        'signature_norm': float(np.linalg.norm(sig))
    }
    # File type 	Histogram shape	            top5 mean
    # ----------------------------------------------------
    # Random data	flat	                    ~0.02
    # Text file 	specific ASCII dominate	    ~0.15
    # Image file	some colors dominate	    ~0.2
    # Executable	multiple peaks	            ~0.08
    return sig, info, basis

# CONST 
UDCSAVEPATH = './data/udc_demo/'
BASIS_PATH = UDCSAVEPATH + 'basis.npy'
SIG_PATTERN = "sig_*.npy"


def get_default_basis() -> np.ndarray:
    """
        Get a saved basis inside file if exists, else returns None
    """
    if not os.path.exists(BASIS_PATH):
        return None
    else:
        return np.load(BASIS_PATH)
    
def load_all_sig():
    sigs = {}
    for file in glob.glob(UDCSAVEPATH + SIG_PATTERN):
        name = os.path.basename(file)[4:-4]
        sig = np.load(file)
        sigs[name] = sig
    return sigs


def save(label: str, sig: np.ndarray, basis: np.ndarray):
    """
    Save signature and basis to numpy files.
    """
    os.makedirs(UDCSAVEPATH, exist_ok=True)
    sig_path = UDCSAVEPATH + f'sig_{label}.npy'
    basis_path = UDCSAVEPATH + 'basis.npy'
    np.save(sig_path, sig)
    np.save(basis_path, basis)
    print(f"Saved signature to {sig_path} and basis to {basis_path}.")


def find_nearest(sigs:dict, sig:np.ndarray, top_k:int = 5):
    keys = list(sigs.keys())
    arr = np.stack([sigs[n] for n in keys])
    sims = _cosine_similarity(sig.reshape(1, -1), arr)[0]