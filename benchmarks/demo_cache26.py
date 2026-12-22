"""Verify the exact episode payload before using any cached training data."""
import hashlib
import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def episode(cache,row):
    key = row["key"]
    if not row["keep"] or not key.startswith(row["split"]+"-") or "/" in key or "\\" in key:
        raise ValueError("invalid episode")
    file = cache/(key+".npz")
    if digest(file)!=row["sha256"]:
        raise ValueError("episode checksum mismatch")
    return np.load(file,allow_pickle=False)
