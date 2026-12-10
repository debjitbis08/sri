from src.phase_k4_core import persist as raw

MAGIC = b'K601'
CAP = 5 * 1024 * 1024


def pack(arrays):
    blob = MAGIC + raw.pack(arrays)[4:]
    if len(blob) >= CAP:
        raise ValueError
    return blob


def unpack(blob):
    if len(blob) < 32 or len(blob) >= CAP or blob[:4] != MAGIC:
        raise ValueError
    tag = bytes((raw.MAGIC & 255, (raw.MAGIC >> 8) & 255, (raw.MAGIC >> 16) & 255, raw.MAGIC >> 24))
    arrays = raw.unpack(tag + blob[4:])
    if pack(arrays) != blob:
        raise ValueError
    return arrays
