import enum
import pickle, hashlib
import numpy as np
from shapely.geometry.base import BaseGeometry


def canonical(obj):
    # ----------------------
    # Python primitives
    # ----------------------
    if obj is None or isinstance(obj, (int, float, str, bool)):
        return obj

    # ----------------------
    # NumPy scalars
    # ----------------------
    if isinstance(obj, np.generic):
        return obj.item()

    # ----------------------
    # NumPy arrays
    # ----------------------
    if isinstance(obj, np.ndarray):
        return (
            "__ndarray__",
            obj.shape,
            str(obj.dtype),
            tuple(obj.flatten())
        )

    # ----------------------
    # Enums
    # ----------------------
    if isinstance(obj, enum.Enum):
        return (obj.__class__.__name__, obj.name)

    # ----------------------
    # Containers
    # ----------------------
    if isinstance(obj, (list, tuple)):
        return tuple(canonical(x) for x in obj)

    if isinstance(obj, dict):
        return tuple(
            (k, canonical(v))
            for k, v in sorted(obj.items())
        )

    # ----------------------
    # Shapely geometries
    # ----------------------
    if isinstance(obj, BaseGeometry):
        # Normalize removes coordinate-order differences
        geom = obj.normalize()
        return (
            "__shapely__",
            geom.geom_type,
            geom.wkb
        )
    
    # ----------------------
    # Objects
    # ----------------------
    if hasattr(obj, "__dict__"):
        return (
            obj.__class__.__name__,
            canonical(vars(obj))
        )

    raise TypeError(f"Unsupported type: {type(obj)}")


def hash_object(obj):
    data = pickle.dumps(canonical(obj), protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(data).hexdigest()


