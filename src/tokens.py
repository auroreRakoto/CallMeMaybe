from typing import Any, cast
import numpy as np
from numpy.typing import NDArray


def to_token_id_list(token_ids: Any) -> list[int]:
    """Convert SDK token ids output to a plain Python list of integers."""
    if hasattr(token_ids, "detach"):
        array = token_ids.detach().cpu().numpy()
        return [int(value) for value in array.reshape(-1).tolist()]

    if isinstance(token_ids, np.ndarray):
        return [int(value) for value in token_ids.reshape(-1).tolist()]

    if isinstance(token_ids, list):
        result: list[int] = []

        for token_id in token_ids:
            if hasattr(token_id, "detach"):
                array = token_id.detach().cpu().numpy()
                result.extend(
                    int(value)
                    for value in array.reshape(-1).tolist()
                )
            elif isinstance(token_id, np.ndarray):
                result.extend(
                    int(value)
                    for value in token_id.reshape(-1).tolist()
                )
            elif isinstance(token_id, list):
                result.extend(int(value) for value in token_id)
            else:
                result.append(int(token_id))

        return result

    raise TypeError(f"Unsupported token ids type: {type(token_ids)}")


def to_numpy_array(value: Any) -> NDArray[Any]:
    """Convert a value to a numpy array with a clear type for mypy."""
    array = np.asarray(value)
    return cast(NDArray[Any], array)


def normalize_logits(logits_raw: Any) -> NDArray[Any]:
    """Convert SDK logits output to a numpy array."""
    if hasattr(logits_raw, "detach"):
        return to_numpy_array(logits_raw.detach().cpu().numpy())

    if isinstance(logits_raw, tuple):
        return normalize_logits(logits_raw[0])

    if isinstance(logits_raw, list):
        if len(logits_raw) == 0:
            raise ValueError("Empty logits list returned by model")

        first_item = logits_raw[0]

        if hasattr(first_item, "detach"):
            return to_numpy_array(first_item.detach().cpu().numpy())

        return to_numpy_array(logits_raw)

    if isinstance(logits_raw, np.ndarray):
        return to_numpy_array(logits_raw)

    raise TypeError(f"Unsupported logits type: {type(logits_raw)}")
