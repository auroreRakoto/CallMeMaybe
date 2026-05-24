from typing import Any
import torch


def to_token_id_list(token_ids: Any) -> list[int]:
    """Convert SDK token ids output to a plain Python list of integers."""
    if isinstance(token_ids, torch.Tensor):
        return [int(token_id) for token_id in token_ids.reshape(-1).cpu().tolist()]

    if isinstance(token_ids, list):
        result: list[int] = []

        for token_id in token_ids:
            if isinstance(token_id, torch.Tensor):
                result.extend(
                    int(value)
                    for value in token_id.reshape(-1).cpu().tolist()
                )
            elif isinstance(token_id, list):
                result.extend(int(value) for value in token_id)
            else:
                result.append(int(token_id))

        return result

    raise TypeError(f"Unsupported token ids type: {type(token_ids)}")


def normalize_logits(logits_raw: Any) -> torch.Tensor:
    """Convert SDK logits output to a torch Tensor."""
    if isinstance(logits_raw, torch.Tensor):
        return logits_raw

    if isinstance(logits_raw, tuple):
        return normalize_logits(logits_raw[0])

    if isinstance(logits_raw, list):
        if len(logits_raw) == 0:
            raise ValueError("Empty logits list returned by model")

        first_item = logits_raw[0]

        if isinstance(first_item, torch.Tensor):
            return first_item

        return torch.tensor(logits_raw)

    raise TypeError(f"Unsupported logits type: {type(logits_raw)}")