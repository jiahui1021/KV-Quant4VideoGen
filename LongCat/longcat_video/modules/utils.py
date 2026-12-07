import torch


def _move_kv_item(item, device: torch.device | str):
    target = torch.device(device)
    if isinstance(item, dict):
        moved = {}
        for name, value in item.items():
            if isinstance(value, list):
                moved[name] = [
                    t if (isinstance(t, torch.Tensor) and t.device == target)
                    else (t.to(target) if isinstance(t, torch.Tensor) else t)
                    for t in value
                ]
            elif isinstance(value, torch.Tensor):
                moved[name] = value if value.device == target else value.to(target)
            else:
                moved[name] = value
        return moved
    if isinstance(item, torch.Tensor):
        return item if item.device == target else item.to(target)
    return item


def _offload_kv_cache(kv_cache: tuple) -> tuple:
    """Offload a (k_quant, v_quant) tuple to CPU without mutating input dicts."""
    k_quant, v_quant = kv_cache
    return _move_kv_item(k_quant, "cpu"), _move_kv_item(v_quant, "cpu")


def _onload_kv_cache(kv_cache: tuple, device: torch.device | str) -> tuple:
    """Onload a (k_quant, v_quant) tuple to ``device`` without mutating input dicts."""
    k_quant, v_quant = kv_cache
    return _move_kv_item(k_quant, device), _move_kv_item(v_quant, device)
