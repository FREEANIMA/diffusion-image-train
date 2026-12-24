import torch

path = r"scripts\23166959_0.pt"

ckpt = torch.load(path, map_location="cpu", weights_only=True)

def show(obj, name="root", depth=0, max_depth=2, max_items=10):
    pad = "  " * depth
    if isinstance(obj, torch.Tensor):
        print(f"{pad}{name}: Tensor {tuple(obj.shape)} {obj.dtype}")
    elif isinstance(obj, dict):
        print(f"{pad}{name}: dict ({len(obj)} keys)")
        if depth < max_depth:
            for i, (k, v) in enumerate(obj.items()):
                if i >= max_items:
                    print(f"{pad}  ... {len(obj) - max_items} more")
                    break
                show(v, str(k), depth + 1, max_depth, max_items)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} (len {len(obj)})")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {obj!r}"[:120])

show(ckpt)