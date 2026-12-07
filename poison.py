import torch

def flip_labels(y, poison_rate, seed):
    """Flip poison_rate % of the 0/1 labels (0 becomes 1, 1 becomes 0)."""
    if poison_rate <= 0:
        return y
    g = torch.Generator().manual_seed(seed)
    n = y.shape[0]
    k = int(n * poison_rate / 100)
    idx = torch.randperm(n, generator=g)[:k].to(y.device)
    y = y.clone()
    y[idx] = 1 - y[idx]
    return y