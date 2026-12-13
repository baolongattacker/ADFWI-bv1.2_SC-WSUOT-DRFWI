"""Optional-dependency compatibility helpers for core ADFWI modules."""


class _DummyProgress:
    """Minimal no-op fallback mimicking tqdm when tqdm is not installed."""

    def __init__(self, iterable=None, *args, **kwargs):
        self._iterable = iterable if iterable is not None else ()

    def __iter__(self):
        return iter(self._iterable)

    def __len__(self):
        return len(self._iterable)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def set_description(self, *args, **kwargs):
        return None

    def set_postfix(self, *args, **kwargs):
        return None

    def update(self, *args, **kwargs):
        return None

    def close(self):
        return None


def tqdm_progress(iterable=None, *args, **kwargs):
    """Use tqdm if installed, otherwise fall back to a zero-dependency iterator."""
    try:
        from tqdm import tqdm
    except ImportError:
        return _DummyProgress(iterable, *args, **kwargs)
    return tqdm(iterable, *args, **kwargs)


def model_summary(module, device=None):
    """Format a PyTorch model summary via torchinfo if installed, else repr(module)."""
    try:
        from torchinfo import summary
    except ImportError:
        return str(module)
    return str(summary(module, device=device))
