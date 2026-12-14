"""Mosaic VI probes. Importing the reporting code does not require torch."""


def measure(model, x, y, task_id, full=False):
    """Measure a frozen RGB batch. No data-dependent selection or optimization."""
    from .probe import run
    return run(model, x, y, task_id, full)
