"""Check that SGLang carries the vision patches that the historical replays measured."""

from importlib import import_module

_SITES = {
    "glm": ("sglang.srt.models.glm5_next", "_SingleWindowMerge"),
    "ds": ("sglang.srt.models.deepseek_v41_vit", "_neurospark_project"),
}


def require_patched(model):
    """Return the patched engine attribute, or exit.

    An unpatched engine would time its native projection against itself.
    """
    module, name = _SITES[model]
    site = getattr(import_module(module), name, None)
    if site is None:
        raise SystemExit(
            f"{module}.{name} is missing or disabled. This replay needs the SGLang patch "
            "used for the recorded results, which this package does not include. "
            "See docs/integration.md."
        )
    return site
