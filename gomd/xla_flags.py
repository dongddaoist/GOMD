"""
xla_flags.py — XLA flags GOMD sets before JAX starts its GPU backend.

XLA command buffers (CUDA graphs). XLA's defaults capture fusions and library calls in
CUDA graphs, but not the control flow, and not graphs below 5 kernels. GOMD's fused step is
a lax.scan with lax.cond / lax.switch / while loops inside (SCF, neighbor rebuild on drift,
barostat), so most of its ~230-300 kernels per step were still launched one by one. With
CONDITIONAL and WHILE in the command buffers and the minimum graph size at 1, the idle gaps
between launches shrink: md-input 6.55 -> 5.55 ms/step classical, 25.1 -> 23.65 ms/step
polarizable, same trajectories within GPU noise (RTX 5070 Laptop, jax 0.12.0.1, 2026-11-29).

    apply('auto')   on for jaxlib >= MIN_JAXLIB (the versions it was tested with)
    apply('on')     on whatever the version
    apply('off')    leave XLA's own defaults

A command-buffer flag already in XLA_FLAGS always wins: then GOMD adds nothing.
XLA reads XLA_FLAGS when the backend starts, so call apply() before the first JAX device use.
"""
from __future__ import annotations
import os

COMMAND_BUFFER_FLAGS = (
    '--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE',
    '--xla_gpu_graph_min_graph_size=1',
)
MIN_JAXLIB = (0, 12)          # tested on 0.12.0.1; older XLA may not know these values
MODES = ('auto', 'on', 'off')


def _jaxlib_version():
    try:
        from importlib.metadata import version
        return tuple(int(p) for p in version('jaxlib').split('.')[:2])
    except Exception:                                   # not installed, or a dev version string
        return None


def apply(mode='auto'):
    """Set GOMD's command-buffer flags in XLA_FLAGS. Returns a one-line description."""
    if mode not in MODES:
        raise ValueError(f'--xla-command-buffers must be one of {", ".join(MODES)}, not {mode!r}')
    cur = os.environ.get('XLA_FLAGS', '')
    if mode == 'off':
        return 'XLA command buffers: XLA defaults (--xla-command-buffers off)'
    if '--xla_gpu_enable_command_buffer' in cur or '--xla_gpu_graph_min_graph_size' in cur:
        return 'XLA command buffers: as given in XLA_FLAGS (GOMD adds nothing)'
    if mode == 'auto':
        v = _jaxlib_version()
        if v is None or v < MIN_JAXLIB:
            return (f'XLA command buffers: XLA defaults (jaxlib {".".join(map(str, v)) if v else "?"} '
                    f'is older than the tested {".".join(map(str, MIN_JAXLIB))}; '
                    f'--xla-command-buffers on forces them)')
    os.environ['XLA_FLAGS'] = (cur + ' ' + ' '.join(COMMAND_BUFFER_FLAGS)).strip()
    return ('XLA command buffers: on, with control flow, min graph size 1 '
            '(--xla-command-buffers off for XLA defaults)')
