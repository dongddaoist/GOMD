"""
Kernel time of single jitted functions, from the JAX profiler (2026-11-29).

Wall-clock timing of one pair kernel called from Python includes about 1 ms of
dispatch for a pytree of a dozen arrays, which hides a 1-2 ms kernel. This
records the GPU kernels instead (command buffers off, so each kernel shows).

    from gomd.tests.kernel_prof import kernel_ms, rounds
    t, per_kernel = kernel_ms(jax.jit(f), *args)
    rounds([('name', jax.jit(f), args), ...], nround=3)   # interleaved; laptop clocks drift

Used by gomd.tests.bench_pol_mixed --profile.
"""
import os, glob, collections
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_enable_command_buffer=').strip()
import jax
from gomd.tests.trace_step import kernel_events


def kernel_ms(fn, *a, n=10, logdir='/tmp/gomd_kprof'):
    """(total kernel ms per call, {kernel name: ms per call}) over n calls."""
    out = fn(*a); jax.block_until_ready(out)
    for p in glob.glob(os.path.join(logdir, '**', '*'), recursive=True):
        if os.path.isfile(p):
            os.remove(p)
    with jax.profiler.trace(logdir):
        for _ in range(n):
            out = fn(*a)
        jax.block_until_ready(out)
    ev, _ = kernel_events(logdir)
    agg = collections.defaultdict(float)
    for k, h, d in ev:
        agg[k] += d / n / 1e3
    return sum(agg.values()), dict(agg)


def rounds(cases, nround=3):
    """cases: [(name, fn, args)], run in interleaved rounds. Prints the fastest and
    slowest kernel total per case and the largest kernels of the fastest round."""
    res = collections.defaultdict(list)
    for _ in range(nround):
        for name, fn, a in cases:
            res[name].append(kernel_ms(fn, *a))
    for name, _, _ in cases:
        ts = [t for t, _ in res[name]]
        best = min(res[name], key=lambda t: t[0])[1]
        top = ', '.join(f"{v:.2f} {k[:24]}" for k, v in sorted(best.items(), key=lambda t: -t[1])[:4])
        print(f"  {name:<36} {min(ts):6.3f} ms (max {max(ts):6.3f})   {top}", flush=True)
