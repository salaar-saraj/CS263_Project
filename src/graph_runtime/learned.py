"""Backend choice with no calibration: costs are learned while the program runs.

OnlineRuntime and StreamRuntime predict latencies from a model calibrated
offline. LearnedRuntime starts with only a guess of the compile cost.

Before compiling, it times NumPy calls and compiles once the *total* NumPy time
reaches the compile cost C. Unlike the break-even rule, which counts only time
lost relative to JIT, this needs no estimate of JIT speed, which cannot be
observed before compiling. If C is exact it is still within 2x of the better
fixed backend (ignoring the overshoot of one call, and timing and probes). Let
T be the total NumPy time of the whole run and J the total JIT time:
  T < C:   never compiles and pays T; the best choice pays at least min(T, C + J) = T.
  T >= C:  pays C renting, C compiling, then the faster backend for the rest.
           At most 2C + J <= 2(C + J), and at most 2C + (T - C) = T + C <= 2T.
The second line also covers a JIT that is slower than NumPy, because the runtime
goes back to NumPy. If the guess is off, the bound loosens as for any ski rental.

After compiling, both backends are available and the choice can be revised.
Latencies are kept per size bucket (powers of two), as time per unit of size.
The backend not in use is timed again only when that costs at most `budget` of
the time spent in the bucket since its last probe, so revising stays cheap.

Timing a call has a cost of its own, so short calls are timed only once in
every few: often enough that timing costs about `budget` of their latency.
"""
from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from numba import typeof

NUMPY, JIT = 0, 1
TIMING_SECONDS = 6e-7  # cost of timing one call; measured by benchmarks/learned.py
MIN_SAMPLES = 2  # per backend and bucket before trusting a comparison
MAX_SKIP = 1000


class Bucket:
    """Latency samples and the current backend for inputs of similar size."""
    __slots__ = ("arm", "fn", "skip", "since_probe", "samples")

    def __init__(self, arm, fn):
        self.arm, self.fn, self.skip, self.since_probe = arm, fn, 0, 0.0
        self.samples = (deque(maxlen=3), deque(maxlen=3))  # seconds per unit of size

    def rate(self, arm):
        """Lower median of recent samples: ignores one outlier, follows drift."""
        s = sorted(self.samples[arm])
        return s[(len(s) - 1) // 2]


@dataclass
class LearnedRuntime:
    compile_seconds: float = 0.15  # a guess until the first compilation is observed
    budget: float = 0.02
    sample_every: int | None = None  # None: chosen from the call's latency
    revise: bool = True  # False: stay on JIT after compiling
    compilations: list = field(default_factory=list)  # observed compile seconds

    def expected_compile(self):
        # The first compilation in a process also pays Numba's one-time setup.
        seen = self.compilations[1:] or self.compilations
        return sum(seen) / len(seen) if seen else self.compile_seconds

    def wrap(self, numpy, jit, size):
        """Return a callable choosing between two implementations of one operation.

        `size(*args)` is a positive int that grows with the work. All calls
        must use the same argument types, since Numba compiles per signature.
        """
        fns = (numpy, jit)
        buckets = {}
        compiled = bool(jit.signatures)
        spent = 0.0

        def timed(bucket, work, args):
            nonlocal compiled, spent
            if not compiled and spent >= self.expected_compile():
                start = perf_counter()
                jit.compile(tuple(typeof(a) for a in args))
                self.compilations.append(perf_counter() - start)
                compiled = True
                for b in buckets.values():
                    b.arm, b.fn, b.skip = JIT, jit, 0
            arm, probing = bucket.arm, False
            if compiled and self.revise and bucket.samples[arm]:
                other = 1 - arm
                probing = (len(bucket.samples[other]) < MIN_SAMPLES
                           or bucket.since_probe * self.budget >= bucket.rate(other) * work)
                arm = other if probing else arm
            start = perf_counter()
            out = fns[arm](*args)
            seconds = perf_counter() - start
            bucket.samples[arm].append(seconds / work)
            if probing:
                bucket.since_probe = 0.0
            elif self.sample_every is None:
                bucket.skip = min(MAX_SKIP, int(TIMING_SECONDS / (self.budget * seconds)))
            else:
                bucket.skip = self.sample_every - 1
            covered = seconds * (1 + bucket.skip)  # this call and the untimed ones after it
            if not compiled:
                spent += covered
            elif self.revise:
                if not probing:
                    bucket.since_probe += covered
                if all(bucket.samples):
                    bucket.arm = JIT if bucket.rate(JIT) <= bucket.rate(NUMPY) else NUMPY
                    bucket.fn = fns[bucket.arm]
            return out

        def call(*args):
            work = size(*args)
            key = work.bit_length()
            bucket = buckets.get(key)
            if bucket is None:
                arm = JIT if compiled else NUMPY
                bucket = buckets[key] = Bucket(arm, fns[arm])
            if bucket.skip:
                bucket.skip -= 1
                return bucket.fn(*args)
            return timed(bucket, work, args)

        call.buckets = buckets
        return call
