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
CLEARLY_SLOWER = 3  # one sample is enough for a backend this many times slower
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

    def unsure(self, other):
        """Too few samples of the backend not in use to compare it with the current one."""
        n = len(self.samples[other])
        return n == 0 or (n < MIN_SAMPLES
                          and self.rate(other) < CLEARLY_SLOWER * self.rate(self.arm))


class Kernel:
    """One wrapped operation: its implementations, NumPy time so far, and latencies."""
    def __init__(self, name, numpy, jit):
        self.name, self.fns, self.jit = name, (numpy, jit), jit
        self.compiled = bool(jit.signatures)
        self.signature = None  # argument types of the first timed call
        self.spent = 0.0
        self.buckets = {}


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

    def decide(self, kernel):
        """Compile `kernel` if its NumPy time has reached the compile cost."""
        if kernel.spent >= self.expected_compile():
            self.compile(kernel)

    def compile(self, kernel):
        start = perf_counter()
        kernel.jit.compile(kernel.signature)
        self.compilations.append(perf_counter() - start)
        kernel.compiled = True
        for b in kernel.buckets.values():
            b.arm, b.fn, b.skip = JIT, kernel.jit, 0

    def charge(self, kernel, seconds):
        kernel.spent += seconds

    def wrap(self, numpy, jit, size, name=None):
        """Return a callable choosing between two implementations of one operation.

        `size(*args)` is a positive int that grows with the work. All calls
        must use the same argument types, since Numba compiles per signature.
        """
        kernel = Kernel(name, numpy, jit)
        fns, buckets = kernel.fns, kernel.buckets

        def timed(bucket, work, args):
            if not kernel.compiled:
                if kernel.signature is None:
                    kernel.signature = tuple(typeof(a) for a in args)
                self.decide(kernel)
            arm, probing = bucket.arm, False
            if kernel.compiled and self.revise and bucket.samples[arm]:
                other = 1 - arm
                probing = (bucket.unsure(other)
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
            if not kernel.compiled:
                self.charge(kernel, covered)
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
                arm = JIT if kernel.compiled else NUMPY
                bucket = buckets[key] = Bucket(arm, fns[arm])
            if bucket.skip:
                bucket.skip -= 1
                return bucket.fn(*args)
            return timed(bucket, work, args)

        call.buckets = buckets
        call.kernel = kernel
        return call
