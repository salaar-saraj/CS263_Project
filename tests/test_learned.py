"""LearnedRuntime's decisions, driven by a fake clock, plus one real kernel."""
import numpy as np
import pytest
import graph_runtime.learned as learned
from graph_runtime.kernels import LINEAR_KERNELS
from graph_runtime.learned import LearnedRuntime


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class FakeJit:
    """Stands in for a Numba dispatcher whose compile and call costs are set."""
    def __init__(self, clock, compile_cost, cost):
        self.clock, self.compile_cost, self.cost = clock, compile_cost, cost
        self.signatures, self.calls = [], 0

    def compile(self, signature):
        self.clock.now += self.compile_cost
        self.signatures.append(signature)

    def __call__(self, n):
        assert self.signatures, "called before compiling"
        self.calls += 1
        self.clock.now += self.cost(n)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(learned, "perf_counter", c)
    return c


def setup(clock, numpy_cost, jit_cost, compile_cost=1.0, **kw):
    def numpy(n):
        clock.now += numpy_cost(n)
    jit = FakeJit(clock, compile_cost, jit_cost)
    runtime = LearnedRuntime(**{"compile_seconds": compile_cost, **kw})
    return runtime, jit, runtime.wrap(numpy, jit, lambda n: n)


def test_compiles_when_numpy_time_reaches_compile_cost(clock):
    _, jit, call = setup(clock, lambda n: 0.125, lambda n: 0.01)
    for _ in range(8):
        call(100)
    assert not jit.signatures  # 8 x 0.125 s = 1 s: reached, checked on the next call
    call(100)
    assert jit.signatures and jit.calls == 1


@pytest.mark.parametrize("jit_cost", [0.0001, 0.005, 0.0099, 0.02, 0.1])
@pytest.mark.parametrize("calls", [1, 50, 100, 101, 110, 200, 1000, 5000])
def test_within_twice_best_for_any_jit_speed(clock, jit_cost, calls):
    _, _, call = setup(clock, lambda n: 0.01, lambda n: jit_cost)
    for _ in range(calls):
        call(100)
    best = min(calls * 0.01, 1.0 + calls * jit_cost)
    # Slack: one call of overshoot, MIN_SAMPLES probes of the slower backend, 2% probing.
    assert clock.now <= 2 * best * 1.02 + 0.01 + 3 * max(0.01, jit_cost)


def test_returns_to_numpy_when_jit_is_slower(clock):
    _, jit, call = setup(clock, lambda n: 0.01, lambda n: 0.1)
    for _ in range(2000):
        call(100)
    assert jit.signatures and call.buckets[(100).bit_length()].arm == learned.NUMPY
    assert jit.calls * 0.1 <= 0.02 * clock.now + 3 * 0.1


def test_chooses_per_size(clock):
    # JIT wins on small inputs, NumPy on large ones.
    _, _, call = setup(clock, lambda n: 0.01, lambda n: 0.0001 * n)
    for _ in range(500):
        call(10)
        call(1000)
    assert call.buckets[(10).bit_length()].arm == learned.JIT
    assert call.buckets[(1000).bit_length()].arm == learned.NUMPY


def test_follows_a_change_in_speed(clock):
    speed = {"jit": 0.001}
    _, _, call = setup(clock, lambda n: 0.01, lambda n: speed["jit"])
    for _ in range(500):
        call(100)
    bucket = call.buckets[(100).bit_length()]
    assert bucket.arm == learned.JIT
    speed["jit"] = 0.05
    for _ in range(20):
        call(100)
    assert bucket.arm == learned.NUMPY


def test_learns_compile_cost_for_later_kernels(clock):
    runtime, _, first = setup(clock, lambda n: 0.01, lambda n: 0.001, compile_cost=0.5,
                              compile_seconds=5.0)
    for _ in range(600):
        first(100)
    assert runtime.compilations == [pytest.approx(0.5)]
    assert runtime.expected_compile() == pytest.approx(0.5)


def test_short_calls_are_timed_rarely(clock):
    _, _, call = setup(clock, lambda n: 3e-6, lambda n: 1e-6)
    call(100)
    assert call.buckets[(100).bit_length()].skip in (9, 10)  # 0.6 us is 2% of ten 3 us calls


def test_correct_with_real_kernels():
    rng = np.random.default_rng(0)
    weights = rng.random((16, 16))
    runtime = LearnedRuntime(compile_seconds=1e-5)
    call = runtime.wrap(LINEAR_KERNELS["numpy"], LINEAR_KERNELS["jit"],
                        lambda x, w: x.size * w.shape[1])
    for nodes in (1, 5, 2000) * 20:
        x = rng.random((nodes, 16))
        np.testing.assert_allclose(call(x, weights), x @ weights)
    assert LINEAR_KERNELS["jit"].signatures


def test_no_second_numpy_call_when_one_shows_it_is_much_slower(clock):
    # One NumPy call costs more than compiling, as on a million-node graph.
    _, jit, call = setup(clock, lambda n: 1.2, lambda n: 0.03, compile_cost=0.2)
    for _ in range(10):
        call(100)
    assert jit.calls == 9 and clock.now == pytest.approx(1.2 + 0.2 + 9 * 0.03)
