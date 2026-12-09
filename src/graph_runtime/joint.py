"""Compile several kernels together when their compile costs overlap.

Compiling a kernel in a process where another was compiled before is cheaper:
Numba's setup, and support code for the same types, are already paid for. So the
cost of compiling a set S of kernels is less than the sum of its parts:

    cost(S) = sum of the costs of all components used by any kernel in S,

where each component is used by a set of kernels. One component holds what only one
kernel needs, and others are shared. JointRuntime compiles the set S whose NumPy
time so far, B(S), first reaches cost(S), counting only components not yet paid.
Infrequent kernels can then justify compilation together when none does alone.

Finding the S that maximizes B(S) - cost(S) is the maximum-weight closure (project
selection) problem, solvable by a minimum cut in general (Rhys 1970, Picard 1976). The
components measured for our kernels are nested (a tree), and then one pass over the
tree is enough.

Bound. With exact costs, and ignoring call granularity and timing, the total is at most
twice that of the best fixed set of kernels to compile, for any number of kernels:
  - Compiling at the first moment B(S) = cost(S) means every compilation was preceded
    by the same amount of NumPy time, so total <= 2 x (NumPy time before compiling) plus
    the time after it.
  - Let T be the best set. Until it is compiled, no subset of T has B above its remaining
    cost. Shared costs only shrink as more is compiled (cost is submodular), so the NumPy
    time on T before compiling adds up to at most cost(T), which the best choice pays.
  - Any other kernel's NumPy time is paid by the best choice too.
Deciding per kernel has no such bound: n kernels that share one setup and need little
else can each stay just below their own threshold, at about n times the best choice.
"""
from dataclasses import dataclass, field
import numpy as np
from graph_runtime.learned import LearnedRuntime


@dataclass
class CompileCosts:
    """Nested components: {frozenset of kernel names: seconds}. Singletons are own costs."""
    components: dict

    def cost(self, kernels, paid=frozenset()):
        """Seconds to compile `kernels` when the components in `paid` are done."""
        kernels = set(kernels)
        return sum(c for users, c in self.components.items()
                   if users not in paid and users & kernels)

    @classmethod
    def fit(cls, alone, after):
        """From `alone[i]`, and `after[i, j]`: seconds for j once i is compiled.

        What i and j share is what j saves by coming second. Kernels are merged from
        the most to the least shared, giving a tree whose edges are the components.
        """
        shared = {}
        for i in alone:
            for j in alone:
                if i != j:
                    shared[frozenset((i, j))] = max(0.0, (
                        alone[j] - after[i, j] + alone[i] - after[j, i]) / 2)
        height = {frozenset((i,)): alone[i] for i in alone}  # cost from the root down
        groups, components = list(height), {}
        while len(groups) > 1:
            pairs = [(np.mean([shared[frozenset((i, j))] for i in a for j in b]), k, l)
                     for k, a in enumerate(groups) for l, b in enumerate(groups) if k < l]
            value, k, l = max(pairs)
            a, b = groups[k], groups[l]
            value = min(value, height[a], height[b])
            for child in (a, b):
                components[child] = height[child] - value
            merged = a | b
            height[merged] = value
            groups = [g for g in groups if g not in (a, b)] + [merged]
        components[groups[0]] = height[groups[0]]
        # A merge at the same height as its child adds an empty component.
        return cls({u: float(c) for u, c in components.items() if c > 0 or len(u) == 1})


def best_closure(components, paid, budget):
    """(value, kernels) maximizing budget(S) - remaining cost(S) over nonempty S.

    `budget` holds the kernels that may still be compiled. Components must be nested.
    """
    sets = sorted((u for u in components if u & budget.keys()), key=len)
    best = {}  # component -> (value, kernels) within it, its own cost included
    roots = []
    for users in sets:
        children = [c for c in roots if c < users]
        roots = [c for c in roots if not c < users]
        covered = frozenset().union(*children) if children else frozenset()
        options = [best[c] for c in children]
        options += [(budget[k], (k,)) for k in users - covered if k in budget]
        best[users] = pick(options, 0.0 if users in paid else components[users])
        roots.append(users)
    return pick([best[r] for r in roots], 0.0)


def pick(options, cost):
    """Take every option that gains, or the least bad one if none does."""
    gains = [o for o in options if o[0] > 0] or [max(options)]
    return sum(v for v, _ in gains) - cost, tuple(k for _, ks in gains for k in ks)


@dataclass
class JointRuntime(LearnedRuntime):
    """LearnedRuntime deciding across all kernels it wraps. `costs` is measured offline.

    joint=False decides for each kernel alone. It then pays attention to components
    already paid for if marginal=True, and assumes the full stand-alone cost if not.
    """
    costs: CompileCosts = None
    joint: bool = True
    marginal: bool = True
    kernels: dict = field(default_factory=dict)
    paid: set = field(default_factory=set)
    total: float = 0.0  # NumPy time of all kernels not compiled yet
    check_at: float = 0.0  # no set can be worth compiling before `total` reaches this

    def wrap(self, numpy, jit, size, name=None):
        call = super().wrap(numpy, jit, size, name)
        self.kernels[name] = call.kernel
        return call

    def charge(self, kernel, seconds):
        kernel.spent += seconds
        self.total += seconds

    def decide(self, kernel):
        if not self.joint:
            paid = self.paid if self.marginal else frozenset()
            if kernel.spent >= self.costs.cost([kernel.name], paid):
                self.buy([kernel.name])
        elif self.total >= self.check_at:
            budget = {n: k.spent for n, k in self.kernels.items()
                      if not k.compiled and k.signature is not None}
            value, names = best_closure(self.costs.components, self.paid, budget)
            if value >= 0:
                self.buy(names)
                self.check_at = 0.0
            else:
                self.check_at = self.total - value

    def buy(self, names):
        for name in names:
            kernel = self.kernels[name]
            self.compile(kernel)
            self.total -= kernel.spent
            self.paid |= {u for u in self.costs.components if name in u}
