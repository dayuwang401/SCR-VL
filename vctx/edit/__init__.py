"""EDIT TRACK. Context-edit policies: which segments to inspect, how to re-sample / delete them.

A policy is a class with `name` and `edit(ctx) -> EditDecision`. Put each policy in its own module under
vctx/edit/policies/; every module there is imported automatically and registered with @register.
The infra track always uses the frozen policy INFRA_TRACK_POLICY.
"""
import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable, List

POLICIES = {}
INFRA_TRACK_POLICY = "v0"  # frozen edit rule for the infra track


@dataclass
class EditContext:
    """What a policy may see and do. It does NOT see the answer or (for V-NIAH) the needle location."""
    task: str
    question: str
    options: list
    segments: list                  # initial Segment list (32 segments, 8 frames each)
    n_segments: int
    generate: Callable              # generate(prompt_text, max_new=24) -> str   (greedy, on the initial context)
    think: Callable                 # think(prompt_text, max_think=1024, then="", max_after=24) -> (text, thought)
    probe: Callable = None          # probe(segments, prompt_text, max_new=32, max_think=0) -> (text, thought):
    #   build a *temporary* context from `segments` (+ the question), rebuild its cache with the frozen exact
    #   rebuilder, ask `prompt_text`, and throw the context away. This is how a policy "looks again" at a denser
    #   version of part of the video before deciding the final edit. Every call is counted in trace["n_probes"]
    #   and reported by `vctx summarize`; probes cost compute but are not scored.
    params: dict = field(default_factory=dict)


@dataclass
class EditDecision:
    segments: list                  # the edited Segment list (any order / sizes / frame counts are allowed)
    selection: List[int]            # segment ids the policy chose to focus on (for analysis)
    parse_ok: bool = True
    trace: dict = field(default_factory=dict)   # free-form; saved in trajectories (prompts, raw outputs, ...)


def register(cls):
    POLICIES[cls.name] = cls
    return cls


def make_policy(name, **params):
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(POLICIES)}")
    return POLICIES[name](**params)


from . import policies as _p  # noqa: E402
for _m in pkgutil.iter_modules(_p.__path__):
    importlib.import_module(f"{_p.__name__}.{_m.name}")
