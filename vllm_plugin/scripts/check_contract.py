"""Static contract check against the *real* vLLM source, without importing torch.

Parses vLLM's KVConnectorBase_V1 and Scheduler and asserts that our subclasses satisfy
them. This catches signature drift that a running test would only find at server start.

Usage: check_contract.py [vllm source root, or the directory containing an installed `vllm/`]
       (default: the vllm importable by this interpreter, located without importing it)
"""
import ast
import sys
from pathlib import Path

BASE_CONNECTOR = "vllm/distributed/kv_transfer/kv_connector/v1/base.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
STATES = "vllm/v1/worker/gpu/states.py"
# methods of SCRMixin that are SCR's own API (called by SCRConnector), not scheduler overrides
OWN_API = {"scr_external_tokens"}

AST_CACHE = {}


def parse(path):
    p = str(path)
    if p not in AST_CACHE:
        AST_CACHE[p] = ast.parse(Path(p).read_text())
    return AST_CACHE[p]


def class_node(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == name:
            return n
    return None


def methods(cls):
    return {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def abstract_names(cls):
    out = set()
    for n in cls.body:
        if not isinstance(n, ast.FunctionDef):
            continue
        for d in n.decorator_list:
            if isinstance(d, ast.Name) and d.id == "abstractmethod":
                out.add(n.name)
            elif isinstance(d, ast.Attribute) and d.attr == "abstractmethod":
                out.add(n.name)
    return out


def arg_names(fn):
    a = fn.args
    return [x.arg for x in a.posonlyargs + a.args] + [x.arg for x in a.kwonlyargs]


def main(root):
    conn_path, sched_path = Path(root) / BASE_CONNECTOR, Path(root) / SCHED
    if not sched_path.exists():
        print(f"FAIL: no vLLM source under {root}")
        return 1
    failures = []

    pkg = Path(__file__).resolve().parent.parent / "scr_vl_vllm"
    conn_src = pkg / "connector.py"
    sched_src = pkg / "scheduler.py"

    base = class_node(parse(conn_path), "KVConnectorBase_V1")
    if base is None:
        print(f"FAIL: KVConnectorBase_V1 not found in {conn_path}")
        return 1
    need = abstract_names(base)
    have = set(methods(class_node(parse(conn_src), "SCRConnector")))
    missing = need - have
    print(f"base abstract methods ({len(need)}): {sorted(need)}")
    print(f"SCRConnector implements {len(have)}; missing: {sorted(missing) or 'none'}")
    if missing:
        failures.append(f"missing abstract methods {sorted(missing)}")

    conn_init = methods(class_node(parse(conn_src), "SCRConnector"))["__init__"]
    args = arg_names(conn_init)
    if args[:3] != ["self", "vllm_config", "role"]:
        failures.append(f"SCRConnector.__init__ args {args}")
    print(f"SCRConnector.__init__ args: {args}")

    src = sched_path.read_text()
    sched_cls = class_node(parse(sched_path), "Scheduler")
    seam = methods(sched_cls).get("_mamba_block_aligned_split")
    if seam is None:
        failures.append("_mamba_block_aligned_split missing")
    else:
        base_args = arg_names(seam)
        mine = arg_names(methods(class_node(parse(sched_src), "SCRMixin"))
                         ["_mamba_block_aligned_split"])
        print(f"seam base args: {base_args}")
        print(f"seam mine args: {mine}")
        if mine != base_args:
            failures.append(f"seam signature {mine} != {base_args}")

    calls = src.count("self._mamba_block_aligned_split(")
    gates = src.count("if self.need_mamba_block_aligned_split:")
    print(f"seam call sites={calls} gates={gates}")
    if calls != 2 or gates != 2:
        failures.append(f"seam moved: calls={calls} gates={gates}")

    # every method SCRMixin overrides must exist on the base scheduler,
    # otherwise it is a hook that will never fire
    mixin = methods(class_node(parse(sched_src), "SCRMixin"))
    base_methods = set(methods(sched_cls))
    overrides = [n for n in mixin if not n.startswith("_scr") and n not in OWN_API]
    ghosts = [n for n in overrides if n not in base_methods]
    print(f"SCRMixin overrides base methods: {sorted(overrides)}")
    print(f"overrides with no base implementation: {ghosts or 'none'}")
    if ghosts:
        failures.append(f"hooks that would never fire: {ghosts}")

    # worker side: SCR hooks GPUModelRunner.update_requests (Model Runner V2) and writes the
    # request-state fields that prepare_inputs reads
    runner = class_node(parse(Path(root) / RUNNER), "GPUModelRunner")
    rm = methods(runner) if runner else {}
    ok_hook = "update_requests" in rm and "prepare_inputs" in rm
    print(f"runner hook GPUModelRunner.update_requests present={ok_hook}")
    if not ok_hook:
        failures.append("GPUModelRunner.update_requests / prepare_inputs moved")
    states_src = (Path(root) / STATES).read_text()
    for name in ("num_computed_tokens_np", "num_computed_prefill_tokens", "num_computed_tokens",
                 "req_id_to_index", "prefill_len"):
        if f"self.{name}" not in states_src:
            failures.append(f"RequestState.{name} missing")
    print("request state fields: " + ("ok" if not any("RequestState" in f for f in failures) else "MISSING"))

    if failures:
        print("\nCONTRACT FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nCONTRACT OK")
    return 0


def default_root():
    import importlib.util
    spec = importlib.util.find_spec("vllm")       # locates, does not import
    return str(Path(spec.origin).parent.parent) if spec and spec.origin else "/tmp/vllm-src"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else default_root()))
