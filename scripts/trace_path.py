"""Print the trace file path for (task, mode, pattern) under the currently sourced env*.sh."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.infra.traces import trace_path  # noqa: E402
from vctx.runtime import MODEL_PATH, ROOT  # noqa: E402

task, mode, pattern = sys.argv[1:4]
tag = os.path.basename(MODEL_PATH.rstrip("/")) if pattern.startswith("v0") else None
print(trace_path(ROOT, task, mode, pattern, tag))
