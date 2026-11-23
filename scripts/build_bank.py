import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.segments import build_bank  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
fps = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
h, w = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (308, 448)
print(build_bank(src, out, fps, h, w))
