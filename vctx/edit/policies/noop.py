"""noop: 完全不编辑。配合 --init-frames 用作**等算力基线**：

把初始帧数从 8 提到 16/32，算力和多轮 probe 策略相当，但一次都不"回头看"。
如果 noop(init_frames=32) 就能达到 scan 的分数，那多轮调用就不值得——这是必须做的对照。
"""
from .. import EditDecision, register


@register
class Noop:
    name = "noop"

    def __init__(self):
        pass

    def edit(self, ctx):
        return EditDecision(ctx.segments, [], True, {"note": "no edit"})
