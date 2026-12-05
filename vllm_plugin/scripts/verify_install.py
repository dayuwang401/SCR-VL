"""Import-level check + a real-API probe. Run inside the vLLM env."""
import sys

def main():
    import vllm
    print("vllm", vllm.__version__)

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
    print("imports ok")

    from scr_vl_vllm import compat
    report = compat.check(allow_untested=True)
    print("seam:", report)

    import scr_vl_vllm.scheduler as S
    import scr_vl_vllm.connector as Cn
    print("SCR classes:", S.SCRScheduler.__name__, Cn.SCRConnector.__name__)
    assert issubclass(S.SCRScheduler, Scheduler)
    assert issubclass(Cn.SCRConnector, KVConnectorBase_V1)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    Cn.install_worker_hook()
    assert getattr(GPUModelRunner.update_requests, "_scr_hooked", False)
    print("worker hook installs on GPUModelRunner.update_requests")
    print("VERIFY OK")


if __name__ == "__main__":
    main()
