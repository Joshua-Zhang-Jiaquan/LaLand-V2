"""One generated layer on CPU. Run each allocator measurement in a fresh process."""

import hashlib, os, resource, time
import torch
from types import SimpleNamespace
from cycle_four.model import preset
from model import Layer, LaLaLanD


def run():
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or torch.get_default_device().type != "cpu"
    ):
        raise ValueError("CPU experiment only")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    c = preset("H1")
    net = SimpleNamespace(cfg=c)
    l = Layer(c).float().eval()
    inp = torch.randn(1, 128, 32, c.d_model, dtype=torch.bfloat16)
    s = hashlib.sha256()
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i in range(22):
            if i == 2:
                t = time.process_time()
                before = resource.getrusage(resource.RUSAGE_SELF)
            out, carry = l(
                inp,
                LaLaLanD.rotation(net, inp, 4096 * i),
                None,
                None if i == 0 else carry,
                4096 * i,
            )
            if i in (0, 21):
                for x in (out, carry):
                    s.update(x.contiguous().view(torch.uint8).numpy().data)
        r = resource.getrusage(resource.RUSAGE_SELF)
        print(
            "layers",
            c.encoder_layers,
            "threshold",
            os.environ["MALLOC_MMAP_THRESHOLD_"],
            "cpu",
            round(time.process_time() - t, 3),
            "sys",
            round(r.ru_stime - before.ru_stime, 3),
            "faults",
            r.ru_minflt - before.ru_minflt,
            "max",
            r.ru_maxrss,
            "trace",
            s.hexdigest(),
            flush=True,
        )


if __name__ == "__main__":
    run()
