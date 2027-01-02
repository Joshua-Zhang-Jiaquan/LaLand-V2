"""Check identities and clocks and display aggregate timings with no individual cases."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from frozen_reader import account
from . import BLOCKS,TIMES,check,header,pin,read,wire
from .stats import render as timing_table, validate as timing_check


def check_setup(setups):
    check(type(setups) is list and 1<=len(setups)<=BLOCKS,"preparation count")
    slots = []
    for setup in setups:
        check(set(setup)=={"at","layout",*TIMES} and
              all(type(setup[t]) is int and setup[t]>0 for t in TIMES),"setup clocks")
        a = setup["layout"]
        check(set(a)=={"source_storage_bytes","additional_storage_bytes","prepared_bf16_values",
                      "retained_fp32_values","parameter_objects","buffer_objects"} and
              all(type(v) is int and v>=0 for v in a.values()) and a==setups[0]["layout"],
              "model storage")
        half,full = a["prepared_bf16_values"],a["retained_fp32_values"]
        check(half>0 and full>0 and a["parameter_objects"]>0
              and half+full==200693283 and 4*(half+full)==a["source_storage_bytes"]
              and 2*half+4*full==a["additional_storage_bytes"],"storage equations")
        model = account("200m",0)
        check(all(a[k]==model[k] for k in a if k in model),"weight layout changed")
        i = setup["at"]
        check(type(i) is int and 0<=i<BLOCKS and (i>slots[-1] if slots else i==0),
              "setup order")
        slots.append(i)


def validate(z):
    h = header()
    check(set(z)==set(h)|{"runtime","summary","receipt","setups","max_error"} and
          wire({k:z[k] for k in h})==wire(h) and pin(z["receipt"]),"wrong timing identity")
    runtime = z["runtime"]
    check(set(runtime)=={"torch","numpy","compiler","library","reader"} and
          all(pin(runtime[k]) for k in ("compiler","library","reader")) and
          runtime["numpy"]=="1.26.4" and type(runtime["torch"]) is str and
          0<len(runtime["torch"])<60,"invalid runtime")
    err = z["max_error"]
    check(type(err) is float and isfinite(err) and 0<=err<=1e-10,"calibration mismatch")
    check_setup(z["setups"])
    timing_check(z["summary"])
    return z


def render(data):
    z = validate(data)
    setup = z["setups"]
    lines = ["# CPU inference on ordinary text", "",
             "[Design](DESIGN.md) · [Reproduction](README.md) · "
             "[Language comparison](../calibrated_cache/TABLES.md)", "",
             "One prepared F2 at step 11,778, seed 42. We measured 64 requests from "
             "16 development documents. Each reader accepted 33 supplied tokens, "
             "including the first token after a complete 32-slot block. "
             "The original native reader and each matching neural prefix agreed "
             "exactly on greedy choices and accepted-token losses. The largest "
             f"calibration error against independent probability products was {z['max_error']:.3g} nats.",
             "", "## Preparation", "",
             "| Preparation | CPU ms | Wall ms | FP32 source bytes | Added replica bytes |",
             "|---|---:|---:|---:|---:|"]
    for j,s in enumerate(setup,1):
        a = s["layout"]
        lines.append(f"| {j} | {s['cpu']/1e6:.2f} | {s['wall']/1e6:.2f} | "
                     f"{a['source_storage_bytes']:,} | {a['additional_storage_bytes']:,} |")
    lines += ["","Each recorded preparation precedes at least one completed block. "
              "Setup, checkpoint I/O and compilation are outside the request clocks. "
              "Weight bytes exclude workspaces, transient buffers and index arrays.",
              "", timing_table(z["summary"]).strip(),"",
              "The small development panel, serial CPU kernels and shared host limit the inference. "
              "Timings cover controlled inputs with fixed continuations. Free generation, "
              "longer histories and GPU serving remain open."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("result",type=Path)
    p.add_argument("--sha256",required=True)
    args = p.parse_args()
    print(render(read(args.result,args.sha256)),end="")
