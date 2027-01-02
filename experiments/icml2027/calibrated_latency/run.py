"""Capture or verify registered ordinary development request blocks on CPU."""
from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from shutil import which
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from confirmation_training.binding import bind
from distant_sums import custody
from dual_greedy.f2 import F2
from first_latency import provenance
from first_latency.run import authenticated
from frozen_reader import prepared
from joint_postings import built
from ordinary_backoff.score import roster
from ordinary_terms import archive
from ordinary_terms.capture import replay as recovered
from restart_audit import file_hash
from suffix_native.build import CXX

from . import BLOCKS,TERMS,TIMES,check,header,pin,schedule,wire
from .request import audit, run_block, stamp
from .stats import summarize
from .table import check_setup,validate

FILES = ("bind.json",)+tuple(f"request-{i:02d}.json" for i in range(BLOCKS))
prefix,append = (bind(f,FILES=FILES) for f in (archive.prefix,archive.append))


def panel(root,pilot,endpoint,ordinary,shared,primary,base):
    docs,keys,terms,common = recovered(root,pilot,endpoint,ordinary,TERMS,shared=shared,
                                       primary=primary,base=base,include_shared=True)
    indices = roster(keys,common)
    check(docs.dtype==np.dtype("<u4") and docs.shape==(256,16384) and not docs.flags.writeable
          and terms["native"].shape==(256,256),"changed source panel")
    return [(identity,docs[indices[identity[2]]]) for identity in schedule()]


def recheck(blocks,cases):
    setups,err = [],0.
    for i,b in enumerate(blocks):
        err = max(err,audit(b,*cases[i]))
        if b["setup"] is not None:
            check(b["setup"]["at"]==i,"wrong preparation boundary")
            setups.append(b["setup"])
    if blocks:
        check_setup(setups)
    return err,setups


def evaluate(root,folder,source,cases,library,receipt,replay):
    with archive.lease(folder,receipt,writing=not replay):
        if receipt is None:
            chain = sha256()
            append(folder,chain,0,source,custody.emit)
            receipt = chain.hexdigest()
        blocks,chain = prefix(folder,source,receipt,complete=replay)
        recheck(blocks,cases)
        start = len(blocks)
        if not replay and start<BLOCKS:
            net = authenticated(root,provenance()).requires_grad_(False)
            def plain():
                return nullcontext(F2(net))

            with torch.inference_mode(), torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False):
                before = stamp()
                with prepared(net) as pool:
                    clock = {k:v-b for k,b,v in zip(TIMES,before,stamp(),strict=True)}
                    setup = dict(at=start,layout=asdict(pool.layout),**clock)
                    for i in range(start,BLOCKS):
                        block = run_block(*cases[i],plain,pool.reader,library,setup if i==start else None)
                        append(folder,chain,i+1,block,custody.emit)
        receipt = chain.hexdigest()
        blocks,chain = prefix(folder,source,receipt,complete=True)
        err,setups = recheck(blocks,cases)
        return validate(dict(source,receipt=receipt,summary=summarize(blocks),
                             max_error=err,setups=setups))


def collect(private,receipt=None,replay=False,**inputs):
    check(not replay or pin(receipt),"missing receipt")
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
          torch.get_num_threads()==torch.get_num_interop_threads()==1,"CPU only")
    check(np.__version__=="1.26.4","wrong NumPy runtime")
    folder = archive.locations(private,*inputs.values())
    h = header()
    cases = panel(**inputs)
    with TemporaryDirectory() as tmp, built(parent=tmp) as lib:
        path, = Path(tmp).glob("joint-*/postings.so")
        env = dict(compiler=file_hash(Path(which(CXX[0])).resolve()),library=file_hash(path),
                   reader=sha256(wire(provenance())).hexdigest(),
                   numpy=np.__version__,torch=str(torch.__version__))
        return evaluate(inputs["root"],folder,dict(h,runtime=env),cases,lib,receipt,replay)


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root","pilot","endpoint","ordinary","shared","primary","base","private"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--receipt")
    p.add_argument("--replay",action="store_true")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))
