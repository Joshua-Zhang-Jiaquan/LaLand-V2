"""One fixed causal CPU comparison. All token and per-case arrays stay private."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

import numpy as np

from confirmation_training.binding import bind
from distant_effect import aggregate, verify
from distant_votes import evaluate
from first_latency import provenance
from ordinary_terms import archive
from restart_audit import check, digest
from tail_scope import valid
from tail_scope.guard import Guard
from . import ARCHIVE, approvals, controls, pins

prefix = bind(archive.prefix, FILES=ARCHIVE)
append = bind(archive.append, FILES=ARCHIVE)


def tokens(x):
    check(type(x) is bytes and len(x)>0 and len(x)%4 == 0, "bad input")
    ids = np.frombuffer(x,dtype="<u4")
    check(ids.max() < 248070, "invalid ID")
    return ids


def question(header, i, item):
    opening,common,target = item
    check(0 <= i < 40 and len(common) == 4*266240 and len(target) == 4*256
          and 4*4096 <= len(opening) <= 4*126976 and len(opening)%(4*4096) == 0,
          "changed suffix")
    seq = tokens(common[-4*3840:]+target)
    check(seq.shape == (4096,), "neural input length")
    key = digest([header,i,*(sha256(v).hexdigest() for v in item)])
    return key,seq.tolist()


def inputs(guard):
    for pair,left,right in guard.pairs_in_order():
        yield pair.first.domain,left,right


def load_model(root):
    from first_latency.run import authenticated
    net = authenticated(root,provenance())
    check(net.cfg.decoder == "ar" and sum(p.numel() for p in net.parameters()) == 200693283,
          "missing original weights")
    return net


def capture(panel, root, header, folder, receipt, replay):
    import torch
    from distant_sums.custody import emit
    from endpoint_correction.score import _check
    from shared_stages.capture import validate,measure
    with archive.lease(folder,receipt,writing=not replay):
        if receipt:
            records,chain = prefix(folder,header,receipt,complete=replay)
        else:
            check(not replay,"replay requires a sealed archive")
            records,chain = [],sha256()
            append(folder,chain,0,header,emit)
        net = None
        with torch.inference_mode():
            for i,item in enumerate(x for _,a,b in inputs(panel) for x in (a,b)):
                key,seq = question(header,i,item)
                if i == len(records):
                    check(not replay, "missing capture")
                    if net is None:
                        net = load_model(root)
                    _check(net,torch.tensor([seq],dtype=torch.long),False)
                    frame = measure(net,key,seq)
                    validate(frame)
                    append(folder,chain,i+1,frame,emit)
                    records.append(frame)
                validate(records[i])
                check(records[i]["key"] == key, "wrong target binding")
        result = chain.hexdigest()
        saved,chain2 = prefix(folder,header,result,complete=True)
        check(chain2.digest() == chain.digest() and digest(saved) == digest(records)
              and len(saved)==40, "capture recheck")
    return saved,result


def analyze(panel,header,frames,receipt):
    pairs = []
    for index,(d,a,b) in enumerate(inputs(panel)):
        records = []
        for side,(item,donor) in enumerate(((a,b),(b,a))):
            i = 2*index+side
            obs = frames[i]
            check(question(header,i,item)[0] == obs["key"], "source order changed")
            native = np.asarray(obs["native"], dtype=np.float64)
            data = evaluate(tokens(item[0]),tokens(donor[0]),tokens(item[1]),tokens(item[2]),native)
            check(np.array_equal(data["native"], native), "native changed")
            records.append(data)
        pairs.append((d,*records))
        print(f"{index+1} pairs reconciled",file=sys.stderr,flush=True)
    meta = pins(header,receipt)
    return verify(aggregate(pairs,meta),meta)


def run(args):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.byteorder=="little"
          and all(os.environ.get(k)=="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS",
                                                    "MKL_NUM_THREADS")), "one CPU thread required")
    check((args.receipt is None and not args.replay) or valid(args.receipt), "need valid receipt")
    approved = approvals(args.first,args.second,args.qualification)
    header = controls(approved,args.qualification)
    folder = archive.locations(args.private,args.root,args.pilot)
    panel = Guard(args.pilot)
    check(panel.bind()==approved["inputs"], "different inputs after qualification")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frames,receipt = capture(panel,args.root,header,folder,args.receipt,args.replay)
    return analyze(panel,header,frames,receipt)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("first","second","root","pilot","private"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--qualification",required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay",action="store_true")
    os.umask(0o077)
    print(json.dumps(run(parser.parse_args()),allow_nan=False,sort_keys=True,indent=2))
