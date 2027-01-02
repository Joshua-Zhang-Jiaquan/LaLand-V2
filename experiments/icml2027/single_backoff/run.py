"""Compare three readers only after all private score archives authenticate."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from confirmation_training.binding import bind
from ordinary_backoff import TOL, check, score, wire
from repeat_contribution.measure import inputs as postings
from . import header, inputs
from .stats import panel


def one(doc, terms):
    """Build identical causal postings once for each length, then vary only neural terms."""
    check(doc.shape==(16384,) and doc.dtype==np.dtype("<u4")
          and terms.shape==(3,256) and terms.dtype==np.float64 and np.isfinite(terms).all()
          and terms.min()>=0, "bad matched predictions")
    out = [terms]
    support = np.empty(256,dtype=np.bool_)
    for crop in (doc[-4096:],doc):
        rows, groups = score.lists(crop)
        def cached(ids):
            check(ids is crop, "wrong index")
            return rows, groups
        policy = bind(score.policy, lists=cached)
        values = []
        for native in terms:
            arr, errors, _ = policy(crop,native)
            check(np.array_equal(arr[0],native) and errors[0]<=TOL, "changed reader terms")
            values.append(arr[4])
        out.append(np.stack(values))
        if len(crop)==16384:
            # Use labels only at the accounting step, with every forecast already formed.
            seen = set(map(int,crop[:-256]))
            for i,(row,group) in enumerate(zip(rows,groups,strict=True)):
                t = 16128+i
                y = int(crop[t])
                support[i] = postings(row,group,t).classify(y,t,seen)[1]!="unsupported"
                seen.add(y)
    return np.stack(out),support


def join(f1,converted):
    docs,keys,a,common = f1
    same,k,b,c = converted
    check(np.array_equal(docs,same) and tuple(keys)==tuple(k) and tuple(common)==tuple(c)
          and docs.shape==same.shape==(256,16384) and docs.dtype==same.dtype==np.dtype("<u4")
          and not docs.flags.writeable and not same.flags.writeable, "different matched rows")
    for source in a,b:
        check(set(source)=={"native","f2_native"} and all(
              x.shape==(256,256) and x.dtype==np.float64 and np.isfinite(x).all()
              and x.min()>=0 and not x.flags.writeable for x in source.values()),
              "bad archive layout")
    check(np.array_equal(a["f2_native"],b["f2_native"]), "unaligned live terms")
    rows = score.roster(keys,common)
    return rows,docs,np.stack((a["native"],b["native"],a["f2_native"]),axis=1)


def collect(*,original,converted,original_receipt,converted_receipt,**kwargs):
    from single_terms.capture import replay
    from .table import verify
    old,_ = inputs()
    root = kwargs.pop("root")
    pilot = kwargs.pop("pilot")
    endpoint = kwargs.pop("endpoint")
    check(kwargs["ordinary_receipt"]==old["terms"]
          and original.resolve(strict=True)!=converted.resolve(strict=True), "bad receipt pair")
    meta = header(original_receipt,converted_receipt)
    items = [replay(root,pilot,endpoint,private,receipt,arm=arm,**kwargs)
             for arm,private,receipt in (("F1",original,original_receipt),
                                         ("F2",converted,converted_receipt))]
    indices,docs,native = join(*items)
    scores,votes = [],[]
    for k,i in enumerate(indices):
        x,v = one(docs[i],native[i])
        scores.append(x)
        votes.append(v)
        if not (k+1)%60:
            print(k+1,"verified documents",file=sys.stderr,flush=True)
    return verify(dict(meta, **panel(np.stack(scores),np.stack(votes))))


def main():
    p = ArgumentParser(allow_abbrev=False,description=__doc__)
    for k in ("root","pilot","endpoint","ordinary","one","primary","base","shared",
              "original","converted"):
        p.add_argument("--"+k,required=True,type=Path)
    for k in ("original","converted","ordinary"):
        p.add_argument("--"+k+"-receipt",required=True)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))


if __name__=="__main__":
    main()
