"""Clock a shared interface and audit serial predictions against separate oracles."""
from contextlib import ExitStack
import gc
from math import fsum, isfinite
from time import perf_counter_ns, process_time_ns

import numpy as np

from backoff_state import EMPTY, lookup
from calibrated_cache import State
from calibrated_cache.reference import products
from dual_greedy import Projection
from joint_reader import Session
from suffix_cache import oracle
from . import PATHS, PROMPT, STEPS, TIMES, V, check, wire


def stamp():
    return process_time_ns(),perf_counter_ns()


def measure(open_reader,lib,path,x,y):
    check(path in PATHS and x.shape==(PROMPT,) and y.shape==(STEPS,),"wrong timing request")
    sparse = path.startswith("C")
    prefix = x[-3840:] if path.endswith("4") else x
    offset = len(prefix)-3840 if sparse else 0
    predictions,marks = [],[]
    gc.collect()
    begin = stamp()
    with ExitStack() as stack:
        reader = stack.enter_context(open_reader())
        if sparse:
            session = stack.enter_context(Session(reader,prefix,library=lib,controls=False,
                                                   neural_start=offset))
            size = session.array_bytes
        else:
            reader.prefill(prefix)
            size = 0
        marks.append(stamp())
        for i in range(STEPS):
            if sparse:
                choice = session.predict()
                step = session.accept(int(y[i]))
                predictions.append([choice.native,step.scores.native,
                                    choice.calibrated,step.scores.calibrated])
            else:
                p = Projection(reader.emit(),reader.vocab,(),0.)
                best = p.greedy("base")
                actual = int(y[i])
                nll = p.scores(actual).base
                del p
                reader.append(actual)
                predictions.append([best,nll,best,nll])
            if i in (0,7,31,32):
                marks.append(stamp())
        end = reader.position
    marks.append(stamp())
    check(end==len(prefix)-offset+STEPS,"missing acceptance")
    clocks = {k:[t[j]-begin[j] for t in marks] for j,k in enumerate(TIMES)}
    return dict(path=path,serial=predictions,index_bytes=size,**clocks)


def scores(path,serial,ids):
    check(path in PATHS and type(serial) is list and len(serial)==STEPS,"serial trace")
    for row in serial:
        check(type(row) is list and len(row)==4 and
              all(type(i) is int and 0<=i<V for i in row[::2]) and
              all(type(v) is float and isfinite(v) and v>=0 for v in row[1::2]),
              "decision or score")
    return dict(hits=sum(int(y)==v[2] for y,v in zip(ids,serial,strict=True)),
                nll=fsum(v[3] for v in serial))


def direct(x,y,base):
    # Slice only the strictly accepted prefix at every comparison.
    stream = np.concatenate([x,y])
    rows,groups = [],[]
    for i in range(len(x),len(x)+len(y)):
        seen = stream[:i]
        row = oracle._scan(seen)
        rows.append(row)
        groups.append(EMPTY if row else lookup.scan(seen))
    return [z[0] for z in products(y.tolist(),base,rows,groups)]


def controls(plain,x,y):
    """One untimed pass per native crop. Check both compact argmax sequences."""
    raw = {k:[] for k in ("N4","N16")}
    chosen = {"C4":[],"C16":[]}
    state = {k:State() for k in chosen}
    seen = np.empty(len(x)+STEPS,dtype="<u4")
    seen[:len(x)] = x
    for path in raw:
        with plain() as reader:
            reader.prefill(x[-3840:] if path=="N4" else x)
            for i in range(STEPS):
                proj = Projection(reader.emit(),reader.vocab,(),0.)
                top = proj.greedy("base")
                forecasts = {}
                if path=="N4":
                    for k,left in (("C4",len(x)-3840),("C16",0)):
                        hist = seen[left:len(x)+i]
                        exact = oracle._scan(hist)
                        short = EMPTY if exact else lookup.scan(hist)
                        f = state[k].predict(exact,short,len(hist))
                        choices = set(proj.candidates).union(j for j,_ in f.atoms)
                        def key(j):
                            return f.loss(j,proj.scores(j).base),j
                        chosen[k].append(min(choices,key=key))
                        forecasts[k] = f
                actual = int(y[i])
                nll = proj.scores(actual).base
                del proj
                raw[path].append([top,nll,top,nll])
                for k,f in forecasts.items():
                    _,state[k] = f.observe(actual,nll)
                if path=="N4":
                    seen[len(x)+i] = actual
                reader.append(actual)
            check(reader.position==(3840 if path=="N4" else len(x))+STEPS,"raw length")
    return raw,chosen


def audit(block,identity,doc):
    d,j,_,order = identity
    check(set(block)=={"domain","slot","runs","raw","setup","chosen"} and
          type(block["slot"]) is int and type(block["domain"]) is int and
          (block["domain"],block["slot"])==(d,j) and len(block["runs"])==4 and
          set(block["raw"])=={"N4","N16"},"block identity")
    x,y = doc[:PROMPT],doc[PROMPT:PROMPT+STEPS]
    for name,v in block["raw"].items():
        scores(name,v,y)
        check(all(r[:2]==r[2:] for r in v),"invalid raw trace")
    check(set(block["chosen"])=={"C4","C16"},"missing control choices")
    base = [r[1] for r in block["raw"]["N4"]]
    errors = []
    for path,z in zip(order,block["runs"],strict=True):
        check(z["path"]==path and set(z)=={"path","serial","index_bytes","cpu","wall",
                                           "hits","nll"},"request order or schema")
        check(wire({k:z[k] for k in ("hits","nll")})==wire(scores(path,z["serial"],y)),
              "summary mismatch")
        native = block["raw"]["N16" if path=="N16" else "N4"]
        check(all(a[:2]==b[:2] for a,b in zip(z["serial"],native,strict=True)),
              "native preparation changed output")
        if path.startswith("C"):
            check(wire([t[2] for t in z["serial"]])==wire(block["chosen"][path]),
                  "changed calibrated greedy choice")
            gold = direct(x if path=="C16" else x[-3840:],y,base)
            errors.extend(abs(a[3]-expected) for a,expected in zip(z["serial"],gold,strict=True))
        else:
            check(z["serial"]==native,"unexpected native choice")
    check(len(errors)==2*STEPS and max(errors)<=1e-10,"sparse audit failed")
    return max(errors)


def run_block(identity,doc,plain,prepared,library,setup):
    d,j,_,order = identity
    x,y = doc[:PROMPT],doc[PROMPT:PROMPT+STEPS]
    raw,chosen = controls(plain,x,y)
    runs = [measure(prepared,library,path,x,y) for path in order]
    for z in runs:
        z.update(scores(z["path"],z["serial"],y))
    block = dict(domain=d,slot=j,runs=runs,raw=raw,chosen=chosen,setup=setup)
    audit(block,identity,doc)
    return block
