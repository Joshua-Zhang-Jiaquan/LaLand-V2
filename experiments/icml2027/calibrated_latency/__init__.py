"""Sixteen paired requests with an authenticated, prepared F2 at fixed seed."""
from hashlib import sha256
from pathlib import Path

from ordinary_backoff import check, pin, read, wire

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = "e007003098bde8f45c9ff6c63cc1003a91c14266454e03ed7dcb2cf5a00a713d"
PARENT = "f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947"
TERMS = "3d4b1b6d19065e17aa1d9c094b9414058d8485aeb26c3adfbe670b98f30743c0"
CHECKPOINT = "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5"
PATHS = ("N4","N16","C4","C16")
TIMES = ("cpu","wall")
PROMPT = 16128
STEPS = 33
V = 248070
BLOCKS = 16


def schedule():
    for j,rank in enumerate((7,21,37,51)):
        for t in range(4):
            d = (t+2*j)%4
            order = tuple(PATHS[(h+d+j)%4] for h in (0,1,3,2))
            yield d,j,60*d+rank,order


def header():
    check(sha256((HERE/"DESIGN.md").read_bytes()).hexdigest()==PLAN,"timing design changed")
    base = read(ROOT/"calibrated_cache/result.json",PARENT)
    check(base["terms"]==TERMS and base["checkpoint"]==CHECKPOINT and base["step"]==11778 and
          base["documents"]==240 and base["seed"]==42,"wrong development parent")
    packages = ("calibrated_latency","dual_greedy","joint_reader","joint_postings",
                "frozen_reader","prepared_inference","calibrated_cache","ordinary_terms",
                "first_latency","historical_reader","suffix_cache","backoff_state",
                "prepared_incremental","adaptive_greedy","copy_path")
    files = [p for name in packages for p in sorted((ROOT/name).glob("*.py"))]
    check(all(any(p.parent.name==s for p in files) for s in packages),"source package missing")
    files += [ROOT/x for x in ("joint_postings/index.cpp","historical_reader/files.json",
        "confirmation_training/binding.py","ordinary_backoff/score.py","distant_sums/custody.py","distant_sums/reader.py",
        "suffix_native/build.py","reader_cost/__init__.py","ordinary_backoff/__init__.py")]
    tree = {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(version="calibrated-latency-v1",plan=PLAN,parent=PARENT,
                code=sha256(wire(tree)).hexdigest(),checkpoint=CHECKPOINT,
                seed=42,step=11778,positions=10**10,split="development",
                documents=BLOCKS,requests=BLOCKS*4,targets=STEPS*BLOCKS,
                batch=1,threads=1,cpu_bf16=True,training=False,selection=False)
