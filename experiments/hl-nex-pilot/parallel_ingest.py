"""Parallelize only v1 input row validation. Keep database writes ordered, use the stock replay + release checks."""
import os,sys,inspect,sqlite3,hashlib,time,textwrap,multiprocessing as mp, tempfile,shutil
from pathlib import Path
from laland import hl_data as h
from laland.hl_data import *
import pyarrow.parquet as pq

def rows(job):
    first,items=job
    sink=sqlite3.connect(':memory:')
    sink.executescript(TABLES)
    for row in items:
        add(sink,row,shards,hold,tok,exclude,shuffle,text_vocab)
    docs=sink.execute('SELECT * FROM docs ORDER BY rowid').fetchall()
    skips=sink.execute('SELECT * FROM excluded ORDER BY rowid').fetchall()
    assert len(docs)==len(items)
    sink.close()
    return first,docs,skips

def insert_parallel(db,index,src,prior,tokenizer,matcher,seed42,bound):
    global shards,hold,tok,exclude,shuffle,text_vocab
    shards,hold,tok,exclude,shuffle,text_vocab=src,prior,tokenizer,matcher,seed42,bound
    jobs=int(os.environ.get('INGEST_WORKERS','3'))
    packed=pq.ParquetFile(index)
    batches=enumerate(record.to_pylist() for record in packed.iter_batches(batch_size=1024,use_threads=False))
    n=0
    with mp.get_context('fork').Pool(jobs) as pool:
        while True:
            import itertools
            part=list(itertools.islice(batches,2*jobs))
            if not part:break
            for first,docs,skips in pool.imap(rows,part):
                db.executemany('INSERT OR IGNORE INTO excluded VALUES (?,?)',skips)
                db.executemany('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',docs)
                n+=len(docs)
            print(time.ctime(),'index',n,'of',packed.metadata.num_rows,flush=True)
    assert n==packed.metadata.num_rows
    print(time.ctime(),'Checking coverage and groups',flush=True)

original=inspect.getsource(h.index_data)
prefix,rest=original.split('    for record in pq.ParquetFile',1)
payload,finish=rest.split('        for row in record.to_pylist():\n',1)[1].split('    db.executescript(',1)
TABLES=prefix.split('db.executescript("""')[1].split('""")')[0]
add_src='def add(db,row,shards,hold,tok,exclude,shuffle,text_vocab):\n'+textwrap.indent(textwrap.dedent(payload),'    ')
exec(add_src,globals())
index_src=prefix+'    insert_parallel(db,verify_file(root,m["index"]),shards,hold,tok,exclude,shuffle,text_vocab)\n    db.executescript('+finish
exec(index_src,globals())
def build(path,out):
    # Build a private callable with the same replay, accounting and publication checks.
    import types
    local_pack=types.FunctionType(h.pack.__code__,dict(vars(h),index_data=index_data),argdefs=h.pack.__defaults__)
    return local_pack(path,out,4096,42)

if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    print(time.ctime(),'preparing',base,flush=True)
    report=build(base/'raw/input.json',base/'store')
    print('ready',report['splits']['train']['batches'],report['excluded'],flush=True)
