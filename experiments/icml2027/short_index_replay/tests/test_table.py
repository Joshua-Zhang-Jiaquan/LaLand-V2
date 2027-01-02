"""Check public arithmetic and canonical receipts on fabricated votes only."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from confirmation_training.binding import bind

from short_index_replay import RESULT, encode, record, table


def previous():
    views = {k:dict(keys=[dict(votes=n//j) for j in (1,2,3)])
             for k,n in (("buffer",1100),("intact",5600),("exchange",9100))}
    work = dict(misses=1500,votes_1=2500,votes_2=950,votes_3=201)
    return dict(activity=dict(all=dict(eligible=8390,views=views)),work=work,
                implementation="fake",parent="old",panel="generated")


def sample(name):
    return record(name,previous(),dict(compiler="a0"*32,library="b1"*32))


def generated():
    return bind(table.verify, source=lambda name:previous())


class Public(TestCase):
    def test_both_summaries_and_repeat(self):
        validate = generated()
        render = bind(table.render,verify=validate)
        with TemporaryDirectory() as tmp:
            primary, other = (Path(tmp)/label for label in ("one","two"))
            for name in RESULT:
                data = encode(sample(name))
                pin = sha256(data).hexdigest()
                primary.write_bytes(data)
                other.write_bytes(data)
                text = render(primary,pin,other)
                self.assertIn("byte-identical",text)
                self.assertNotIn(tmp,text)
                self.assertIn("33,560" if name=="backoff_state" else "1,500",text)
                with self.assertRaises(ValueError):
                    validate(primary,pin,primary)
                other.write_bytes(data+b" ")
                with self.assertRaises(ValueError):
                    validate(primary,pin,other)
                with self.assertRaises(ValueError):
                    validate(primary,"0"*64)

    def test_reject_rehashed_false_receipts(self):
        data = sample("backoff_state")
        changes = {"step":11650, "extra":[1], "compiler_builds":True,
                   "parent":"missing", "implementation":"a"*64,
                   "build/library":"missing", "storage_bytes/reference_arrays":1,
                   "streams/intact/appends":0, "streams/exchange/crop_votes_2":4,
                   "streams/intact/ordered_checks":True, "streams/exchange/closed":999,
                   "inputs/source":"different", "reproduced_sha256":RESULT["backoff_shared"]}
        for k, v in changes.items():
            changed = deepcopy(data)
            *parts, field = k.split("/")
            row = changed
            for p in parts:
                row = row[p]
            row[field] = v
            value = encode(changed)
            verify = bind(table.verify,payload=lambda path:value,source=lambda name:previous())
            with self.subTest(k=k),self.assertRaises(ValueError):
                verify("generated",sha256(value).hexdigest())
