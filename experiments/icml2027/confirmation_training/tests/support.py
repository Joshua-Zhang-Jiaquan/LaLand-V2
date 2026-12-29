"""Entirely artificial rankings and manifests. No input tokens are used."""

from hashlib import sha256
from confirmation_schedule import plan
from phase_d_parent.tests import fakes
from training import config
from confirmation_training import registration as reg


def packet(monkeypatch):
    doc = fakes.packet(monkeypatch)
    monkeypatch.setattr(plan, "INVENTORY", config.INVENTORY)
    plan.order_id.cache_clear()
    doc["protocol"] = reg.VERSION
    ops = doc["operations"]
    ops["manifest"] += "".join(f"{v}  {k}\n" for k, v in sorted(reg.files().items()))
    ops["release_sha256"] = sha256(ops["manifest"].encode()).hexdigest()
    intent = doc["intent"]
    intent["execution"] = reg.described(ops["release_sha256"])
    for key, item in intent["runs"].items():
        item["order"] = reg.order(int(key))
    return doc


def registration(doc):
    pins = fakes.pins(doc)
    lock = reg.proposed(doc, **pins)
    return reg.Registration(doc, lock, approved=reg.c.digest(lock), **pins)
