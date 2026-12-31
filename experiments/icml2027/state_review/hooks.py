"""Student hooks for the locked campaign controller. No scheduler client."""

from dataclasses import dataclass
from pathlib import Path

from data import check
from evaluation.long_context import digest, is_hash
from state_loop import recipe, worker
from state_mount import command, verify as files

from . import reviewed_command


def inventory(private, spec):
    allowed = {recipe.design(arm)["id"] for arm in recipe.ROSTER}
    check(recipe.validate(spec) in allowed, "unexpected student")
    for file in (private / "ledger").glob("*/*/spec.json"):
        prior = files.read(file)
        rid = file.parent.parent.name
        if any(k.startswith(recipe.VERSION + "-") for k in (rid, prior["id"])):
            check(
                rid in allowed and recipe.validate(prior) == rid,
                "unregistered prior state job",
            )


@dataclass(frozen=True)
class Hooks:
    """Use only after independent admission, in the existing controller lease."""

    private: Path
    pilot: Path
    proposal: dict

    def approved(self, spec):
        rid = recipe.validate(spec)
        proof = self.proposal
        ticket = proof["ticket"]
        pin = proof["review"]
        check(
            is_hash(pin)
            and digest(ticket) == pin
            and ticket["version"] == recipe.VERSION
            and ticket["attempts"].keys() == {rid}
            and ticket["minutes"] == {rid: spec["minutes"]}
            and ticket["recipes"] == {rid: digest(spec["config"])}
            and proof["configs"] == {rid: spec["config"]}
            and files.read(self.private / "locks" / recipe.VERSION / (pin + ".json"))
            == ticket,
            "changed state proposal",
        )
        return rid

    def inventory(self, private, spec):
        check(private == self.private, "different control store")
        self.approved(spec)
        inventory(private, spec)

    def stamp(self, path, value):
        """Only the original host writer persists this manifest and its files."""
        proof = self.proposal
        spec = files.read(path.parent / "spec.json", value["spec"])
        rid = self.approved(spec)
        t = proof["ticket"]
        attempt = t["attempts"][rid]
        check(
            path == self.private / "ledger" / rid / attempt / "manifest.json"
            and value["name"] == rid + "/" + attempt
            and value["commit"] == t["commit"]
            and value["release"] == t["release"]
            and value["phase"] == spec["phase"]
            and value["inputs"] == {spec["teacher"]: t["teacher"]}
            and "iterative_review" not in value,
            "wrong manifest",
        )
        return dict(value, iterative_review=proof["review"])

    def join(self, args):
        """This hook stages files. Never use to preview a proposal."""
        _, _, folder, store, pilot, pin = args
        work = Path(folder)
        spec = files.read(work / "spec.json")
        rid = self.approved(spec)
        t = self.proposal["ticket"]
        check(
            Path(store) == self.private
            and Path(pilot) == self.pilot
            and work == self.private / "ledger" / rid / t["attempts"][rid]
            and files.read(work / "manifest.json", pin)["iterative_review"]
            == self.proposal["review"],
            "different staging proposal",
        )
        root = files.shared(self.pilot)
        expected = reviewed_command(
            root, root / "ledger" / rid / work.name, self.pilot, t["commit"], pin
        )
        result = command(args)
        check(result == expected, "worker command changed")
        return result

    validate_spec = staticmethod(recipe.validate)
    train_module = staticmethod(worker.module)
