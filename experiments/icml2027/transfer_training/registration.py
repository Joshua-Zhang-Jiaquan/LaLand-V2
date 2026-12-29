"""Two-arm, seed-45 registration. No operation, worker, lock writer or approval service."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re
import sys

import claim_audit
import costing
import transfer_readiness
import transfer_training
from confirmation import contract, stages
from confirmation_schedule import plan
from confirmation_training import registration as parent
from data import check, sha
from finalist_dev.reports import variant
from long_training import contract as c
from phase_d_parent import roster
from training import config
from transfer_readiness import capacity, cost, protocol as dry

from . import calibration, confirmation

VERSION = "paired-transfer-v1"
DEPS = "77118dcc16bc17db687cd30ef3c8bd1dc13871b96f7478f6c1e28fe3fe4865a3"
SCHEDULE = capacity.SCHEDULE


def files():
    """Bind the new verifier and all executable dependencies beyond 5f294af."""
    groups = (claim_audit, costing, transfer_readiness, transfer_training)
    pins = {}
    for group in groups:
        root = Path(group.__file__).resolve().parent
        check(root.name == group.__name__, "unexpected transfer dependency")
        for key, module in tuple(sys.modules.items()):
            if (
                key.split(".")[0] == root.name
                and "tests" not in key.split(".")
                and getattr(module, "__file__", None)
            ):
                check(Path(module.__file__).resolve().parent == root, "mixed transfer code")
        for path in sorted(root.glob("*.py")):
            check(path.resolve() == path, "redirected source")
            pins[f"{root.name}/{path.name}"] = sha(path)
    check(
        c.digest({k: v for k, v in pins.items() if not k.startswith("transfer_training/")})
        == DEPS
        and parent.sources() == dry.RUNTIME,
        "changed paired runtime or review source",
    )
    return {"experiments/icml2027/" + k: v for k, v in pins.items()}


def sources(settings):
    parent.manifest(settings)
    required = files()
    entries = {
        k: v for v, k in (line.split("  ", 1) for line in settings["manifest"].splitlines())
    }
    roots = tuple(sorted({k.rsplit("/", 1)[0] + "/" for k in required}))
    actual = {k: v for k, v in entries.items() if k.startswith(roots) and k.endswith(".py")}
    check(
        actual == required and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", settings["commit"]),
        "incomplete transfer release or invalid commit",
    )
    return c.digest(dict(protocol=VERSION, core=dry.RUNTIME, extra=required))


@dataclass(frozen=True)
class Pins:
    # All supplied separately by trusted reviewers. The packet cannot self-authenticate.
    registered: str
    expected: str
    handoff: str
    confirmation: str
    calibration: str
    producer: str
    calibration_release: str


def _financial(settings, measurement, intent):
    check(
        set(settings) == {"reserve", "long_rates", "charged_transfer_hours"}
        and set(settings["long_rates"]) == set(contract.ROLES)
        and calibration.positive(settings["reserve"])
        and settings["reserve"] < 1
        and calibration.positive(settings["charged_transfer_hours"])
        and settings["charged_transfer_hours"] >= measurement["measured_h100_hours"],
        "unfunded or unmeasured preflight",
    )
    speeds = {}
    for role, v in settings["long_rates"].items():
        paths = measurement["profiles"][role]
        packed, stream = (
            paths[p]["observed_global_positions_per_second"] for p in calibration.PATHS
        )
        check(
            type(v) is list
            and len(v) == 4
            and all(calibration.positive(x) and x <= stream for x in v),
            "wider rate assumptions exceed observed 16K stream",
        )
        speeds[role] = [packed, stream, *v]
    result = cost.project(
        speeds=speeds,
        reserve=settings["reserve"],
        target=intent["trainer_hours"],
        bands=intent["bands"],
        tolerance=intent["hour_tolerance"],
    )
    charged = settings["charged_transfer_hours"]
    check(
        charged + result["forecast_including_reserve"] <= cost.PHASE_LIMIT
        and charged + 2 * intent["trainer_hours"] <= cost.PHASE_LIMIT
        and result["forecast_within_five_days"]
        and result["projected_match"]["matched"],
        "transfer budget or matched 524K exposure is infeasible in this scenario",
    )
    return dict(
        prior_transfer_hours=charged,
        projected_pair=result,
        measured_width=16384,
        assumed_widths=[15936, *stages.CAPS[1:]],
        stage_remeasurement_required=True,
    )


def _arms(prior, arms, intent):
    names, models, specs = {}, {}, []
    for role in contract.ROLES:
        a = arms[role]
        _, full = capacity.recipes(a["label"])
        recipe = replace(full, steps=c.BASE, pin_hours=sorted({1.0, intent["trainer_hours"]}))
        check(
            variant(recipe.fixed()) == intent[role]
            and recipe.seed == 45
            and recipe.teacher_sha256 == prior.lock["models"][role]["teacher"]
            and recipe.pin_steps == [128, 512]
            and recipe.policy == [1, 1024, 60]
            and not recipe.stream,
            "noncanonical transfer recipe",
        )
        plan.bind(SCHEDULE, recipe, intent, role, plan.receipt(SCHEDULE))
        # Only the fields needed by the existing offline checkpoint verifier.
        specs.append(dict(id=recipe.id, phase="transfer", config=asdict(recipe)))
        names[recipe.id] = dict(role=role, seed=45, order=dry.ORDER, variant=intent[role])
        models[role] = dict(
            **a["model"],
            config_sha256=a["config_sha256"],
            teacher=recipe.teacher_sha256,
            teacher_hours=prior.lock["models"][role]["teacher_hours"],
        )
    check(len(names) == len(specs) == 2, "incomplete or duplicate pair")
    return specs, names, models


def derive(prior, packet, pins):
    """Return deterministic verifier input for comparison with an independently issued lock."""
    check(
        type(prior) is parent.Registration
        and type(pins) is Pins
        and all(c.is_hash(v) for v in asdict(pins).values())
        and c.digest(packet) == pins.expected
        and packet["protocol"] == VERSION
        and set(packet)
        == {
            "protocol",
            "intent",
            "handoff",
            "review",
            "audit",
            "calibration",
            "release",
            "budget",
        }
        and set(packet["release"]) == {"commit", "manifest", "release_sha256"},
        "uncommitted transfer proposal",
    )
    runtime = sources(packet["release"])
    intent = packet["intent"]
    check(
        set(intent) == (set(prior.packet["intent"]) - {"execution"}) | {"previous"}
        and not set(intent).intersection(contract.PRIVATE_PINS),
        "public intent only, with a separate execution commitment",
    )
    review = dry.after(
        prior,
        packet["review"],
        packet["handoff"],
        intent,
        approved_sha256=pins.handoff,
        transfer_sha256=pins.registered,
    )
    check(
        review["pair"]["parameter_gate"]
        and not review["pair"]["batch8_kv_impossible_on_80_gib"]
        and intent["serving"]["efficient"] == intent["control"],
        "unmatched or unbudgeted serving control",
    )
    association = confirmation.validate(
        prior,
        packet["review"],
        packet["handoff"],
        packet["audit"],
        expected=pins.confirmation,
    )
    arms = review["arms"]
    measurement = calibration.assess(
        packet["calibration"],
        arms,
        expected=pins.calibration,
        producer=pins.producer,
        release=pins.calibration_release,
    )
    costs = _financial(packet["budget"], measurement, intent)
    specs, owners, models = _arms(prior, arms, intent)
    return dict(
        protocol=VERSION,
        commit=packet["release"]["commit"],
        release_sha256=packet["release"]["release_sha256"],
        runtime=runtime,
        pins=asdict(pins),
        confirmed=association,
        registered=pins.registered,
        selection=intent["selection"],
        approved=specs,
        owners=owners,
        models=models,
        schedule=plan.receipt(SCHEDULE),
        clock=intent["clock"],
        trainer_hours=intent["trainer_hours"],
        hour_tolerance=intent["hour_tolerance"],
        bands=intent["bands"],
        historical_teacher_preparation=dict(prior.lock["teacher_preparation"]),
        calibration=measurement,
        resource_envelope=costs,
        production_profiles_pending=True,
        terminal_quality_pending=True,
        terminal_serving_pending=True,
        review_required=True,
    )


@dataclass(frozen=True)
class Registration:
    prior: parent.Registration
    packet: dict
    pins: Pins
    lock: dict
    approved: str

    def verify(self):
        check(
            c.is_hash(self.approved)
            and c.digest(self.lock) == self.approved
            and c.digest(derive(self.prior, self.packet, self.pins)) == self.approved,
            "missing or unreproducible reviewed transfer lock",
        )
        return self

    def run(self, run_id):
        self.verify()
        return self._bound(run_id)

    def _bound(self, run_id):
        spec = roster.spec_for(self.lock, run_id)
        role = self.lock["owners"][run_id]["role"]
        intent = self.packet["intent"]
        recipe = config.Recipe(**spec["config"])
        schedule = plan.bind(SCHEDULE, recipe, intent, role, self.lock["schedule"])
        binding = dict(
            protocol=VERSION,
            runtime=self.lock["runtime"],
            registered=self.pins.registered,
            registration=self.pins.expected,
            approved=self.approved,
            release_sha256=self.lock["release_sha256"],
            run_id=run_id,
            role=role,
            schedule=schedule,
            pair=intent["runs"]["45"],
            variant=intent[role],
            teacher_sha256=recipe.teacher_sha256,
            confirmation_sha256=self.pins.confirmation,
            prior_approved=self.prior.approved,
            calibration_sha256=self.pins.calibration,
            handoff_sha256=self.pins.handoff,
        )
        return Run(self, spec, recipe, SCHEDULE, binding)


def teacher_parameters(teacher):
    return 199635840 if teacher else 0


class Run(parent.Run):
    @property
    def releases(self):
        return self.registration.prior.packet["releases"]

    def check_meta(self, meta):
        super().check_meta(meta)
        check(
            self.schedule == SCHEDULE
            and self.binding["approved"] == self.registration.approved
            and self.binding["protocol"] == VERSION
            and self.recipe.teacher_sha256 == self.model["teacher"],
            "wrong transfer binding",
        )
        if "teacher_params" in meta:
            check(
                meta["teacher_params"] == teacher_parameters(self.model["teacher"])
                and meta["params"] == self.model["parameters"],
                "wrong transfer student or teacher",
            )
        if "step" in meta:
            step = meta["step"]
            check(
                type(step) is int
                and 1 <= step <= len(config.STEPS)
                and meta["tokens"] == c.TOKENS[step]
                and set(self.recipe.pin_steps) <= set(meta["pins"]),
                "invalid checkpoint exposure or retention",
            )
            for key, value in meta["cost_steps"].items():
                check(
                    key in {str(h) for h in self.recipe.pin_hours}
                    and type(value) is int
                    and 1 <= value <= step
                    and value in meta["pins"],
                    "unprotected transfer crossing",
                )
