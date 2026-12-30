"""Two exploratory contrasts on a single development seed."""

# The cell order in each row is neither factor, first only, second only, both.
DESIGNS = {
    "forget_write": (("forget", "write"), ("S08", "S09", "S10", "S11")),
    "memory_adjustment": (("both_gates", "disable_adjustment"), ("S08", "S11", "S12", "S13")),
}
LABELS = {
    "S08": "08-pointer",
    "S09": "09-forget",
    "S10": "10-write",
    "S11": "11-gated",
    "S12": "12-add-unadjusted",
    "S13": "13-gated-unadjusted",
}
PROTOCOL = dict(
    version="gate-panel-v1",
    split="development",
    seed=42,
    step=512,
    positions=268435456,
    exploratory=True,
    forget_write_post_hoc=True,
    affects_nomination=False,
    draws=10000,
    bootstrap_seeds=dict(language=77, linked=42, probes=42),
    cells={k: list(slots) for k, (_, slots) in DESIGNS.items()},
    units=dict(
        long_nll="nats per token",
        short_nll="nats per token",
        context_benefit="4K minus 16K nats per token",
        linked_nll="nats per answer token",
        exact="fraction of answers",
        probe_net="intact minus removed exact fraction",
    ),
)
