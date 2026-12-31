"""Independent Arrow summation of the lengths in the registered source groups."""

import argparse
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from . import (
    HERE,
    INDEX,
    PROVENANCE,
    DOMAINS,
    TARGETS,
    require,
    validate_source,
    key,
    groups_for,
)


def verify(pilot):
    data = json.loads((HERE / "supply.json").read_bytes())
    prior = json.loads((HERE / "opportunities.json").read_bytes())
    config = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    require(key(config) == PROVENANCE, "provenance")
    idx = Path(json.loads(config.read_bytes())["stage"])
    require(key(idx) == INDEX, "index")
    groups, _ = groups_for(pilot)
    require(len(groups) == data["groups"] == 540, "source roster")
    with pq.ParquetFile(idx) as file:
        require(
            file.schema.names == ["unit_dir", "offset", "length", "n_target", "source"],
            "schema",
        )
        for d in DOMAINS:
            ids = [i for i, (src, _) in groups.items() if src.startswith(d + "_")]
            for i in ids:
                validate_source(file.metadata.row_group(i), groups[i][0])
            x = file.read_row_groups(ids, columns=["length"], use_threads=False).column(
                0
            )
            require(
                x.null_count == 0
                and pa.types.is_integer(x.type)
                and pc.min(x).as_py() >= 0,
                "invalid column",
            )
            part = data["by_domain"][d]
            sz = part["sizes"]
            count = lambda c: int(pc.sum(c).as_py())
            high = count(pc.greater(x, 1048576))
            require(
                high == sz["over_limit"]
                and count(pc.less(x, 1024)) == sz["too_short"]
                and len(x) == sz["rows"],
                "rows",
            )
            require(
                sz["within_limits"] == len(x) - high - sz["too_short"], "valid size"
            )
            for w in TARGETS:
                k = str(w)
                n = count(pc.greater_equal(x, w)) - high
                observed = part["windows"][k]
                scheduled = prior["by_domain"][d]["parent"]["windows"][k]["members"]
                require(
                    n == observed["raw"] and n - scheduled == observed["other_ceiling"],
                    "aggregate mismatch",
                )
            del x
    print("All sixteen length ceilings and four size partitions reproduced.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", type=Path, required=True)
    verify(p.parse_args().pilot)
