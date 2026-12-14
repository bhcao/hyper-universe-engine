#!/usr/bin/env python3

# Copyright (C) 2026 HUE Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

"""Generate the SnapPy domains listed in assets/manifolds/index.json."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import snappy

INDEX = Path(__file__).resolve().parents[1] / "assets/manifolds/index.json"
METRIC = (-1, 1, 1, 1)


def catalog(index: Path):
    groups = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or groups.keys() != {"orientable", "nonorientable"}:
        raise ValueError("Expected orientable and nonorientable arrays")
    seen = set()
    for group in ("orientable", "nonorientable"):
        if not isinstance(groups[group], list):
            raise ValueError(f"{group} must be an array")
        for name in groups[group]:
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_.+(),-]*", name
            ):
                raise ValueError(f"Invalid census name: {name!r}")
            key = name.replace("(", "_").replace(")", "").replace(",", "_")
            if key.lower() in seen:
                raise ValueError(f"Duplicate manifold output: {name}")
            seen.add(key.lower())
            yield name, key, group


def export(name: str, key: str, group: str, out: Path) -> None:
    manifold = snappy.Manifold(name)
    orientable = bool(manifold.is_orientable())
    if orientable != (group == "orientable"):
        expected = "orientable" if orientable else "nonorientable"
        raise ValueError(f"Move {name} to {expected}")
    domain = manifold.dirichlet_domain()
    generators = []
    faces = []
    for matrix in domain.pairing_matrices():
        # Rust stores columns. The face towards g(origin) folds by
        # g^-1 = metric * transpose(g) * metric.
        g = [[float(matrix[i, j]) for i in range(4)] for j in range(4)]
        generators.append(g)
        t, x, y, z = g[0]
        faces.append(
            {
                "normal": dict(x=t - 1, y=x, z=y, w=z),
                "pairing": [
                    [a * b * g[i][j] for i, a in enumerate(METRIC)]
                    for j, b in enumerate(METRIC)
                ],
            }
        )
    asset = {
        "magic": "HUE_MFLD",
        "version": 1,
        "meta": {
            "id": key,
            "snappy_name": name,
            "volume": float(manifold.volume()),
            "orientable": orientable,
        },
        "generators": generators,
        "faces": faces,
    }
    path = out / f"{key}.hue_mfld.json"
    data = json.dumps(asset, allow_nan=False, indent=2)
    path.write_text(data + "\n", encoding="utf-8")
    print(f"{name} -> {path.name} ({len(faces)} faces)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument(
        "--out", type=Path, help="Output directory (default: beside the index)"
    )
    args = parser.parse_args()
    out = args.out or args.index.parent
    try:
        entries = list(catalog(args.index))
    except (OSError, ValueError) as error:
        parser.error(f"{args.index}: {error}")
    out.mkdir(parents=True, exist_ok=True)
    # A bad census entry must not replace the previous successful export.
    with TemporaryDirectory(dir=out) as temporary:
        staging = Path(temporary)
        for name, key, group in entries:
            try:
                export(name, key, group, staging)
            except Exception as error:
                parser.error(f"Failed to export {name}: {error}")
        for path in staging.iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    main()
