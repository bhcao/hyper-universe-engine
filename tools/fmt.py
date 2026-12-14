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

"""Format owned sources. Pass --check to leave files unchanged."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
check = parser.parse_args().check


def run(*args):
    subprocess.run([shutil.which(args[0]) or args[0], *args[1:]], check=True)


run("cargo", "fmt", "--all", *(["--", "--check"] if check else []))
run(
    "taplo",
    "fmt",
    *(["--check"] if check else []),
    "Cargo.toml",
    "crates/*/Cargo.toml",
    "examples/*/Cargo.toml",
)
run("ruff", "format", *(["--check"] if check else []), "tools")
run("wgslfmt", *(["--check"] if check else []), "crates/hue_render/src")
