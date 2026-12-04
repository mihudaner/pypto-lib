# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build a Linux aarch64 wheel from a compiled A5 C2A full program."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WHEEL_DIR = Path(__file__).resolve().parent
SOURCE = WHEEL_DIR.parent


def build_wheel(artifact, dist):
    dist = dist.resolve()
    with tempfile.TemporaryDirectory(prefix="c2a-wheel-") as tmp:
        stage = Path(tmp)
        # Ship the same dispatcher and worker implementation the source-tree operator uses.
        core = stage / "c2a_full_attention"
        core.mkdir()
        for name in ("__init__.py", "c2a_torch_runtime.py", "c2a_wvo_weights.py"):
            shutil.copy2(SOURCE / name, core / name)
        data = core / "a5"
        data.mkdir()
        shutil.copy2(WHEEL_DIR / "pyproject.toml", stage)
        for name in ("c2a_callable.bin", "c2a_abi.json"):
            shutil.copy2(artifact / name, data / name)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-index",
                "--config-settings=--build-option=--plat-name=linux_aarch64", "--wheel-dir", str(dist), ".",
            ],
            check=True,
            cwd=stage,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path, help="output of c2a_torch_program")
    parser.add_argument("--dist", type=Path, default=WHEEL_DIR / "dist", help="wheel output directory")
    args = parser.parse_args()
    build_wheel(args.artifact, args.dist)
