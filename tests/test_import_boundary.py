from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_host_imports_do_not_load_bpy(tmp_path):
    """Importing the host API must not pull bpy into the process.

    Blender's GPL is kept in the spawned server process; importing bpy here would link
    it into the host and remove the commercial-license option.
    """
    (tmp_path / "bpy.py").write_text("raise AssertionError('host code imported bpy')\n")

    code = (
        "import sys\n"
        "import visionsim.simulate\n"
        "import visionsim.simulate.blender\n"
        "import visionsim.simulate.service\n"
        "import visionsim.dataset.models\n"
        "assert 'bpy' not in sys.modules, 'bpy was imported by the host'\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(tmp_path), str(REPO_ROOT), env.get("PYTHONPATH", "")) if part
    )

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
