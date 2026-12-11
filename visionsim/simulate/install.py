import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    # This file should only execute from _within_ blender's runtime to install missing deps.
    # It is called via `install_dependencies` in `__init__.py``.

    # Imported here, not at module scope: importing this module from the host must not
    # pull bpy into the host process.
    try:
        import bpy  # type: ignore
    except ImportError:
        bpy = None

    if bpy is None:
        sys.exit()

    # Get script specific arguments
    try:
        index = sys.argv.index("--") + 1
    except ValueError:
        index = len(sys.argv)

    parser = argparse.ArgumentParser("Install dependencies into blender's runtime.")
    parser.add_argument("--version", type=str)
    parser.add_argument("--editable", action="store_true")
    parser.add_argument(
        "--torch-index-url",
        type=str,
        default=None,
        help="Optional PyTorch wheel index matching this machine's accelerator",
    )
    parser.add_argument("path", type=str, nargs="?")
    args, unknown = parser.parse_known_args(sys.argv[index:])

    if args.version:
        if args.editable or args.path:
            parser.error("If --version is set, neither path or --editable can be set.")
        module_spec = [f"visionsim=={args.version}"]
    elif args.editable:
        if not args.path:
            parser.error("If --editable is set, path must be set.")
        module_spec = ["--editable", args.path]
    elif args.path:
        module_spec = [args.path]
    else:
        parser.error("Either --version or path must be provided.")

    base_cmd = [Path(sys.executable).as_posix(), "-m"]

    print(f"Blender Python executable: {sys.executable}", flush=True)
    print(f"Blender Python path: {sys.path}", flush=True)

    # Older Windows Blender runtimes cannot initialize c10.dll from newer Torch wheels.
    torch_spec = "torch<2.9" if sys.platform == "win32" and bpy.app.version < (5, 0, 0) else "torch"
    torch_cmd = base_cmd + ["pip", "install", torch_spec]
    if args.torch_index_url:
        torch_cmd += ["--index-url", args.torch_index_url]
    # robust-laplacian 1.1.0 crashes on import inside Windows Blender.
    laplacian_spec = "robust_laplacian!=1.1.0" if sys.platform == "win32" else "robust_laplacian"

    # NOTE: the core visionsim install precedes the torch/scipy/robust_laplacian
    # step so that a torch/index hiccup can never block the base package setup
    # (scipy/robust_laplacian are not on the PyTorch index, so they go via PyPI).
    commands = [
        base_cmd + ["ensurepip"],
        base_cmd + ["pip", "install", "-U", "pip"],
        base_cmd + ["pip", "install", "rpyc", "peewee", "typing-extensions"],
        base_cmd
        + ["pip", "install", "--no-warn-script-location", "--force-reinstall", "--no-dependencies", "--verbose"]
        + module_spec,
        torch_cmd,
        base_cmd + ["pip", "install", "scipy", laplacian_spec],
    ]

    try:
        print("Attempting to auto install dependencies into blender's runtime...", flush=True)
        for cmd in commands:
            print(f"Running: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, stdout=sys.stdout, stderr=subprocess.STDOUT, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"\nInstallation failed with error: {e}", flush=True)
        print(
            "\nSome dependencies are needed to run this script. To install it so that "
            "it is accessible from blender, you need to pip install it "
            "into blender's python interpreter like so:\n"
        )
        for cmd in commands:
            print("$", " ".join(cmd))
        raise
