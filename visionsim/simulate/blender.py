from __future__ import annotations

import argparse
import collections
import functools
import importlib
import importlib.util
import inspect
import itertools
import json
import logging
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, closing, contextmanager, nullcontext
from multiprocessing import Process
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from visionsim.simulate.config import ThermalConfig
from visionsim.types import FILE, RENDER_ENGINES

# Import only when type checking as to not introduce
# dependency for blender. Block module typechecking.
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Iterator
    from types import TracebackType

    import multiprocess  # type: ignore
    import multiprocess.pool  # type: ignore
    import numpy.typing as npt
    from typing_extensions import Self

    from visionsim.types import COLOR_MODES, EXR_CODECS, FILE_FORMATS, UpdateFn


# These are blender specific modules which aren't easily installed but
# are loaded in when this script is ran from blender. Only load them when bpy is
# already imported: the host must never trigger the import, even when bpy is installed.
if "bpy" in sys.modules:
    try:
        # bpy first: it puts Blender's bundled modules (addon_utils, mathutils,
        # bpy_extras) on sys.path.
        import bpy  # type: ignore  # noqa: I001
        import addon_utils  # type: ignore
        import mathutils  # type: ignore
        from bpy_extras import anim_utils  # type: ignore
    except ImportError:
        addon_utils = None
        bpy = None
        mathutils = None
        anim_utils = None
else:
    addon_utils = None
    bpy = None
    mathutils = None
    anim_utils = None

# These are also only needed when ran from blender, but they are separated
# out as we use `bpy is None` as a quick check to see if within blender and
# these might fail independently.
if bpy is not None:
    try:
        from visionsim.simulate.compat import file_output_node, pass_socket, resolve_engine
        from visionsim.simulate.nodes import (  # type: ignore
            colorize_indices_node_group,
            flow_preview_node_group,
            normal_preview_node_group,
            point_preview_node_group,
            vec2rgba_node_group,
        )
    except ImportError as e:
        raise RuntimeError("Blender dependencies are missing, please run the post install script.") from e

# Nice to haves, but not always required
try:
    from rich.logging import RichHandler

    handlers: Iterable[logging.Handler] | None = [RichHandler(level="NOTSET")]
except ImportError:
    handlers = None

import numpy as np
import rpyc  # type: ignore
import rpyc.utils.registry  # type: ignore
import rpyc.utils.server  # type: ignore

from visionsim.camera import (
    _fisheye_sensor_dimensions,
    _fit_opencv_fisheye,
    _fit_opencv_fisheye_from_mapping,
    perspective_intrinsics,
)
from visionsim.simulate.schema import _MODELS, _Camera, _Data, _Frame, _sqlite_database

# Enable server-side logging
logging.basicConfig(level=logging.WARNING, format="%(message)s", datefmt="[%X]", handlers=handlers)
server_log: logging.Logger = logging.getLogger(__name__)
server_log.setLevel(logging.INFO)

EXPOSED_PREFIX: str = "exposed_"
REGISTRY: tuple[Process, rpyc.utils.registry.UDPRegistryClient] | None = None
_REGISTRY_REUSE_LOGGED: bool = False
ITEMS_PER_SUBFOLDER: int = 1000
INDEX_PADDING: int = np.ceil(np.log10(ITEMS_PER_SUBFOLDER)).astype(int)


# Taken from blender/scripts/addons_core/node_wrangler/operators/save_viewer_image.py
FORMATS: dict[str, str] = {
    "BMP": ".bmp",
    "IRIS": ".rgb",
    "PNG": ".png",
    "JPEG": ".jpeg",
    "JPEG2000": ".jp2",
    "TARGA": ".tga",
    "CINEON": ".cin",
    "DPX": ".dpx",
    "OPEN_EXR": ".exr",
    "HDR": ".hdr",
    "TIFF": ".tif",
    "WEBP": ".webp",
}
COLOR_MODE_CHANNELS = {"BW": 1, "RGB": 3, "RGBA": 4}


def require_connected_client(
    func: Callable[..., Any],
) -> Callable[..., Any]:
    """Decorator which ensures a client is connected.

    Args:
        func (Callable[..., Any]): Function to decorate

    Raises:
        RuntimeError: raised if client is not connected.

    Returns:
        Callable[..., Any]: Decorated function.
    """

    @functools.wraps(func)
    def _decorator(self: BlenderClient, *args: Any, **kwargs: Any) -> Any:
        if self.conn is None:
            raise RuntimeError(
                f"'BlenderClient' must be connected to a server instance before calling '{func.__name__}'"
            )
        return func(self, *args, **kwargs)

    return _decorator


def require_connected_clients(
    func: Callable[..., Any],
) -> Callable[..., Any]:
    """Decorator which ensures all clients are connected.

    Args:
        func (Callable[..., Any]): Function to decorate

    Raises:
        RuntimeError: if at least one client is not connected.

    Returns:
        Callable[..., Any]: Decorated function.
    """

    @functools.wraps(func)
    def _decorator(self: BlenderClients, *args: Any, **kwargs: Any) -> Any:
        if any(c.conn is None for c in self):
            raise RuntimeError(
                f"All client instances in 'BlenderClients' must be connected before calling '{func.__name__}'"
            )
        return func(self, *args, **kwargs)

    return _decorator


def require_initialized_service(
    func: Callable[..., Any],
) -> Callable[..., Any]:
    """Decorator which ensures the render service was initialized.

    Args:
        func (Callable[..., Any]): Function to decorate

    Raises:
        RuntimeError: raised if :meth:`client.initialize <BlenderService.exposed_initialize>` has not been previously called.

    Returns:
        Callable[..., Any]: Decorated function.
    """

    @functools.wraps(func)
    def _decorator(self: BlenderService, *args: Any, **kwargs: Any) -> Any:
        if not self._initialized:
            raise RuntimeError(f"'BlenderService' must be initialized before calling '{func.__name__}'")
        return func(self, *args, **kwargs)

    return _decorator


def validate_camera_moved(
    func: Callable[..., Any],
) -> Callable[..., Any]:
    """Decorator which emits a warning if the camera was not moved.

    Args:
        func (Callable[..., Any]): Function to decorate

    Returns:
        Callable[..., Any]: Decorated function.
    """

    @functools.wraps(func)
    def _decorator(self: BlenderService, *args: Any, **kwargs: Any) -> Any:
        prev_matrix = np.array(self.camera.matrix_world.copy())
        retval = func(self, *args, **kwargs)
        post_matrix = np.array(self.camera.matrix_world.copy())

        if np.allclose(prev_matrix, post_matrix):
            self.log.warning("Camera has not moved as intended, perhaps it is still bound by parent or animation?")
        return retval

    return _decorator


class BlenderServer(rpyc.utils.server.Server):
    """Expose a :class:`BlenderService` to the outside world via RPCs.

    Example:
        Once created, it can be started, which will block and await for an external connection from a :class:`BlenderClient`:

        .. code-block:: python

            server = BlenderServer()
            server.start()

        However, this needs to be called within blender's runtime. Instead one can use :meth:`BlenderServer.spawn`
        to spawn one or more blender instances, each with their own server.

    """

    def __init__(
        self,
        hostname: bytes | str | None = None,
        port: bytes | str | int | None = 0,
        service: type[BlenderService] | None = None,
        extra_config: dict | None = None,
        **kwargs,
    ) -> None:
        """Initialize a :class:`BlenderServer` instance

        Args:
            hostname (bytes | str | None, optional): the host to bind to. By default, the 'wildcard address' is used
                to listen on all interfaces. If not properly secured, the server can receive traffic from
                unintended or even malicious sources. Defaults to None (wildcard).
            port (bytes | str | int | None, optional): the TCP port to bind to. Defaults to 0 (bind to a random open port).
            service (type[BlenderService], optional): the service to expose, must be a :class:`BlenderService` subclass. Defaults to :class:`BlenderService`.
            extra_config (dict, optional): the configuration dictionary that is passed to the RPyC connection.
                Defaults to ``{"allow_all_attrs": True, "allow_setattr": True}``.
            **kwargs: Additional keyword arguments which are passed to the
                `rpyc.utils.server.Server <https://rpyc.readthedocs.io/en/latest/api/utils_server.html#rpyc.utils.server.Server>`_ constructor.

        Raises:
            RuntimeError: a :class:`BlenderServer` needs to be instantiated from within a blender instance.
            ValueError: the exposed service must be :class:`BlenderService` or subclass.
        """
        if bpy is None:
            raise RuntimeError(f"{type(self).__name__} needs to be instantiated from within blender's python runtime.")
        if service and not issubclass(service, BlenderService):
            raise ValueError("Parameter 'service' must be 'BlenderService' or subclass.")

        super().__init__(
            service or BlenderService,
            hostname=hostname,
            port=port,
            protocol_config=rpyc.core.protocol.DEFAULT_CONFIG | (extra_config or {"allow_all_attrs": True}),
            auto_register=True,
            **kwargs,
        )
        server_log.info(f"Started listening on {self.host}:{self.port}")

    @contextmanager
    @staticmethod
    def spawn(
        jobs: int = 1,
        timeout: float = 0.0,
        log: str | os.PathLike | FILE | tuple[FILE, FILE] = subprocess.DEVNULL,
        autoexec: bool = False,
        executable: str | os.PathLike | None = None,
        service: str | None = None,
        background: bool = True,
        factory_startup: bool = False,
        env: dict[str, str] | None = None,
    ) -> Generator[tuple[list[subprocess.Popen], list[tuple[str, int]]]]:
        """Spawn one or more blender instances and start a :class:`BlenderServer` in each.

        This is roughly equivalent to calling ``blender -b --python blender.py`` in many subprocesses,
        where ``blender.py`` initializes and ``start``\\s a server instance. Proper logging and termination of
        these processes is also taken care of.

        Note:
            The returned processes and connection settings are in the same order, so the ``i``-th
            process corresponds to the ``i``-th connection setting.

        Warning:
            If ``log`` is a file handle or descriptor, such as redirecting Blender logs to subprocess.STDOUT,
            the writing process might get overwhelmed which can cause silent errors, dropped logs and locked
            processes. It is thus not recommended for long render jobs to set ``log`` to anything but DEVNULL
            or a directory.

        Args:
            jobs (int, optional): number of jobs to spawn. Defaults to 1.
            timeout (float, optional): wait up to ``timeout`` seconds for each spawned server to accept
                connections on its reserved port before giving up. Zero (the default) skips the wait and
                yields immediately, even if a server is not yet ready to accept incoming connections; the
                client connecting to it is expected to retry.
            log (str | os.PathLike | FILE | tuple[FILE, FILE], optional): path to log directory, file handle,
                descriptor or tuple thereof. Stdout and stderr will be captured and saved if supplied.
                Defaults to subprocess.DEVNULL for both stdout/stderr.
            autoexec (bool, optional): if true, allow execution of any embedded python scripts within blender.
                For more, see blender's CLI documentation. Defaults to False.
            executable (str | os.PathLike | None, optional): path to Blender's executable. Defaults to looking
                for blender on $PATH, but is useful when targeting a specific blender install, or when it's installed
                via a package manager such as flatpak. Setting it to "flatpak run --die-with-parent org.blender.Blender"
                might be required when using flatpaks. Defaults to None (system PATH).
            service (str | None, optional): path of the :class:`BlenderService` subclass the spawned
                server should expose, either dotted (``module:ClassName``, imported inside blender) or a
                ``/path/to/service.py:ClassName`` file (executed as a script, so the file's package is
                never imported). Defaults to None (the base :class:`BlenderService`).
            background (bool, optional): if true, spawn blender in background mode (``-b``). This is faster
                and does not require a display, but has no OpenGL context, so viewport renders (playblasts)
                are unavailable. Set to false to keep a window/GL context open (requires a display).
                Defaults to True.
            factory_startup (bool, optional): if true, pass ``--factory-startup`` so the run ignores the
                machine's blender preferences and startup file. Defaults to False.
            env (dict[str, str] | None, optional): extra environment variables for the spawned blender,
                such as ``PYTHONPATH``. Merged over the parent's ``os.environ``, which is inherited by
                default. Defaults to None.

        Raises:
            TimeoutError: raise if unable to discover spawned servers in ``timeout`` seconds and kill any spawned processes.

        Yields:
            Generator[tuple[list[subprocess.Popen], list[tuple[str, int]]]]:  A tuple containing:
                - list[subprocess.Popen]: List of ``subprocess.Popen`` corresponding to all spawned servers.
                - list[tuple[str, int]]: List of connection setting for each server, where each element is a (hostname, port) tuple.
        """
        # Note import here as this is a dependency only on the client-side
        from ephemeral_port_reserve import reserve as port_reserve  # type: ignore

        @contextmanager
        def terminate_jobs(procs):
            try:
                yield
            except KeyboardInterrupt:
                server_log.warning("Shutting down gracefully...")
            finally:
                for p in procs:
                    # We need to send two CTRL+C events to blender to kill it, but not on windows
                    if platform.system() != "Windows":
                        p.send_signal(signal.SIGINT)
                        p.send_signal(signal.SIGINT)

                for p in procs:
                    # Ensure process is killed if CTRL+C failed. On windows this is a hard
                    # TerminateProcess, elsewhere it is SIGTERM.
                    p.terminate()

                # Blender can get stuck in a software/HANGDEAD event loop (eg: no working GL
                # context) where it ignores SIGINT/SIGTERM, leaving it orphaned and holding a
                # window open. Give them one shared grace period, then kill whatever survived.
                # Note: kill() maps to TerminateProcess on windows, where it is equivalent to
                # terminate(), so this escalation is a no-op there.
                time.sleep(0.5)
                for p in procs:
                    if p.poll() is None:
                        p.kill()

                # Reap so nothing is left as a zombie holding its window and fds open.
                for p in procs:
                    p.wait()

        procs, ports = [], []

        if isinstance(log, (str, os.PathLike)):
            log_dir_path = Path(log).expanduser().resolve()
            log_dir_path.mkdir(parents=True, exist_ok=True)
        else:
            log_dir_path = None

        with ExitStack() as stack:
            for i in range(jobs):
                port = port_reserve("localhost")
                autoexec_cmd = "--enable-autoexec" if autoexec else "--disable-autoexec"
                # Preserve executable paths; command strings also support launchers such as flatpak.
                if executable and Path(executable).is_file():
                    cmd = [os.fspath(executable)]
                else:
                    cmd = shlex.split(str(executable or "blender"))
                if background:
                    cmd.append("-b")
                if factory_startup:
                    cmd.append("--factory-startup")
                cmd += [autoexec_cmd, "--python-use-system-env", "--python", str(Path(__file__)), "--"]
                if service:
                    cmd += ["--service", service]
                cmd += ["--port", str(port)]

                if log_dir_path:
                    (log_dir_path / f"job{i:03}").mkdir(parents=True, exist_ok=True)
                    stdout = stack.enter_context(open(log_dir_path / f"job{i:03}" / "stdout.log", "w"))
                    stderr = stack.enter_context(open(log_dir_path / f"job{i:03}" / "stderr.log", "w"))
                else:
                    stdout, stderr = log if isinstance(log, tuple) else (log, subprocess.STDOUT)
                proc = subprocess.Popen(
                    cmd,
                    stdout=stdout,
                    stderr=stderr,
                    universal_newlines=True,
                    env={**os.environ, **env} if env else None,
                )
                procs.append(proc)
                ports.append(port)
            stack.enter_context(terminate_jobs(procs))

            if timeout > 0:
                # Readiness is the reserved listener accepting connections; the machine-wide registry
                # is not used, so another process owning its UDP port cannot break spawning.
                deadline = time.time() + timeout
                pending = list(ports)
                while pending:
                    for port in pending.copy():
                        try:
                            socket.create_connection(("localhost", port), timeout=0.1).close()
                        except OSError:
                            continue
                        pending.remove(port)
                    if pending:
                        if time.time() > deadline:
                            # Leaving the with-block terminates all procs and closes fds
                            raise TimeoutError("Unable to spawn server(s) in alloted time.")
                        time.sleep(0.05)

            yield (procs, [("localhost", port) for port in ports])

    @staticmethod
    def spawn_registry() -> tuple[Process | None, rpyc.utils.registry.UDPRegistryClient]:
        """Spawn a registry server and client to aid in server discovery, or return cached result.
        While this method can be called directly, it will be invoked automatically by :meth:`discover` and :meth:`spawn`.

        The registry is machine-wide, so a registry already running in another process is reused
        rather than treated as an error.

        Returns:
            tuple[Process | None, rpyc.utils.registry.UDPRegistryClient]: A tuple containing:
                - Process | None: process running the registry server, or None if another process owns it,
                - rpyc.utils.registry.UDPRegistryClient: global registry client

        Raises:
            RuntimeError: the registry port is held by a process that does not answer rpyc queries.
        """
        global REGISTRY, _REGISTRY_REUSE_LOGGED

        # Only a registry we own is cached; a shared one can exit without us noticing, so it is
        # checked on every call instead.
        if REGISTRY is not None and REGISTRY[0].is_alive():
            return REGISTRY

        port = rpyc.utils.registry.REGISTRY_PORT
        client = rpyc.utils.registry.UDPRegistryClient()
        if BlenderServer._registry_port_free():
            registry = Process(target=BlenderServer._launch_registry, daemon=True)
            registry.start()
            REGISTRY = (registry, client)
        elif BlenderServer._registry_responds():
            if not _REGISTRY_REUSE_LOGGED:
                server_log.info(f"Reusing the rpyc registry already listening on UDP port {port}")
                _REGISTRY_REUSE_LOGGED = True
            return (None, client)
        else:
            raise RuntimeError(
                f"UDP port {port} is held by a process that does not answer rpyc registry queries, "
                f"so server discovery cannot work. Find and stop it with `ss -ulpn | grep {port}`."
            )
        return REGISTRY

    @staticmethod
    def _registry_port_free() -> bool:
        """Check whether the rpyc registry port can be bound locally.

        The registry binds in a child process that cannot report a bind failure, so this check
        distinguishes a free port from one held by another process before spawning.
        """
        with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as sock:
            try:
                sock.bind(("0.0.0.0", rpyc.utils.registry.REGISTRY_PORT))
            except OSError:
                return False
        return True

    @staticmethod
    def _registry_responds() -> bool:
        """Check whether an rpyc registry answers a discovery query on the well-known UDP port."""
        try:
            # `discover` cannot tell an empty reply from a timeout. `list` replies None when the
            # registry has listing disabled, which is rpyc's and visionsim's default.
            # shortcut: a listing-enabled registry replies with a tuple and is treated as absent,
            # use a brine QUERY if reusing such a registry matters.
            return rpyc.utils.registry.UDPRegistryClient(timeout=1.0).list() is None
        except OSError:
            return False

    @staticmethod
    def _launch_registry():
        try:
            registry = rpyc.utils.registry.UDPRegistryServer()
            registry.start()
        except OSError:
            # Note: Address is likely already in use, meaning there's
            #   already a spawned registry in another thread/process which
            #   we should be able to use. No need to re-spawn one then.
            pass

    @staticmethod
    def discover() -> list[tuple[str, int]]:
        """Discover any :class:`BlenderServer`\\s that are already running and return their connection parameters.

        Note:
            A discoverable server might already be in use and can refuse connection attempts.

        Returns:
            list[tuple[str, int]]: List of connection setting for each server, where each element is a (hostname, port) tuple.
        """
        _, client = BlenderServer.spawn_registry()
        try:
            return list(cast(tuple, client.discover("BLENDER")))
        except (OSError, ValueError, EOFError) as e:
            server_log.warning(f"Failed to discover Blender servers: {e}")
            return []

    def _accept_method(self, sock: socket.socket) -> None:
        # Accept a single connection, and block here until it closes. Any other incoming
        # connections will stall, and run out the `sync_request_timeout` while attempting to connect.
        return self._authenticate_and_serve_client(sock)


class BlenderService(rpyc.Service):
    """Server-side API to interact with blender and render novel views.

    Most of the methods of a :class:`BlenderClient` instance are remote procedure calls to
    a connected blender service. These methods are prefixed by ``exposed_``.
    """

    # Note: This alias is used when discovering servers using the registry.
    #   By default the service name is extracted from the class name, so here
    #   it would be `blender` anyways, but we define an alias here to support
    #   subclasses which might be named differently and not discovered.
    ALIASES: tuple[str] = ("BLENDER",)

    def __init__(self) -> None:
        """Initialize render service.

        Raises:
            RuntimeError: raised if not within blender's runtime.
        """
        if bpy is None:
            raise RuntimeError(f"{type(self).__name__} needs to be instantiated from within blender's python runtime.")
        self._conn: rpyc.Connection | None = None
        self.log: logging.Logger = server_log
        self._initialized: bool = False
        self._keyframe_scale: float = 1.0
        self._warned_no_outputs: bool = False
        self._pano_conversion_warned: bool = False
        self._outputs: dict[str, Any] = {}
        self._camera: bpy.types.Camera | None = None
        self._expected_camera_type: tuple[str, str | None] | None = None
        self._thermal_radiance: dict[str, Any] | None = None
        self._thermal_assignment: Any | None = None
        self._loaded_persistent_data: bool | None = None
        self._persistent_data_before_thermal: bool | None = None
        # TEXEL render domain: the AtlasPlan from the most recent exposed_prepare_thermal
        # call (None in VERTEX mode, or if TEXEL mode found nothing atlas-eligible).
        self._thermal_atlas_plan: Any | None = None
        # (tmin, tmax) preview colormap span from the most recent exposed_prepare_thermal
        # call, read back by the separate exposed_include_thermal call; None until then.
        self._thermal_temp_range: tuple[float, float] | None = None
        self._thermal_transient: dict | None = None
        self._thermal_cache_root: Path | None = None

    def _clear_cached_properties(self) -> None:
        # Based on: https://stackoverflow.com/a/71579485
        for name in dir(type(self)):
            if isinstance(getattr(type(self), name), functools.cached_property):
                vars(self).pop(name, None)  # type: ignore

    def on_connect(self, conn: rpyc.Connection) -> None:
        """Called when the connection is established

        Args:
            conn (rpyc.Connection): Connection object
        """
        # Log to server as logging is likely not setup yet.
        server_log.info("Successfully connected to BlenderClient instance.")
        self._conn = conn

    def on_disconnect(self, conn: rpyc.Connection) -> None:
        """Called when the connection has already terminated. Resets blender runtime.
        (must not perform any IO on the connection)

        Args:
            conn (rpyc.Connection): Connection object
        """
        server_log.info("Successfully disconnected from BlenderClient instance.")
        self._conn = None
        self.reset()

    def reset(self) -> None:
        """Cleans up and resets blender runtime.

        De-initialize service by restoring blender to it's startup state,
        ensuring any cached attributes are cleaned (otherwise objects will be stale),
        and resetting any instance variables that were previously initialized.
        """
        bpy.ops.wm.read_factory_settings()
        self._clear_cached_properties()
        self._initialized = False
        self._keyframe_scale = 1.0
        self._warned_no_outputs = False
        self._pano_conversion_warned = False
        self._outputs = {}
        self._camera = None
        self._expected_camera_type = None
        self._thermal_radiance = None
        self._thermal_assignment = None
        self._loaded_persistent_data = None
        self._persistent_data_before_thermal = None
        self._thermal_atlas_plan = None
        self._thermal_temp_range = None
        self._thermal_transient = None
        self._thermal_cache_root = None

    def register_output_type(
        self,
        subpath: str,
        node: bpy.types.CompositorNodeOutputFile,
        slot: bpy.types.NodeOutputFileSlotFile | bpy.types.NodeCompositorFileOutputItem,
        **camera_defaults,
    ) -> None:
        """Register a new output datatype. If this is not called by an ``include_`` method, the
        metadata for that datatype will not be saved to the database and the path to which the data
        is saved will not be updated at every render.

        Warning:
            You must pass in the slot instance that was returned when a new ``file_output_item``
            was created and not simply one of the `node.file_output_items <https://docs.blender.org/api/
            current/bpy.types.CompositorNodeOutputFile.html#bpy.types.CompositorNodeOutputFile.file_output_items>`_
            as these are readonly!

        Args:
            subpath (str): Path suffix, from root data directory, of the new datatype (eg: "previews/depths")
            node (bpy.types.CompositorNodeOutputFile): Output file node responsible for saving
            slot (bpy.types.NodeOutputFileSlotFile | bpy.types.NodeCompositorFileOutputItem): Slot of node which
                will save the output data.
            **camera_defaults: Any addition camera information that will be added by default. Commonly,
                the number of output channels is passed in (eg: c=4 for RGBA).

        Raises:
            RuntimeError: raised if output type has already been registered.
        """
        if subpath in self._outputs:
            raise RuntimeError(f"Cannot register '{subpath}', as it was already registered!")

        if (db_path := self.root_path / subpath / "transforms.db").exists():
            self.log.info(f"Database at {db_path} already exists, overwriting...")
            db_path.unlink()

        db = _sqlite_database(db_path)
        self._outputs[subpath] = (node, slot, db, camera_defaults)

    def _include_output(
        self,
        subpath: str,
        source_socket: bpy.types.NodeSocket,
        label: str | None = None,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: int = 32,
        preview: bool = False,
        preview_view_transform: str | None = None,
        c: int | None = None,
        denoise: bool = False,
    ) -> None:
        """Helper function to create a file output node, link it, and register the output type.

        Args:
            subpath (str): Subpath to save output in.
            source_socket (bpy.types.NodeSocket): Socket to link to output node.
            label (str, optional): Label for output node. Defaults to None.
            file_format (str, optional): Format to save output as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Color mode to save output as. Defaults to "RGB".
            exr_codec (str, optional): EXR codec to use. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth to use. Defaults to 32.
            preview (bool, optional): If true, output node will be configured for preview. Defaults to False.
            preview_view_transform (str, optional): When set on a preview output, overrides the preview
                default "Raw" view transform (e.g. "Standard" to sRGB-encode a colormapped image).
                Ignored for non-preview outputs. Defaults to None (leave the preview default "Raw").
            c (int, optional): Number of channels for registration. Defaults to None (inferred from color_mode).
            denoise (bool, optional): If true, insert a denoise compositor node before the file output.
                This enables the Cycles denoising data view layer passes (albedo and normal) and connects
                them to the denoise node for higher-quality denoising. Only available for Cycles render engine.
                Defaults to False.
        """
        node, (socket,), (slot,) = file_output_node(
            self.tree,
            self.root_path / subpath / "0000",
            label=label or f"{subpath.replace('/', ' ').title()} Output",
            preview=preview,
            color_mode=color_mode,
        )

        if not preview:
            node.format.color_management = "OVERRIDE"
            node.format.linear_colorspace_settings.name = "Non-Color"
            node.format.file_format = file_format
            node.format.color_mode = color_mode
            node.format.exr_codec = exr_codec
            # Radiance HDR is 32-bit float only; the config default of 8 is meant for PNGs.
            node.format.color_depth = "32" if file_format.upper() == "HDR" else str(bit_depth)
            slot.name = str(Path(slot.name).with_suffix(FORMATS[file_format.upper()]))

        if denoise and self.scene.render.engine.upper() == "CYCLES":
            # Enable denoising data passes on the view layer so Cycles emits
            # "Denoising Albedo" and "Denoising Normal" outputs from the
            # render layers node. These guide the denoiser and produce
            # significantly cleaner results than denoising the image alone.
            self.view_layer.cycles.denoising_store_passes = True
            denoise_node = self.tree.nodes.new("CompositorNodeDenoise")
            self.tree.links.new(source_socket, denoise_node.inputs["Image"])
            self.tree.links.new(
                self.render_layers.outputs["Denoising Albedo"],
                denoise_node.inputs["Albedo"],
            )
            self.tree.links.new(
                self.render_layers.outputs["Denoising Normal"],
                denoise_node.inputs["Normal"],
            )
            self.tree.links.new(denoise_node.outputs["Image"], socket)
        elif denoise and self.scene.render.engine.upper() != "CYCLES":
            self.log.warning("Cannot produce denoised output when not using CYCLES.")
            self.tree.links.new(source_socket, socket)
        else:
            self.tree.links.new(source_socket, socket)

        if preview and preview_view_transform is not None:
            # file_output_node(preview=True) forces "Raw"; override it (e.g. to
            # "Standard") when the compositor output must be display-encoded.
            node.format.view_settings.view_transform = preview_view_transform
            if preview_view_transform == "Standard":
                # Standard display encoding needs neutral grading; Raw preview
                # defaults include gamma=0, which is invalid for OpenColorIO.
                node.format.view_settings.gamma = 1.0
                node.format.view_settings.exposure = 0.0

        if c is None:
            c = COLOR_MODE_CHANNELS.get(color_mode.upper())

        self.register_output_type(subpath, node, slot, c=c)

    def _save_metadata(
        self,
        paths: dict[str, Path],
        camera_info: dict[str, str | float | int],
        transform_matrix: list[float],
        index: int,
    ) -> None:
        """Post-render callback responsible for saving frame metadata to each database.

        Args:
            paths (dict[str, Path]): A dictionary mapping the data type's subpath to the recently rendered file.
                For example, ``{"frames": "0001/321.png", "depths": "0001/321.exr"}``.
            camera_info (dict[str, str  |  float  |  int]): Camera info at current index, as retrieved by ``BlenderService.camera_info``.
            transform_matrix (list[float]): Current camera extrinsic matrix.
            index (int): Current frame index.
        """
        if missing := set(self._outputs.keys()) - set(paths.keys()):
            self.log.warning(f"Metadata for outputs {missing} is missing!")

        for subpath, (_, _, db, defaults) in self._outputs.items():
            with db.connection_context(), db.atomic("IMMEDIATE"), db.bind_ctx(_MODELS):
                db.create_tables(_MODELS, safe=True)
                camera, _ = _Camera.get_or_create(**(defaults | camera_info))
                data = _Data.create(path=paths[subpath])
                _Frame.create(id=index, camera=camera, transform_matrix=transform_matrix, data=data)

    @property
    @require_initialized_service
    def scene(self) -> bpy.types.Scene:
        """Get current blender scene"""
        return bpy.context.scene

    @property
    @require_initialized_service
    def tree(self) -> bpy.types.CompositorNodeTree:
        """Get current scene's node tree"""
        if bpy.app.version >= (5, 0, 0):
            return self.scene.compositing_node_group
        else:
            return self.scene.node_tree

    @functools.cached_property
    @require_initialized_service
    def render_layers(self) -> bpy.types.CompositorNodeRLayers:
        """Get and cache render layers node, create one if needed."""
        for node in self.tree.nodes:
            if node.type == "R_LAYERS":
                return node
        return self.tree.nodes.new("CompositorNodeRLayers")

    @property
    @require_initialized_service
    def view_layer(self) -> bpy.types.ViewLayer:
        """Get current view layer"""
        if not bpy.context.view_layer:
            raise ValueError("Expected at least one view layer, cannot render without it. Please add one manually.")
        return bpy.context.view_layer

    @property
    @require_initialized_service
    def camera(self) -> bpy.types.Camera:
        """Get active camera, detect when it changes."""
        if self._camera is None:
            cameras = [ob for ob in self.scene.objects if ob.type == "CAMERA"]
            if not cameras:
                raise RuntimeError("No camera found, please add one manually.")

            if len(cameras) > 1 and self.scene.camera:
                current_active = self.scene.camera
            else:
                current_active = cameras[0]

            if len(cameras) > 1:
                if self.scene.camera:
                    self.log.warning(f"Multiple cameras found. Using active camera named: '{self.scene.camera.name}'.")
                else:
                    self.log.warning(f"No active camera was found. Using camera named: '{cameras[0].name}'.")
            self._camera = current_active
        elif self._camera != self.scene.camera:
            self.log.warning(
                f"Active camera changed from '{self._camera.name}' to '{self.scene.camera.name}' "
                f"at frame {self.scene.frame_current}."
            )
            self._camera = self.scene.camera

        return self._camera

    @require_initialized_service
    def get_parents(self, obj: bpy.types.Object) -> list[bpy.types.Object]:
        """Recursively retrieves parent objects of a given object in Blender

        Args:
            obj: Object to find parent of.

        Returns:
            list[bpy.types.Object]: Parent objects of obj.
        """
        if getattr(obj, "parent", None):
            return [obj.parent] + self.get_parents(obj.parent)
        return []

    def exposed_with_logger(self, log: logging.Logger) -> None:
        """Use supplied logger, if logger is initialized in client, messages will log to the client.

        Args:
            log (logging.Logger): Logger to use for messages
        """
        self.log = log

    def exposed_initialize(self, blend_file: str | os.PathLike, root_path: str | os.PathLike, **kwargs) -> None:
        """Initialize BlenderService and load blendfile.

        Args:
            blend_file (str | os.PathLike): path of scene file to load.
            root_path (str | os.PathLike): path at which to save rendered results.
            **kwargs: Additional keyword arguments to be passed to
                `bpy.ops.wm.open_mainfile <https://docs.blender.org/api/current/bpy.ops.wm.html#bpy.ops.wm.open_mainfile>`_.
        """
        # TODO: This should perhaps be `exposed_load_file`, and the root_path logic should be moved
        #   to another method which would facilitate writing to local disk/sending renders over the wire.
        if self._initialized:
            self.reset()

        # Load blendfile
        self.root_path: Path = Path(str(root_path)).resolve()
        self.blend_file: Path = Path(str(blend_file)).resolve()
        bpy.ops.wm.open_mainfile(filepath=str(blend_file), **kwargs)
        self.log.info(f"Successfully loaded {blend_file}")

        # Register the heatsim per-object thermal material properties so that
        # ``obj.heat_sim_material`` and ``obj.heat_simulation_enabled`` are available
        # on any loaded blend. Guarded so repeated initializations don't re-register.
        from visionsim.simulate.heatsim import register as heatsim_register

        if not hasattr(bpy.types.Object, "heat_sim_material"):
            heatsim_register()

        # Init various variables to track state
        self._use_animation: bool = True
        self._initialized = True
        self._loaded_persistent_data = bool(self.scene.render.use_persistent_data)

        # Ensure we are using the compositor, and node tree.
        if bpy.app.version >= (5, 0, 0):
            bpy.ops.node.new_compositing_node_group(name="Compositor Nodes")
            self.scene.compositing_node_group = bpy.data.node_groups["Compositor Nodes"]
        else:
            self.scene.use_nodes = True
        self.scene.render.use_compositing = True

        # Set default render settings
        self.scene.render.use_persistent_data = True

        # Warn if extra file output pipelines are found
        for n in getattr(self.tree, "nodes", []):
            if isinstance(n, bpy.types.CompositorNodeOutputFile) and not n.mute:
                self.log.warning(f"Found unexpected output node {n}")

        # Catalogue any animations that are already disabled, otherwise
        self._disabled_fcurves: set[bpy.types.Action] = {fcurve for fcurve in self.exposed_iter_fcurves() if fcurve.mute}

        if any(obj.type == "CAMERA" for obj in self.scene.objects):
            self._expected_camera_type = self._camera_type_signature()

    @require_initialized_service
    def exposed_iter_fcurves(self, actions: list[bpy.types.Action] | None = None) -> Iterator[bpy.types.FCurve]:
        """Yield fcurves of all actions.

        Args:
            actions (list[bpy.types.Action] | None, optional): Only yield fcurves from these actions if specified,
                otherwise use all actions. Defaults to None.

        Yields:
            Iterator[bpy.types.FCurve]: an fcurve object from the scene or action
        """
        for _, fcurve in self._iter_fcurves_by_owner(actions):
            yield fcurve

    def _iter_fcurves_by_owner(
        self, actions: list[bpy.types.Action] | None = None
    ) -> Iterator[tuple[Any, bpy.types.FCurve]]:
        """Yield ``(owner, fcurve)`` pairs where owner identifies the animated data-block.

        This abstracts the fcurve API which changed to using channelbags in v4.4, see
        `release notes here <https://developer.blender.org/docs/release_notes/4.4/upgrading/slotted_actions/>`_.
        Since then an action can drive several data-blocks, one per slot, so the slot is the owner;
        before that an action owns exactly one data-block.

        Args:
            actions (list[bpy.types.Action] | None, optional): Only yield fcurves from these actions if specified,
                otherwise use all actions. Defaults to None.

        Yields:
            Iterator[tuple[Any, bpy.types.FCurve]]: an owner and one of the fcurves it owns.
        """
        for action in actions or bpy.data.actions:
            if bpy.app.version >= (4, 4, 0):
                for slot in action.slots:
                    channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)

                    for fcurve in channelbag.fcurves or []:
                        yield slot, fcurve
            else:
                for fcurve in action.fcurves or []:
                    yield action, fcurve

    @require_initialized_service
    def exposed_get_original_fps(self) -> float:
        """Get effective framerate (fps/fps_base).

        Returns:
            float: Frame rate of scene.
        """
        # Note: Exposed properties are not supported by rpyc.
        return self.scene.render.fps / self.scene.render.fps_base

    @require_initialized_service
    def exposed_animation_range(self) -> range:
        """Get animation range of current scene as range(start, end+1, step).

        Returns:
            range: Range of frames in animation.
        """
        return range(self.scene.frame_start, self.scene.frame_end + 1, self.scene.frame_step)

    @require_initialized_service
    def exposed_animation_range_tuple(self) -> tuple[int, int, int]:
        """Get animation range of current scene as a tuple of (start, end, step).

        Returns:
            tuple[int, int, int]: Frame start, end, and step of animation.
        """
        return (self.scene.frame_start, self.scene.frame_end, self.scene.frame_step)  # type: ignore

    @require_initialized_service
    def exposed_include_composites(
        self,
        file_format: FILE_FORMATS | None = None,
        color_mode: COLOR_MODES | None = None,
        exr_codec: EXR_CODECS | None = None,
        bit_depth: Literal[8, 16, 32] | None = None,
    ) -> None:
        """Sets up Blender to include the outputs of any existing compositor nodes groups.

        Note: A default arguments of ``None`` means do not change setting inherited from the blendfile's ``Output`` settings.

        Args:
            file_format (str | None, optional): Format to save composited render as. Options vary depending on the version of Blender,
                with the following being broadly available: ('BMP', 'IRIS', 'PNG', 'JPEG', 'JPEG2000', 'TARGA', 'TARGA_RAW',
                'CINEON', 'DPX', 'OPEN_EXR', 'HDR', 'TIFF', 'WEBP'). Defaults to None.
            color_mode (str | None, optional): Typically one of ('BW', 'RGB', 'RGBA'). Defaults to None.
            exr_codec (str | None, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB'). Defaults to None.
            bit_depth (int | None, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32bits being common. Defaults to None.
        """

        def _compositor_not_used() -> bool:
            if bpy.app.version >= (5, 0, 0):
                # Stable 5.0+ API: the active group output node.
                outputs = [n for n in self.tree.nodes if getattr(n, "is_active_output", False)]
            else:
                # Legacy compositor output, removed in 5.0.
                outputs = [n for n in self.tree.nodes if n.bl_idname == "CompositorNodeComposite"]
            if not outputs or all(not i.links for node in outputs for i in node.inputs):
                return True

            nodes = collections.deque(outputs)
            while nodes:
                node = nodes.pop()

                for sock in node.inputs:
                    for link in sock.links:
                        if isinstance(link.from_node, bpy.types.NodeReroute):
                            nodes.appendleft(link.from_node)
                        elif isinstance(link.from_node, bpy.types.NodeGroupInput) or (
                            isinstance(link.from_node, bpy.types.CompositorNodeRLayers)
                            and link.from_socket.name == "Image"
                        ):
                            return True
            return False

        if _compositor_not_used():
            self.log.warning(
                "No custom compositing workflow found, the 'composites' and 'frames' outputs might be identical!"
            )

        if file_format is not None:
            self.scene.render.image_settings.file_format = file_format.upper()
        if bit_depth is not None:
            # Radiance HDR is 32-bit float only; the config default of 8 is meant for PNGs.
            bit_depth = 32 if self.scene.render.image_settings.file_format == "HDR" else bit_depth
            self.scene.render.image_settings.color_depth = str(bit_depth)
        if color_mode is not None:
            self.scene.render.image_settings.color_mode = color_mode.upper()
        if exr_codec is not None:
            self.scene.render.image_settings.exr_codec = exr_codec

        # Note: The compositor output is saved by blender directly through
        #   it's output settings so no file output node is needed.
        self.register_output_type(
            "composites",
            object,
            object,
            c=COLOR_MODE_CHANNELS.get(self.scene.render.image_settings.color_mode.upper()),
        )

    @require_initialized_service
    def exposed_include_frames(
        self,
        file_format: FILE_FORMATS = "PNG",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 8,
    ) -> None:
        """Sets up Blender compositor to include ground truth rendered images, bypassing any existing compositor nodes.

        Note:
            For linear intensity renders, use the "OPEN_EXR" format with and 32 or 16 bits.

        Args:
            file_format (str, optional): Format to save ground truth render as. Options vary depending on the version of Blender,
                with the following being broadly available: ('BMP', 'IRIS', 'PNG', 'JPEG', 'JPEG2000', 'TARGA', 'TARGA_RAW',
                'CINEON', 'DPX', 'OPEN_EXR', 'HDR', 'TIFF', 'WEBP'). Defaults to "PNG".
            color_mode (str, optional): Typically one of ('BW', 'RGB', 'RGBA'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB'). Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 8 bits.

        Raises:
            ValueError: raised when file-format not understood.
        """
        if file_format.upper() not in FORMATS:
            raise RuntimeError(
                f"File format not understood, got `{file_format}` and expected one of `{', '.join(FORMATS)}`"
            )

        self._include_output(
            "frames",
            self.render_layers.outputs["Image"],
            label="Frame Output",
            file_format=file_format,
            color_mode=color_mode,
            exr_codec=exr_codec,
            bit_depth=bit_depth,
        )

    @require_initialized_service
    def exposed_include_depths(
        self,
        preview: bool = True,
        file_format: FILE_FORMATS = "OPEN_EXR",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include depth map for rendered images.

        Note:
            The preview colormap is re-normalized on a per-frame basis, to visually
            compare across frames, apply colorization after rendering using the CLI.

        Args:
            preview (bool, optional): If true, colorized depth maps, helpful for quick visualizations,
                will be generated alongside ground-truth depth maps. Defaults to True.
            file_format (str, optional): Format of depth maps, one of "OPEN_EXR" or "HDR". Defaults to "OPEN_EXR".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB'). Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 32 bits.

        Raises:
            ValueError: raised when file-format not understood.
        """
        # TODO: Add colormap option?
        self.view_layer.use_pass_z = True

        if file_format.upper() not in ("OPEN_EXR", "HDR"):
            raise ValueError(f"Expected one of OPEN_EXR/HDR for file_format, got {file_format}.")

        if preview:
            normalize = self.tree.nodes.new("CompositorNodeNormalize")
            self.tree.links.new(self.render_layers.outputs["Depth"], normalize.inputs[0])
            self._include_output(
                "previews/depths",
                normalize.outputs[0],
                label="Preview Depth Output",
                preview=True,
                color_mode="BW",
                c=1,
            )

        color_mode = "BW" if (file_format.upper() == "OPEN_EXR" and bpy.app.version >= (4, 3, 0)) else "RGB"
        self._include_output(
            "depths",
            self.render_layers.outputs["Depth"],
            label="Depth Output",
            file_format=file_format,
            color_mode=color_mode,
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            c=1,
        )

    @require_initialized_service
    def exposed_include_normals(
        self, preview: bool = True, exr_codec: EXR_CODECS = "DWAA", bit_depth: Literal[16, 32] = 32
    ) -> None:
        """Sets up Blender compositor to include normal map for rendered images.

        Args:
            preview (bool, optional): If true, colorized normal maps will also be generated with each vector
                component being remapped from [-1, 1] to [0-255] where XYZ coordinates are mapped channel-wise to RGB.
                Defaults to True.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Either 16 or 32 bits. Defaults to 32 bits.
        """
        self.view_layer.use_pass_normal = True

        # This node group transforms normals from the global coordinate frame
        # to the camera's, and also colors normals as RGB
        normal_group = self.tree.nodes.new("CompositorNodeGroup")
        normal_group.label = "Normal Preview"
        normal_group.node_tree = normal_preview_node_group()
        self.tree.links.new(self.render_layers.outputs["Normal"], normal_group.inputs[0])

        if preview:
            self._include_output(
                "previews/normals",
                normal_group.outputs["RGBA"],
                label="Normals Preview Output",
                preview=True,
                color_mode="RGB",
                c=3,
            )

        vec2rgba = self.tree.nodes.new("CompositorNodeGroup")
        vec2rgba.label = "Vector2RGBA"
        vec2rgba.node_tree = vec2rgba_node_group()

        self.tree.links.new(normal_group.outputs["Vector"], vec2rgba.inputs["Image"])
        self._include_output(
            "normals",
            vec2rgba.outputs["Image"],
            label="Normals Output",
            file_format="OPEN_EXR",
            color_mode="RGB",
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            c=3,
        )

    @require_initialized_service
    def exposed_include_flows(
        self,
        preview: bool = True,
        direction: Literal["forward", "backward", "both"] = "forward",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include optical flow for rendered images.

        Args:
            preview (bool, optional): If true, also save preview visualizations of flow. Defaults to True.
            direction (str, optional): One of 'forward', 'backward' or 'both'. Direction of flow to colorize
                for preview visualization. Only used when ``preview`` is true, otherwise both forward and backward
                flows are saved. Defaults to "forward".
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 32 bits.

        Note:
            The preview colormap is re-normalized on a per-frame basis, to visually
            compare across frames, apply colorization after rendering using the CLI.

        Raises:
            ValueError: raised when ``direction`` is not understood.
            RuntimeError: raised when motion blur is enabled as flow cannot be computed.
        """
        if direction.lower() not in ("forward", "backward", "both"):
            raise ValueError(f"Direction argument should be one of forward, backward or both, got {direction}.")
        if self.scene.render.use_motion_blur:
            raise RuntimeError("Cannot compute optical flow if motion blur is enabled.")

        self.view_layer.use_pass_vector = True

        if preview:
            # Separate forward and backward flows (with a separate color not vector node)
            split_flow = self.tree.nodes.new(type="CompositorNodeSeparateColor")
            split_flow.mode = "RGB"
            self.tree.links.new(self.render_layers.outputs["Vector"], split_flow.inputs["Image"])

            # Instantiate flow preview node group(s) and connect them
            if direction.lower() in ("forward", "both"):
                flow_group = self.tree.nodes.new("CompositorNodeGroup")
                flow_group.node_tree = flow_preview_node_group()
                flow_group.label = "Forward Flow Preview"

                self.tree.links.new(split_flow.outputs[0], flow_group.inputs["x"])
                self.tree.links.new(split_flow.outputs[1], flow_group.inputs["y"])
                self._include_output(
                    "previews/flows/forward",
                    flow_group.outputs["Image"],
                    label="Forward Flow Preview Output",
                    preview=True,
                    color_mode="RGB",
                    c=3,
                )
            if direction.lower() in ("backward", "both"):
                flow_group = self.tree.nodes.new("CompositorNodeGroup")
                flow_group.node_tree = flow_preview_node_group()
                flow_group.label = "Backward Flow Preview"

                self.tree.links.new(split_flow.outputs[2], flow_group.inputs["x"])
                self.tree.links.new(split_flow.outputs[3], flow_group.inputs["y"])
                self._include_output(
                    "previews/flows/backward",
                    flow_group.outputs["Image"],
                    label="Backward Flow Preview Output",
                    preview=True,
                    color_mode="RGB",
                    c=3,
                )

        # Save flows as EXRs, flows are a 4-vec of forward flows x/y then backwards flows x/y
        # before blender 4.3, saving a vector as an image saved only 3 channels even if `color_mode`
        # is set to RGBA. So we add a dummy vec2rgba node to trick blender into treating the
        # vector as an image with 4 channels. This dummy node just splits and recombines channels.
        vec2rgba = self.tree.nodes.new("CompositorNodeGroup")
        vec2rgba.label = "Vector2RGBA"
        vec2rgba.node_tree = vec2rgba_node_group()

        self.tree.links.new(self.render_layers.outputs["Vector"], vec2rgba.inputs["Image"])
        self._include_output(
            "flows",
            vec2rgba.outputs["Image"],
            label="Flow Output",
            file_format="OPEN_EXR",
            color_mode="RGBA",
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            c=4,
        )

    @require_initialized_service
    def _include_ids(
        self,
        id_type: Literal["segmentations", "materials"],
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
        shade: bool = False,
    ) -> None:
        """Shared logic for including segmentation or material ID maps."""
        # TODO: Enable assignment of custom IDs for certain objects via a dictionary.

        family, _ = resolve_engine(None, self.scene.render.engine)
        if family == "EEVEE":
            raise RuntimeError(f"EEVEE does not support object/material index passes; use Cycles for {id_type}.")
        if family != "CYCLES":
            self.log.warning(f"Cannot produce {id_type} map when not using CYCLES.")
            return

        if id_type == "segmentations":
            self.view_layer.use_pass_object_index = True
            pass_idx_name = pass_socket("Object Index")
            data = bpy.data.objects
            label = "Segmentation"
        elif id_type == "materials":
            self.view_layer.use_pass_material_index = True
            pass_idx_name = pass_socket("Material Index")
            data = bpy.data.materials
            label = "Material"
        else:
            raise ValueError(f"Unknown id_type: {id_type}")

        # Assign IDs to every object/material (background will be 0)
        indices = np.arange(len(data))

        if shuffle:
            np.random.default_rng(seed).shuffle(indices)

        for i, item in zip(indices, data):
            item.pass_index = i + 1

        # Record the assigned ID -> name table beside the raw pass so consumers of the
        # single-channel EXRs can decode which material/object each value identifies.
        ids_by_index = {int(item.pass_index): item.name for item in data}
        index_path = self.root_path / id_type / "indices.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps({str(i): ids_by_index[i] for i in sorted(ids_by_index)}, indent=2) + "\n")

        if preview:
            group = self.tree.nodes.new("CompositorNodeGroup")
            group.label = f"{label} Preview"
            group.node_tree = colorize_indices_node_group(shade=shade)
            group.node_tree.nodes["NormalizeIdx"].inputs["From Max"].default_value = len(data)

            self.tree.links.new(self.render_layers.outputs[pass_idx_name], group.inputs["Index"])

            if shade:
                self.view_layer.use_pass_normal = True
                self.tree.links.new(self.render_layers.outputs["Normal"], group.inputs["Normal"])

            self._include_output(
                f"previews/{id_type}",
                group.outputs["Image"],
                label=f"{label}s Preview Output",
                preview=True,
                color_mode="RGB",
                c=3,
            )

        color_mode = "RGB" if bpy.app.version < (4, 3, 0) else "BW"
        self._include_output(
            id_type,
            self.render_layers.outputs[pass_idx_name],
            label=f"{label}s Output",
            file_format="OPEN_EXR",
            color_mode=color_mode,
            exr_codec=exr_codec,
            bit_depth=bit_depth,
        )

    @require_initialized_service
    def exposed_include_segmentations(
        self,
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include segmentation maps for rendered images.

        The preview visualization simply assigns a color to each object ID by mapping the
        objects ID value to a hue using a HSV node with saturation=1 and value=1 (except
        for the background which will have a value of 0 to ensure it is black). The assigned
        ID -> object name table is written to ``indices.json`` beside the raw pass.

        Args:
            preview (bool, optional): If true, also save preview visualizations of segmentation. Defaults to True.
            shuffle (bool, optional): Shuffle preview colors, helps differentiate object instances. Defaults to True.
            seed (int, optional): Random seed used when shuffling colors. Defaults to 1234.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth.
                Either 16 or 32 bits. Defaults to 32 bits.

        Raises:
            RuntimeError: raised when not using CYCLES, as other renderers do not support a segmentation pass.
        """
        self._include_ids(
            "segmentations",
            preview=preview,
            shuffle=shuffle,
            seed=seed,
            exr_codec=exr_codec,
            bit_depth=bit_depth,
        )

    @require_initialized_service
    def exposed_include_materials(
        self,
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include material ID maps for rendered images.

        The preview visualization simply assigns a color to each material ID by mapping the
        materials ID value to a hue using a HSV node with saturation=1 and value=1 (except
        for the background which will have a value of 0 to ensure it is black). The assigned
        ID -> material name table is written to ``indices.json`` beside the raw pass.

        Args:
            preview (bool, optional): If true, also save preview visualizations of material IDs. Defaults to True.
            shuffle (bool, optional): Shuffle preview colors, helps differentiate material instances. Defaults to True.
            seed (int, optional): Random seed used when shuffling colors. Defaults to 1234.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: ('NONE', 'PXR24', 'ZIP', 'PIZ', 'RLE', 'ZIPS', 'DWAA', 'DWAB').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth.
                Either 16 or 32 bits. Defaults to 32 bits.

        Raises:
            RuntimeError: raised when not using CYCLES, as other renderers do not support a material ID pass.
        """
        self._include_ids(
            "materials",
            preview=preview,
            shuffle=shuffle,
            seed=seed,
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            shade=True,
        )

    @require_initialized_service
    def exposed_include_diffuse_pass(
        self,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 32,
        denoise: bool = True,
    ) -> None:
        """Sets up Blender compositor to include diffuse light passes for rendered images.

        For CYCLES, this includes: Diffuse Direct, Diffuse Indirect and Diffuse Color.
        For EEVEE, this includes: Diffuse Light and Diffuse Color.

        Note:
            When using CYCLES, these extra light passes might be very noisy, especially the indirect ones,
            as they rely on raytracing. To mitigate this, you can either increase the number of samples, or the threshold in the :meth:`cycles_settings <exposed_cycles_settings>`, or/and use the denoise option.

        Args:
            file_format (str, optional): Format to save diffuse passes as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Typically one of ('BW', 'RGB', 'RGBA'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Defaults to 32 bits.
            denoise (bool, optional): If true, apply Cycles denoising to the direct and indirect passes
                before saving. The colour pass is left undenoised as it is noise-free by nature.
                Has no effect when not using Cycles. Defaults to True.
        """
        family, _ = resolve_engine(None, self.scene.render.engine)
        if family == "CYCLES":
            # (pass_name, subpath, apply_denoise)
            passes = [
                (pass_socket("Diffuse Direct"), "diffuse/direct", denoise),
                (pass_socket("Diffuse Indirect"), "diffuse/indirect", denoise),
                (pass_socket("Diffuse Color"), "diffuse/color", False),
            ]
            self.view_layer.use_pass_diffuse_direct = True
            self.view_layer.use_pass_diffuse_indirect = True
            self.view_layer.use_pass_diffuse_color = True
        elif family == "EEVEE":
            passes = [
                (pass_socket("Diffuse Direct"), "diffuse/light", False),
                (pass_socket("Diffuse Color"), "diffuse/color", False),
            ]
            self.view_layer.use_pass_diffuse_direct = True
            self.view_layer.use_pass_diffuse_color = True
        else:
            self.log.warning(f"Diffuse passes are not supported for engine {self.scene.render.engine}")
            return

        for pass_name, subpath, apply_denoise in passes:
            self._include_output(
                subpath,
                self.render_layers.outputs[pass_name],
                label=f"{pass_name} Output",
                file_format=file_format,
                color_mode=color_mode,
                exr_codec=exr_codec,
                bit_depth=bit_depth,
                denoise=apply_denoise,
            )

    @require_initialized_service
    def exposed_include_specular_pass(
        self,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 32,
        denoise: bool = True,
    ) -> None:
        """Sets up Blender compositor to include specular light passes for rendered images.

        For CYCLES, this includes: Glossy Direct, Glossy Indirect and Glossy Color.
        For EEVEE, this includes: Specular Light and Specular Color.

        Note:
            When using CYCLES, these extra light passes might be very noisy, especially the indirect ones,
            as they rely on raytracing. To mitigate this, you can either increase the number of samples, or the threshold in the :meth:`cycles_settings <exposed_cycles_settings>`, or/and use the denoise option.

        Args:
            file_format (str, optional): Format to save specular passes as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Typically one of ('BW', 'RGB', 'RGBA'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Defaults to 32 bits.
            denoise (bool, optional): If true, apply Cycles denoising to the direct and indirect passes
                before saving. The colour pass is left undenoised as it is noise-free by nature.
                Has no effect when not using Cycles. Defaults to True.
        """
        family, _ = resolve_engine(None, self.scene.render.engine)
        if family == "CYCLES":
            # (pass_name, subpath, apply_denoise)
            passes = [
                (pass_socket("Glossy Direct"), "specular/direct", denoise),
                (pass_socket("Glossy Indirect"), "specular/indirect", denoise),
                (pass_socket("Glossy Color"), "specular/color", False),
            ]
            self.view_layer.use_pass_glossy_direct = True
            self.view_layer.use_pass_glossy_indirect = True
            self.view_layer.use_pass_glossy_color = True
        elif family == "EEVEE":
            passes = [
                (pass_socket("Glossy Direct"), "specular/light", False),
                (pass_socket("Glossy Color"), "specular/color", False),
            ]
            self.view_layer.use_pass_glossy_direct = True
            self.view_layer.use_pass_glossy_color = True
        else:
            self.log.warning(f"Specular passes are not supported for engine {self.scene.render.engine}")
            return

        for pass_name, subpath, apply_denoise in passes:
            self._include_output(
                subpath,
                self.render_layers.outputs[pass_name],
                label=f"{pass_name} Output",
                file_format=file_format,
                color_mode=color_mode,
                exr_codec=exr_codec,
                bit_depth=bit_depth,
                denoise=apply_denoise,
            )

    @require_initialized_service
    def exposed_include_points(
        self,
        preview: bool = True,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include a world-space point map for each frame.

        Note:
            The point map corresponds to world-space positions, like those used in VGGT [1]_,
            and not the camera-centric positions used in DUSt3R [2]_.

        Args:
            preview (bool, optional): If true, colorized point maps will also be generated, where colors are
                assigned based on the absolute fractional world coordinates. Defaults to True.
            exr_codec (str, optional): Codec used to compress exr file. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Either 16 or 32 bits. Defaults to 32 bits.

        .. [1] `VGGT: Visual Geometry Grounded Transformer <https://arxiv.org/abs/2503.11651>`_
        .. [2] `DUSt3R: Geometric 3D Vision Made Easy with Unconstrained Image Collections <https://arxiv.org/abs/2312.14132>`_
        """
        engine = self.scene.render.engine.upper()
        if (engine == "BLENDER_EEVEE" or engine == "BLENDER_EEVEE_NEXT") and bpy.app.version < (4, 2, 0):
            self.log.warning(f"Position pass is not supported for engine {engine} in Blender version {bpy.app.version}")
            return

        self.view_layer.use_pass_position = True

        if preview:
            group = self.tree.nodes.new("CompositorNodeGroup")
            group.node_tree = point_preview_node_group()

            self.tree.links.new(self.render_layers.outputs["Position"], group.inputs["Vector"])

            self._include_output(
                "previews/points",
                group.outputs[0],
                label="Preview Points Output",
                preview=True,
                color_mode="RGB",
                c=3,
            )

        vec2rgba = self.tree.nodes.new("CompositorNodeGroup")
        vec2rgba.label = "Vector2RGBA"
        vec2rgba.node_tree = vec2rgba_node_group()

        self.tree.links.new(self.render_layers.outputs["Position"], vec2rgba.inputs["Image"])
        self._include_output(
            "points",
            vec2rgba.outputs["Image"],
            label="Points Output",
            file_format="OPEN_EXR",
            color_mode="RGB",
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            c=3,
        )

    def _thermal_config(
        self,
        *,
        initial_temperature_K: float,
        thermal_diffusivity_mm2_s: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        emissivity: float,
        irradiance_scale: float,
        sim_time_s: float,
        timestep_s: float,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"],
        assignments: str | None = None,
    ) -> tuple[dict, dict, Path, Any]:
        """Resolve thermal material defaults, solver settings, cache root and sidecar."""

        defaults = {
            "initial_temperature_K": initial_temperature_K,
            "thermal_diffusivity_mm2_s": thermal_diffusivity_mm2_s,
            "density_kg_m3": density_kg_m3,
            "specific_heat_J_kgK": specific_heat_J_kgK,
            "emissivity": emissivity,
            "irradiance_scale": irradiance_scale,
        }
        solver_cfg = {
            "sim_time_s": sim_time_s,
            "timestep_s": timestep_s,
            "device": device,
            "bake_samples": bake_samples,
            "irradiance_texture_size": irradiance_texture_size,
        }
        scene_assignment = None
        if assignments is not None:
            from visionsim.simulate.heatsim import materials

            assignment_path = Path(str(assignments))
            scene_assignment = materials.load_assignments(assignment_path)
            server_log.info(
                "thermal: loaded %d material assignments from %s",
                len(scene_assignment.materials),
                assignment_path,
            )
        cache_root = self._thermal_cache_root or Path(str(self.blend_file) + ".heatsim")
        return defaults, solver_cfg, cache_root, scene_assignment

    def _thermal_solve(
        self,
        *,
        initial_temperature_K: float,
        thermal_diffusivity_mm2_s: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        emissivity: float,
        irradiance_scale: float,
        sim_time_s: float,
        timestep_s: float,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"],
        assignments: str | None = None,
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500_000,
        recompute: bool = False,
    ) -> tuple[dict, Any, Path]:
        """Build the requested sampling plan and solve a fixed scene snapshot."""
        from visionsim.simulate.heatsim import adapter, cache

        source_digest = cache.source_identity(bpy.data)
        if source_digest is None:
            server_log.info("thermal: source scene cannot be identified safely; baking and solving afresh")

        defaults, solver_cfg, cache_root, assignment = self._thermal_config(
            initial_temperature_K=initial_temperature_K,
            thermal_diffusivity_mm2_s=thermal_diffusivity_mm2_s,
            density_kg_m3=density_kg_m3,
            specific_heat_J_kgK=specific_heat_J_kgK,
            emissivity=emissivity,
            irradiance_scale=irradiance_scale,
            sim_time_s=sim_time_s,
            timestep_s=timestep_s,
            bake_samples=bake_samples,
            irradiance_texture_size=irradiance_texture_size,
            device=device,
            assignments=assignments,
        )
        self._thermal_assignment = assignment

        atlas_plan = None
        if render_domain in {"AUTO", "TEXEL"}:
            sim_objects = adapter.gather_meshes(self.scene)
            atlas_cfg = {
                "render_domain": render_domain,
                "atlas_texel_density": atlas_texel_density,
                "atlas_tile_min": atlas_tile_min,
                "atlas_tile_max": atlas_tile_max,
                "atlas_texel_soft_max": atlas_texel_soft_max,
            }
            atlas_plan = adapter.build_atlas_plan(self.scene, sim_objects, atlas_cfg)

        try:
            with adapter.use_atlas_geometry(self.scene, atlas_plan):
                history = adapter.solve_scene(
                    self.scene,
                    defaults=defaults,
                    solver_cfg=solver_cfg,
                    cache_root=cache_root,
                    assignment=assignment,
                    atlas_plan=atlas_plan,
                    source_digest=source_digest,
                    recompute=recompute,
                )
        except Exception:
            if atlas_plan is not None:
                from visionsim.simulate.heatsim.geometry import release_meshes

                release_meshes(atlas_plan.meshes)
            raise
        return history, atlas_plan, cache_root

    @staticmethod
    def _thermal_atlas_reader_is_managed(material: Any, node: Any) -> bool:
        """Allow replacement only for thermal readers, never ordinary RGB paths."""
        from visionsim.simulate.heatsim.thermal_shader import _gray_body_material_name

        scale = material.get("heatsim_thermal_radiance_scale")
        if (
            isinstance(scale, (int, float))
            and material.name
            == _gray_body_material_name(
                scale,
                material.get("heatsim_thermal_specular_fraction", 0.0),
                material.get("heatsim_thermal_roughness", 0.5),
            )
            and "heatsim_thermal_default_emissivity" in material
        ):
            return True
        visited = set()
        pending = [node]
        temperature_aov = False
        while pending:
            current = pending.pop()
            if current.as_pointer() in visited:
                continue
            visited.add(current.as_pointer())
            for output in current.outputs:
                for link in output.links:
                    target = link.to_node
                    if target.type == "OUTPUT_MATERIAL":
                        return False
                    if target.type == "OUTPUT_AOV":
                        temperature_aov |= (
                            getattr(target, "aov_name", None) == "temperature" or target.name == "temperature"
                        )
                    else:
                        pending.append(target)
        return temperature_aov

    def _thermal_load_pack_atlas_image(self, atlas_path: Path) -> None:
        """Load the EXR :func:`adapter.write_atlas` wrote and (re)register it as the
        ``HeatSim_Temperature_Atlas`` Blender image, packed so the shader (built right
        after this call, by ``thermal_shader.setup_temperature_aov``, and later at render
        time by ``thermal_shader.enter_thermal_scene``) can find it by name -- and so it
        keeps working even if the source EXR under the ``.heatsim`` cache directory later
        moves or is cleaned up.
        """
        from visionsim.simulate.heatsim.names import ATLAS_IMAGE_NAME

        existing = bpy.data.images.get(ATLAS_IMAGE_NAME)
        if existing is not None and not existing.get("heatsim_generated", False):
            raise RuntimeError(f"Image {ATLAS_IMAGE_NAME!r} is user-owned; cannot replace it with a thermal atlas")
        bound_nodes = (
            [
                (mat, node)
                for mat in bpy.data.materials
                if mat.use_nodes and mat.node_tree is not None
                for node in mat.node_tree.nodes
                if node.bl_idname == "ShaderNodeTexImage" and node.image == existing
            ]
            if existing is not None
            else []
        )
        if existing is not None:
            # A generated atlas can later become an authored RGB texture. Only
            # replace it when every reference is an identified thermal reader.
            unknown_users = existing.users - int(existing.use_fake_user) > len(bound_nodes)
            if unknown_users or any(not self._thermal_atlas_reader_is_managed(mat, node) for mat, node in bound_nodes):
                raise RuntimeError(f"Image {ATLAS_IMAGE_NAME!r} has RGB or unrecognized users; cannot replace it safely")
            bpy.data.images.remove(existing)
        image = bpy.data.images.load(str(atlas_path))
        image.name = ATLAS_IMAGE_NAME
        image["heatsim_generated"] = True
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        for _, node in bound_nodes:
            node.image = image

    @require_initialized_service
    def exposed_prepare_thermal(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ThermalConfig.initial_temperature_K,
        thermal_diffusivity_mm2_s: float = ThermalConfig.thermal_diffusivity_mm2_s,
        density_kg_m3: float = ThermalConfig.density_kg_m3,
        specific_heat_J_kgK: float = ThermalConfig.specific_heat_J_kgK,
        emissivity: float = ThermalConfig.emissivity,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500_000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Solve a fixed thermal field, write attributes or atlas, and set up the AOV."""
        if mode == "TRANSIENT":
            options = {k: v for k, v in locals().items() if k in ThermalConfig.__dataclass_fields__}
            self.exposed_prepare_transient(options, render_outputs=True)
            return
        if cache_root is not None:
            self._thermal_cache_root = Path(str(cache_root))

        from visionsim.simulate.heatsim import adapter, thermal_shader

        self._thermal_transient = None

        if self._thermal_atlas_plan is not None:
            from visionsim.simulate.heatsim.geometry import release_meshes

            release_meshes(self._thermal_atlas_plan.meshes)
        self._thermal_atlas_plan = None

        # Cycles' persistent data keeps device-side scene state alive between frames, but
        # the thermal passes rewire materials and AOVs every frame; combined, that
        # rendered surfaces as 0 K nondeterministically (up to 31% of a frame, different
        # frames each run). Disabling it for thermal runs makes the sequence
        # deterministic and drops the 0 K fraction from ~1.9% to ~0.03% (background).
        if self.scene.render.use_persistent_data:
            self.log.info("thermal: disabling Cycles persistent data (stale AOV state between frames)")
            self._persistent_data_before_thermal = self._loaded_persistent_data
            self.scene.render.use_persistent_data = False

        history, atlas_plan, cache_root = self._thermal_solve(
            initial_temperature_K=initial_temperature_K,
            thermal_diffusivity_mm2_s=thermal_diffusivity_mm2_s,
            density_kg_m3=density_kg_m3,
            specific_heat_J_kgK=specific_heat_J_kgK,
            emissivity=emissivity,
            irradiance_scale=irradiance_scale,
            sim_time_s=sim_time_s,
            timestep_s=timestep_s,
            bake_samples=bake_samples,
            irradiance_texture_size=irradiance_texture_size,
            device=device,
            assignments=assignments,
            render_domain=render_domain,
            atlas_texel_density=atlas_texel_density,
            atlas_tile_min=atlas_tile_min,
            atlas_tile_max=atlas_tile_max,
            atlas_texel_soft_max=atlas_texel_soft_max,
            recompute=recompute,
        )
        self._thermal_atlas_plan = atlas_plan
        with adapter.use_atlas_geometry(self.scene, atlas_plan):
            # Write the ambient fallback before per-object Dirichlet values. AOV setup
            # follows atlas loading because its shader nodes reference the packed image.
            thermal_shader.stamp_default_temperatures(self.scene, default_K=initial_temperature_K)

            # Unset per-object properties resolve from these global defaults.
            adapter.write_frame_attributes(
                self.scene,
                history,
                -1,
                {
                    "initial_temperature_K": initial_temperature_K,
                    "thermal_diffusivity_mm2_s": thermal_diffusivity_mm2_s,
                    "density_kg_m3": density_kg_m3,
                    "specific_heat_J_kgK": specific_heat_J_kgK,
                    "emissivity": emissivity,
                },
                assignment=self._thermal_assignment,
                atlas_plan=atlas_plan,
            )
            # Global preview range over the solved scene (already pools TEXEL texel and VERTEX
            # vertex temperatures, since `history` doesn't distinguish them). Stashed on the
            # service: the caller's `include_thermal` is a separate RPC call on this instance.
            self._thermal_temp_range = adapter.global_temperature_range(history, initial_temperature_K)

            if atlas_plan is not None and atlas_plan.texels:
                atlas_path = adapter.write_atlas(
                    history,
                    atlas_plan,
                    cache_root,
                    defaults={
                        "initial_temperature_K": initial_temperature_K,
                        "thermal_diffusivity_mm2_s": thermal_diffusivity_mm2_s,
                        "density_kg_m3": density_kg_m3,
                        "specific_heat_J_kgK": specific_heat_J_kgK,
                        "emissivity": emissivity,
                        "irradiance_scale": irradiance_scale,
                    },
                    assignment=self._thermal_assignment,
                )
                self._thermal_load_pack_atlas_image(atlas_path)

            thermal_shader.setup_temperature_aov(self.scene, self.view_layer)

    @require_initialized_service
    def exposed_heatsim_solve(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ThermalConfig.initial_temperature_K,
        thermal_diffusivity_mm2_s: float = ThermalConfig.thermal_diffusivity_mm2_s,
        density_kg_m3: float = ThermalConfig.density_kg_m3,
        specific_heat_J_kgK: float = ThermalConfig.specific_heat_J_kgK,
        emissivity: float = ThermalConfig.emissivity,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500_000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Solve and cache a fixed thermal field without render outputs, ignoring the render-output
        parameters it accepts for symmetry with :class:`ThermalConfig`."""
        if mode == "TRANSIENT":
            options = {k: v for k, v in locals().items() if k in ThermalConfig.__dataclass_fields__}
            self.exposed_prepare_transient(options, render_outputs=False)
            return
        if cache_root is not None:
            self._thermal_cache_root = Path(str(cache_root))

        _, atlas_plan, _ = self._thermal_solve(
            initial_temperature_K=initial_temperature_K,
            thermal_diffusivity_mm2_s=thermal_diffusivity_mm2_s,
            density_kg_m3=density_kg_m3,
            specific_heat_J_kgK=specific_heat_J_kgK,
            emissivity=emissivity,
            irradiance_scale=irradiance_scale,
            sim_time_s=sim_time_s,
            timestep_s=timestep_s,
            bake_samples=bake_samples,
            irradiance_texture_size=irradiance_texture_size,
            device=device,
            assignments=assignments,
            render_domain=render_domain,
            atlas_texel_density=atlas_texel_density,
            atlas_tile_min=atlas_tile_min,
            atlas_tile_max=atlas_tile_max,
            atlas_texel_soft_max=atlas_texel_soft_max,
            recompute=recompute,
        )
        if atlas_plan is not None:
            from visionsim.simulate.heatsim.geometry import release_meshes

            release_meshes(atlas_plan.meshes)

    @require_initialized_service
    def exposed_include_thermal(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ThermalConfig.initial_temperature_K,
        thermal_diffusivity_mm2_s: float = ThermalConfig.thermal_diffusivity_mm2_s,
        density_kg_m3: float = ThermalConfig.density_kg_m3,
        specific_heat_J_kgK: float = ThermalConfig.specific_heat_J_kgK,
        emissivity: float = ThermalConfig.emissivity,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500_000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Add the temperature AOV and optional preview and radiance outputs."""
        # Temperature ground-truth output (Kelvin), driven by the "temperature" AOV
        # registered by prepare_thermal via setup_temperature_aov.
        self._include_output(
            "temperature",
            self.render_layers.outputs["temperature"],
            label="Temperature Output",
            file_format="OPEN_EXR",
            color_mode="RGB" if bpy.app.version < (4, 3, 0) else "BW",
            exr_codec=exr_codec,
            bit_depth=bit_depth,
            c=1,
        )

        if preview:
            from visionsim.simulate.nodes import thermal_preview_node_group

            # Span the colormap over the solved scene's actual temperature range
            # (computed in prepare_thermal) instead of the fixed 295-400 K default,
            # so low-dT scenes are not crushed to the dark end of inferno.
            rng = self._thermal_temp_range
            group = self.tree.nodes.new("CompositorNodeGroup")
            group.label = "Thermal Preview"
            group.node_tree = (
                thermal_preview_node_group(tmin=rng[0], tmax=rng[1]) if rng is not None else thermal_preview_node_group()
            )
            self.tree.links.new(self.render_layers.outputs["temperature"], group.inputs["Temperature"])
            # heat-sim writes srgb_encode(inferno_lut) as its PNG; the compositor
            # inferno output is scene-linear, so display-encode it with the
            # Standard (sRGB) view transform instead of the preview default "Raw".
            self._include_output(
                "previews/temperature",
                group.outputs["Image"],
                label="Preview Temperature Output",
                preview=True,
                preview_view_transform="Standard",
                color_mode="RGB",
                c=3,
            )

        if radiance:
            # prepare_thermal already resolved the sidecar for the solve and atlas.
            # Only callers that skip prepare_thermal still need it here.
            if assignments is not None and self._thermal_assignment is None:
                from visionsim.simulate.heatsim.materials import load_assignments

                self._thermal_assignment = load_assignments(Path(str(assignments)))
            # Emission is spectrally flat, so collapse to one channel; before 4.3 the RGB
            # fallback needs identical channels for `load_data(auto_collapse=True)`.
            radiance_bw = self.tree.nodes.new("CompositorNodeRGBToBW")
            radiance_bw.label = "Thermal Radiance Luminance"
            self.tree.links.new(self.render_layers.outputs["Image"], radiance_bw.inputs["Image"])

            color_mode = "RGB" if bpy.app.version < (4, 3, 0) else "BW"
            node, (socket,), (slot,) = file_output_node(
                self.tree,
                self.root_path / "thermal_radiance" / "0000",
                label="Thermal Radiance Output",
                color_mode=color_mode,
            )
            node.format.color_management = "OVERRIDE"
            node.format.linear_colorspace_settings.name = "Non-Color"
            node.format.file_format = "OPEN_EXR"
            node.format.color_mode = color_mode
            node.format.exr_codec = exr_codec
            node.format.color_depth = str(bit_depth)
            slot.name = str(Path(slot.name).with_suffix(FORMATS["OPEN_EXR"]))

            self.tree.links.new(radiance_bw.outputs["Val"], socket)
            self.register_output_type("thermal_radiance", node, slot, c=1)
            # Arm the second render pass only after registration succeeds, so a raise
            # mid-setup cannot leave the flag truthy with _outputs["thermal_radiance"] missing.
            self._thermal_radiance = {
                "radiance_scale": radiance_scale,
                "exr_codec": exr_codec,
                "bit_depth": bit_depth,
            }

    @staticmethod
    def _thermal_values(config: dict[str, Any]) -> dict[str, Any]:
        # asdict deepcopies, which tries to pickle a Path that arrived as an rpyc netref
        # (pickling is disabled); the exposed_* methods consume it via ``Path(str(...))``.
        return vars(ThermalConfig(**dict(config)))

    @require_initialized_service
    def exposed_configure_thermal(self, config: dict[str, Any]) -> None:
        """Validate one serialized ThermalConfig and prepare both thermal outputs."""
        values = self._thermal_values(config)
        from visionsim.simulate.heatsim.transient import TRANSIENT_FIELDS

        if values["mode"] == "TRANSIENT":
            self.exposed_prepare_transient(values)
            return
        self._thermal_cache_root = Path(str(values["cache_root"])) if values["cache_root"] is not None else None
        values = {k: v for k, v in values.items() if k not in TRANSIENT_FIELDS}
        self.exposed_prepare_thermal(**values)
        self.exposed_include_thermal(**values)

    @require_initialized_service
    def exposed_heatsim_solve_config(self, config: dict[str, Any]) -> None:
        """Validate one serialized ThermalConfig and solve without render outputs."""
        from visionsim.simulate.heatsim.transient import TRANSIENT_FIELDS

        values = self._thermal_values(config)
        if values["mode"] == "TRANSIENT":
            self.exposed_prepare_transient(values, render_outputs=False)
            return
        self._thermal_cache_root = Path(str(values["cache_root"])) if values["cache_root"] is not None else None
        self.exposed_heatsim_solve(**{k: v for k, v in values.items() if k not in TRANSIENT_FIELDS})

    @require_initialized_service
    def exposed_prepare_transient(
        self, config: dict[str, Any], trajectory: str | None = None, render_outputs: bool = True
    ) -> str:
        """Precompute animated heat once, or attach a completed trajectory for another render worker."""
        from visionsim.simulate.heatsim import adapter, cache, thermal_shader, transient
        from visionsim.simulate.heatsim.geometry import release_meshes

        values = self._thermal_values(config)
        cfg = ThermalConfig(**values)
        if cfg.mode != "TRANSIENT":
            raise ValueError("prepare_transient requires thermal.mode=TRANSIENT")
        if self._thermal_atlas_plan is not None:
            release_meshes(self._thermal_atlas_plan.meshes)
        self._thermal_atlas_plan = None
        self._thermal_transient = None
        self._thermal_cache_root = Path(str(cfg.cache_root)) if cfg.cache_root is not None else None
        defaults, solver_cfg, cache_root, assignment = self._thermal_config(
            **{
                k: values[k]
                for k in (
                    "initial_temperature_K",
                    "thermal_diffusivity_mm2_s",
                    "density_kg_m3",
                    "specific_heat_J_kgK",
                    "emissivity",
                    "irradiance_scale",
                    "sim_time_s",
                    "timestep_s",
                    "bake_samples",
                    "irradiance_texture_size",
                    "device",
                    "assignments",
                )
            }
        )
        identity = {
            "blend": str(self.blend_file),
            "source": cache.file_digest(Path(str(self.blend_file))),
            "keyframe_scale": self._keyframe_scale,
            "cache_root": str(cache_root),
            "assignment": None if assignment is None else assignment.digest,
        }
        plan, session = transient.prepare(self.scene, cfg, defaults, solver_cfg, assignment, identity, trajectory)
        self._thermal_atlas_plan = plan
        self._thermal_assignment = assignment
        self._thermal_transient = {**session, "defaults": defaults}
        self.log.info("thermal transient trajectory: %s", session["root"])
        self._thermal_temp_range = tuple(session["manifest"]["preview_range"])
        if render_outputs:
            if self.scene.render.use_persistent_data:
                self._persistent_data_before_thermal = self._loaded_persistent_data
                self.scene.render.use_persistent_data = False
            original_frame, original_subframe = self.scene.frame_current, self.scene.frame_subframe
            try:
                self.scene.frame_set(session["manifest"]["frame_start"])
                self._apply_transient_frame()
                with adapter.use_atlas_geometry(self.scene, plan):
                    thermal_shader.setup_temperature_aov(self.scene, self.view_layer)
                self.exposed_include_thermal(**{k: v for k, v in values.items() if k not in transient.TRANSIENT_FIELDS})
            finally:
                self.scene.frame_set(original_frame, subframe=original_subframe)
        return str(session["root"])

    def _apply_transient_frame(self) -> None:
        """Playback only: rendering the same frame twice never advances heat."""
        from visionsim.simulate.heatsim import adapter, thermal_shader, transient

        session = self._thermal_transient
        if session is None:
            return
        if self.scene.frame_subframe != 0:
            raise ValueError("Thermal playback requires a saved integer animation frame")
        history = transient.read_frame(session, self.scene.frame_current)
        plan = self._thermal_atlas_plan
        adapter.refresh_atlas_geometry(self.scene, plan)
        with adapter.use_atlas_geometry(self.scene, plan):
            defaults = session["defaults"]
            thermal_shader.stamp_default_temperatures(self.scene, default_K=defaults["initial_temperature_K"])
            adapter.write_frame_attributes(
                self.scene, history, 0, defaults, assignment=self._thermal_assignment, atlas_plan=plan
            )
            if plan.texels:
                if "atlas_root" not in session:
                    import tempfile

                    session["atlas_root"] = Path(tempfile.mkdtemp(prefix="playback-", dir=session["root"]))
                path = adapter.write_atlas(
                    history,
                    plan,
                    session["atlas_root"],
                    defaults=defaults,
                    assignment=self._thermal_assignment,
                    timestep=0,
                )
                self._thermal_load_pack_atlas_image(path)

    @require_initialized_service
    def exposed_load_addons(self, *addons: str) -> None:
        """Load blender addons by name (case-insensitive).

        Args:
            *addons (str): name of addons to load.
        """
        for addon in addons:
            addon = addon.strip().lower()
            addon_module = addon_utils.enable(addon, default_set=True)
            self.log.info(f"Loaded addon {addon}: {addon_module}")

    @require_initialized_service
    def exposed_set_resolution(
        self,
        height: tuple[int] | list[int] | int | None = None,
        width: int | None = None,
        resolution_percentage: int = 100,
    ) -> None:
        """Set frame resolution (height, width) in pixels.
        If a single tuple is passed, instead of using keyword arguments, it will be parsed as (height, width).

        Args:
            height (tuple[int] | list[int] | int | None, optional): Height of render in pixels. Defaults to value from file.
            width (int | None, optional): Width of render in pixels. Defaults to value from file.
            resolution_percentage (int, optional): Percentage of the original resolution to render at. Defaults to 100%.

        Raises:
            ValueError: raised if the resolution is not understood, or if a dimension is not positive.
        """
        if isinstance(height, (tuple, list)):
            if width is not None:
                raise ValueError(
                    "Cannot understand desired resolution, either pass a (h, w) tuple, or use keyword arguments."
                )
            height, width = height  # type: ignore

        if height is not None:
            if height <= 0:
                raise ValueError(f"`height` must be positive, got {height}.")
            self.scene.render.resolution_y = int(height)
        if width is not None:
            if width <= 0:
                raise ValueError(f"`width` must be positive, got {width}.")
            self.scene.render.resolution_x = int(width)
        if resolution_percentage <= 0:
            raise ValueError(f"`resolution_percentage` must be positive, got {resolution_percentage}.")
        self.scene.render.resolution_percentage = int(resolution_percentage)

    @require_initialized_service
    def exposed_set_film_transparent(self, enabled: bool) -> None:
        """Enable or disable transparent film.

        With transparent film, the background has zero alpha, which is useful for
        comparing rendered geometry independently of shading.

        Args:
            enabled (bool): Whether to enable transparent film.
        """
        self.scene.render.film_transparent = enabled

    @require_initialized_service
    def exposed_use_motion_blur(self, enable: bool) -> None:
        """Enable/disable motion blur.

        Args:
            enable (bool): If true, enable motion blur.

        Raises:
            RuntimeError: raised when motion blur is enabled as flow cannot be computed.
        """
        if enable and "flows" in self._outputs:
            raise RuntimeError("Cannot enable motion blur if computing optical flow.")
        self.scene.render.use_motion_blur = enable

    @require_initialized_service
    def exposed_use_animations(self, enable: bool) -> None:
        """Enable/disable all animations.

        Args:
            enable (bool): If true, enable animations.
        """
        for fcurve in self.exposed_iter_fcurves():
            if fcurve not in self._disabled_fcurves:
                fcurve.mute = not enable
        self._use_animation = enable

    @staticmethod
    def _is_software_renderer(renderer: str) -> bool:
        """Return whether a Blender GPU renderer string is a software rasterizer."""
        renderer = renderer.lower()
        return any(name in renderer for name in ("llvmpipe", "softpipe", "swrast", "software"))

    @staticmethod
    def _select_devices(devices: Iterable[Any], device_type: str, use_cpu: bool) -> list[Any]:
        """Pick the devices of the requested type, plus the CPU when ``use_cpu`` is set.

        Args:
            devices (Iterable[Any]): Devices exposed by the Cycles preferences.
            device_type (str): Requested device type, for instance ``CUDA`` or ``CPU``.
            use_cpu (bool): Also enable CPU devices alongside a GPU backend.

        Returns:
            list[Any]: Devices to activate.
        """
        device_type = device_type.upper()
        selected = [d for d in devices if d.type.upper() == device_type]
        if use_cpu and device_type != "CPU":
            selected += [d for d in devices if d.type == "CPU"]
        return selected

    @require_initialized_service
    def exposed_set_engine(self, engine: RENDER_ENGINES | None = None) -> str:
        """Select the scene render engine.

        Args:
            engine (RENDER_ENGINES | None, optional): Engine to select. None keeps the blend
                file's engine. Defaults to None.

        Raises:
            RuntimeError: raised when EEVEE Next is requested on Blender < 4.2.

        Returns:
            str: Engine family, ``"CYCLES"`` or ``"EEVEE"``, or the current identifier for
                an unknown engine.
        """
        family, resolved = resolve_engine(engine, self.scene.render.engine)

        self.scene.render.engine = resolved
        if family == "EEVEE":
            try:
                import gpu  # type: ignore

                if hasattr(gpu, "init"):
                    gpu.init()
                renderer = gpu.platform.renderer_get()
            except Exception:  # noqa: BLE001
                renderer = ""
            if renderer and self._is_software_renderer(renderer):
                self.log.warning(f"EEVEE is using software rendering ({renderer}).")

        self.log.info(f"Using render engine {resolved}.")
        return family or resolved

    @require_initialized_service
    def exposed_eevee_settings(
        self,
        samples: int = 64,
        use_raytracing: bool = False,
        use_shadows: bool = True,
        use_taa: bool = False,
    ) -> None:
        """Apply EEVEE settings.

        Args:
            samples (int, optional): TAA render samples. Defaults to 64.
            use_raytracing (bool, optional): Enable screen-space ray tracing. Defaults to False.
            use_shadows (bool, optional): Enable shadows. Defaults to True.
            use_taa (bool, optional): Reuse previous frames during TAA.
                Output can depend on frame order and job partitioning. Defaults to False.

        Raises:
            ValueError: raised when samples is not positive.
        """
        family, _ = resolve_engine(None, self.scene.render.engine)
        if family != "EEVEE":
            self.log.debug("Skipping EEVEE settings; scene is not using EEVEE.")
            return

        if samples <= 0:
            raise ValueError(f"`samples` must be positive, got {samples}.")
        self.scene.eevee.taa_render_samples = samples
        self.scene.eevee.use_raytracing = use_raytracing
        self.scene.eevee.use_shadows = use_shadows
        self.scene.eevee.use_taa_reprojection = use_taa

    @require_initialized_service
    def exposed_cycles_settings(
        self,
        device_type: str | None = None,
        use_cpu: bool | None = None,
        adaptive_threshold: float | None = None,
        max_samples: int | None = None,
        use_denoising: bool | None = None,
    ) -> list[str]:
        """Enables/activates cycles render devices and settings.

        Note: A default arguments of ``None`` means do not change setting inherited from blendfile.

        Args:
            device_type (str, optional): Name of device to use, one of "cpu", "cuda", "optix", "metal", etc.
                See `blender docs <https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html>`_
                for full list. Defaults to None.
            use_cpu (bool, optional): Boolean flag to enable CPUs alongside GPU devices. Defaults to None.
            adaptive_threshold (float, optional): Set noise threshold upon which to stop taking samples. Defaults to None.
            max_samples (int, optional): Maximum number of samples per pixel to take. Defaults to None.
            use_denoising (bool, optional): If enabled, a denoising pass will be used. Defaults to None.

        Raises:
            RuntimeError: raised when no devices are found.
            ValueError: raised when setting ``use_cpu`` is required.

        Returns:
            list[str]: Name of activated devices.
        """
        if self.scene.render.engine.upper() != "CYCLES":
            self.log.debug("Skipping Cycles settings; scene is not using Cycles.")
            return []

        if use_denoising is not None:
            self.scene.cycles.use_denoising = use_denoising

        if max_samples is not None:
            self.scene.cycles.samples = max_samples

        if adaptive_threshold is not None:
            self.scene.cycles.adaptive_threshold = adaptive_threshold

        preferences = bpy.context.preferences
        cycles_preferences = preferences.addons["cycles"].preferences
        cycles_preferences.refresh_devices()

        if not cycles_preferences.devices:
            raise RuntimeError("No devices found!")

        activated_devices = []
        if device_type:
            if use_cpu is None:
                raise ValueError("Parameter `use_cpu` needs to be set if setting device type.")

            for device in cycles_preferences.devices:
                device.use = False

            requested = device_type.upper()
            selected = self._select_devices(cycles_preferences.devices, requested, use_cpu)
            gpu_devices = [device for device in selected if device.type.upper() != "CPU"]

            for device in selected:
                self.log.info(f"Activated device {device.name}, {device.type}")
                activated_devices.append(device.name)
                device.use = True

            # "NONE" (and "CPU") make Cycles use the CPU regardless of the requested backend.
            gpu = requested not in ("CPU", "NONE")
            cycles_preferences.compute_device_type = requested if gpu else "NONE"
            self.scene.cycles.device = "GPU" if gpu else "CPU"
            renders_on_cpu = not gpu or not gpu_devices
        else:
            renders_on_cpu = self.scene.cycles.device == "CPU"

        if renders_on_cpu:
            self.log.warning("Cycles is using CPU rendering; renders will be slower than on a GPU device.")
        return activated_devices

    @require_initialized_service
    def exposed_unbind_camera(self, clear_animations: bool = True) -> None:
        """Remove constraints, animations and parents from main camera.

        Note: In order to undo this, you'll need to re-initialize.

        Args:
            clear_animations (bool, optional): If true clear animation data for camera.
        """
        for c in self.camera.constraints:
            self.camera.constraints.remove(c)

        with bpy.context.temp_override(selected_editable_objects=[self.camera]):
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

        if clear_animations:
            self.camera.animation_data_clear()

    @require_initialized_service
    def exposed_move_keyframes(self, scale=1.0, shift=0.0) -> None:
        """Adjusts keyframes in Blender animations, keypoints are first scaled then shifted.

        Args:
            scale (float, optional): Factor used to rescale keyframe positions along x-axis. Defaults to 1.0.
            shift (float, optional): Factor used to shift keyframe positions along x-axis. Defaults to 0.0.

        Raises:
            RuntimeError: raised if trying to move keyframes beyond blender's limits.
        """
        # TODO: Refactor this into `exposed_remap_keyframes`, which would allow arbitrary transformation
        #   using a user-supplied remapping function, and redefine move_keyframes in terms of it.
        # TODO: This method can be slow if there's a lot of keyframes
        #   See: https://blender.stackexchange.com/questions/111644
        if scale == 1.0 and shift == 0.0:
            return

        if self._keyframe_scale != 1.0:
            raise NotImplementedError("Rescaling keyframes multiple times is currently unsupported.")

        # No idea why, but if we don't break this out into separate
        # variables the value we store is incorrect, often off by one.
        # We add, then remove one because frame_start and frame_end are inclusive,
        # consider [0, 99], which has length of 100, if scaled by 5, we'd get
        # [0, 495] which has length of 496 instead of 500. So we make end exclusive,
        # shift and scale it, then make it inclusive again.
        start = round(self.scene.frame_start * scale + shift)
        end = round((self.scene.frame_end + 1) * scale + shift) - 1

        if start < 0 or start >= 1_048_574 or end < 0 or end >= 1_048_574:
            raise RuntimeError(
                "Cannot scale and shift keyframes past render limits. For more please see: "
                "https://docs.blender.org/manual/en/latest/advanced/limits.html"
            )
        self.scene.frame_start = start
        self.scene.frame_end = end
        self._keyframe_scale = scale

        for fcurve in self.exposed_iter_fcurves():
            for kfp in fcurve.keyframe_points or []:
                # Note: Updating `co_ui` does not move the handles properly!!!
                kfp.co.x = kfp.co.x * scale + shift
                kfp.handle_left.x = kfp.handle_left.x * scale + shift
                kfp.handle_right.x = kfp.handle_right.x * scale + shift
                kfp.period *= scale

        # Only scaling samples frames between keyframes, so only scaling can expose a wrap.
        if scale != 1.0:
            self._make_rotations_compatible()
        self.scene.render.motion_blur_shutter /= scale

    def _make_rotations_compatible(self) -> None:
        """Make each rotation's keyframes interpolate the short way around.

        Rotations are keyed as independent per-component fcurves, but interpolating between two
        of them is only well-defined for the rotation as a whole: a component that wrapped across
        ±π, or a quaternion that flipped sign, makes blender turn the long way between adjacent
        keyframes. Rebuilding each keyframe's rotation and making it compatible with the previous
        one is what blender's euler filter does.
        """
        # The last data_path component tells us which type compares this rotation, and how many
        # fcurves it has. A shared action can key rotations under several slots, hence the owner.
        kinds = {"rotation_euler": (mathutils.Euler, 3), "rotation_quaternion": (mathutils.Quaternion, 4)}
        groups: dict[tuple[Any, str], dict[int, bpy.types.FCurve]] = collections.defaultdict(dict)
        for owner, fcurve in self._iter_fcurves_by_owner():
            kind = fcurve.data_path.rpartition(".")[2]
            if kind in kinds:
                groups[owner, kind][fcurve.array_index] = fcurve

        for (_, kind), channels in groups.items():
            build, components = kinds[kind]
            if len(channels) != components:
                continue  # Not every component of this rotation is keyed.

            rows = [sorted(channels[i].keyframe_points, key=lambda kfp: kfp.co.x) for i in range(components)]
            if any([kfp.co.x for kfp in row] != [kfp.co.x for kfp in rows[0]] for row in rows[1:]):
                continue  # Components are keyed at different frames, can't be paired up.

            rotations = [build(tuple(row[i].co.y for row in rows)) for i in range(len(rows[0]))]
            for previous, current in itertools.pairwise(rotations):
                current.make_compatible(previous)
            for i, current in enumerate(rotations):
                for row, value in zip(rows, current):
                    delta = value - row[i].co.y
                    row[i].co.y += delta
                    row[i].handle_left.y += delta
                    row[i].handle_right.y += delta

    @require_initialized_service
    def exposed_set_current_frame(self, frame_number: int) -> None:
        """Set current frame number. This might advance any animations.

        Args:
            frame_number (int): index of frame to skip to.
        """
        self.scene.frame_set(frame_number)

    def _camera_type_signature(self) -> tuple[str, str | None]:
        """Return the active camera type and, for panoramas, its projection type."""
        if self.camera.data.type != "PANO":
            return self.camera.data.type, None
        target = (
            self.camera.data if hasattr(self.camera.data, "panorama_type") else getattr(self.camera.data, "cycles", None)
        )
        return "PANO", getattr(target, "panorama_type", None)

    def _require_camera_type_constant(self) -> None:
        """Reject changes to the camera type or panorama projection mid-render."""
        signature = self._camera_type_signature()
        if self._expected_camera_type is None:
            self._expected_camera_type = signature
        elif signature != self._expected_camera_type:
            raise RuntimeError(
                "Camera type and panorama type must remain constant; expected "
                f"{self._expected_camera_type}, got {signature} at frame {self.scene.frame_current}."
            )

    def _require_panorama_engine(self) -> None:
        """Reject engines that cannot render panoramic cameras."""
        engine = self.scene.render.engine.upper()
        if engine == "CYCLES":
            return
        if engine in {"BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"}:
            if bpy.app.version < (5, 3, 0):
                raise RuntimeError(
                    f"EEVEE panoramic rendering requires Blender 5.3 or newer, found "
                    f"{'.'.join(map(str, bpy.app.version))} with engine '{engine}'. Use Cycles instead."
                )
            return
        raise RuntimeError(f"Panoramic cameras require Cycles or EEVEE 5.3+, got engine '{engine}'.")

    def _fisheye_camera_info(self) -> dict[str, Any]:
        """Return intrinsics for a polynomial fisheye panorama camera."""
        self._require_panorama_engine()
        camera = self.camera.data

        def pano_attr(name: str) -> Any:
            """Read a panorama setting from camera data or, on Blender 3.6, its Cycles settings."""
            if hasattr(camera, name):
                return getattr(camera, name)
            cycles = getattr(camera, "cycles", None)
            if cycles is not None and hasattr(cycles, name):
                return getattr(cycles, name)
            raise RuntimeError(f"Camera setting '{name}' is unavailable. On Blender 3.6, enable the Cycles add-on.")

        panorama_type = pano_attr("panorama_type")
        fov = float(pano_attr("fisheye_fov"))
        percentage = self.scene.render.resolution_percentage
        w = self.scene.render.resolution_x * percentage // 100
        h = self.scene.render.resolution_y * percentage // 100
        pixel_aspect_x = self.scene.render.pixel_aspect_x
        pixel_aspect_y = self.scene.render.pixel_aspect_y

        converted = panorama_type in {"FISHEYE_EQUIDISTANT", "FISHEYE_EQUISOLID"}
        if panorama_type == "FISHEYE_LENS_POLYNOMIAL":
            k0 = float(pano_attr("fisheye_polynomial_k0"))
            k1 = float(pano_attr("fisheye_polynomial_k1"))
            k2 = float(pano_attr("fisheye_polynomial_k2"))
            k3 = float(pano_attr("fisheye_polynomial_k3"))
            k4 = float(pano_attr("fisheye_polynomial_k4"))
            fitted = _fit_opencv_fisheye(
                k0=k0,
                k1=k1,
                k2=k2,
                k3=k3,
                k4=k4,
                fov=fov,
                sensor_width=camera.sensor_width,
                sensor_height=camera.sensor_height,
                sensor_fit=camera.sensor_fit,
                width=w,
                height=h,
                pixel_aspect_x=pixel_aspect_x,
                pixel_aspect_y=pixel_aspect_y,
                shift_x=camera.shift_x,
                shift_y=camera.shift_y,
            )
        elif converted:
            fisheye_lens = float(pano_attr("fisheye_lens"))
            eff_w, eff_h = _fisheye_sensor_dimensions(
                sensor_width=camera.sensor_width,
                sensor_height=camera.sensor_height,
                sensor_fit=camera.sensor_fit,
                width=w,
                height=h,
                pixel_aspect_x=pixel_aspect_x,
                pixel_aspect_y=pixel_aspect_y,
            )
            if panorama_type == "FISHEYE_EQUIDISTANT":
                # This projection ignores lens and sensor size; FOV maps linearly to the image.
                if fov <= 0 or not np.isfinite(fov):
                    raise ValueError(f"Field of view must be positive and finite, got {fov}.")
                fitted = {
                    "fl_x": w / fov,
                    "fl_y": h / fov,
                    "cx": (0.5 - camera.shift_x) * w,
                    "cy": (0.5 + camera.shift_y) * h,
                    "k1": 0.0,
                    "k2": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "focal_scale": eff_w / fov,
                    "max_error_px": 0.0,
                }
            else:
                # Blender's fisheye_lens is the focal length in millimetres for equisolid.
                if fisheye_lens <= 0 or not np.isfinite(fisheye_lens):
                    raise RuntimeError(f"Fisheye lens focal length must be positive, got {fisheye_lens}.")
                sensor_radius = float(np.hypot(eff_w / 2, eff_h / 2))
                max_radius = min(sensor_radius, 2 * fisheye_lens * np.sin(fov / 4))
                radius = np.linspace(0.0, max_radius, 1024)
                theta = 2 * np.arcsin(radius / (2 * fisheye_lens))
                fitted = _fit_opencv_fisheye_from_mapping(
                    radius=radius,
                    theta=theta,
                    fov=fov,
                    eff_w=eff_w,
                    eff_h=eff_h,
                    width=w,
                    height=h,
                    shift_x=camera.shift_x,
                    shift_y=camera.shift_y,
                )
            if not self._pano_conversion_warned:
                self.log.warning(
                    f"Converting {panorama_type} panorama to an OpenCV fisheye model "
                    f"({fitted['max_error_px']:.3f} px max error)."
                )
                self._pano_conversion_warned = True
        else:
            raise RuntimeError(f"Unsupported panorama type '{panorama_type}', expected polynomial or fisheye.")

        blender_camera = {
            "type": camera.type,
            "panorama_type": panorama_type,
            "sensor_width": camera.sensor_width,
            "sensor_height": camera.sensor_height,
            "sensor_fit": camera.sensor_fit,
            "shift_x": camera.shift_x,
            "shift_y": camera.shift_y,
            "fisheye_fov": fov,
            "width": w,
            "height": h,
            "resolution_percentage": self.scene.render.resolution_percentage,
            "pixel_aspect": [pixel_aspect_x, pixel_aspect_y],
        }
        if converted:
            blender_camera["fisheye_lens"] = fisheye_lens
        else:
            blender_camera.update(
                {
                    "fisheye_polynomial_k0": k0,
                    "fisheye_polynomial_k1": k1,
                    "fisheye_polynomial_k2": k2,
                    "fisheye_polynomial_k3": k3,
                    "fisheye_polynomial_k4": k4,
                }
            )
        return {
            "type": camera.type,
            "clip_start": camera.clip_start,
            "clip_end": camera.clip_end,
            "sensor_width": camera.sensor_width,
            "sensor_height": camera.sensor_height,
            "sensor_fit": camera.sensor_fit,
            "shift_x": float(camera.shift_x * w),
            "shift_y": float(camera.shift_y * h),
            "w": w,
            "h": h,
            "camera_model": "OPENCV_FISHEYE",
            "fps": self.exposed_get_original_fps(),
            "keyframe_scale": self._keyframe_scale,
            "fl_x": fitted["fl_x"],
            "fl_y": fitted["fl_y"],
            "cx": fitted["cx"],
            "cy": fitted["cy"],
            "k1": fitted["k1"],
            "k2": fitted["k2"],
            "k3": fitted["k3"],
            "k4": fitted["k4"],
            "provenance": {
                "source": panorama_type,
                "blender_camera": blender_camera,
                "fit": {
                    "focal_scale": fitted["focal_scale"],
                    "max_error_px": fitted["max_error_px"],
                },
            },
        }

    @require_initialized_service
    def exposed_camera_info(self) -> dict[str, Any]:
        """Return a dictionary with camera intrinsics.

        Returns:
            dict[str, Any]: dictionary containing camera parameters.
        """
        self._require_camera_type_constant()
        if self.camera.data.type == "PANO":
            return self._fisheye_camera_info()
        if self.camera.data.type != "PERSP":
            raise RuntimeError(
                f"Only perspective cameras and fisheye panoramas are currently supported, "
                f"got '{self.camera.data.type}' instead."
            )

        info = {
            k: getattr(self.camera.data, k)
            for k in [
                "angle",
                "angle_x",
                "angle_y",
                "clip_start",
                "clip_end",
                "lens",
                "lens_unit",
                "sensor_height",
                "sensor_width",
                "sensor_fit",
                "shift_x",
                "shift_y",
                "type",
            ]
        }

        percentage = self.scene.render.resolution_percentage
        info["w"] = self.scene.render.resolution_x * percentage // 100
        info["h"] = self.scene.render.resolution_y * percentage // 100
        info.update(
            perspective_intrinsics(
                lens=self.camera.data.lens,
                sensor_width=self.camera.data.sensor_width,
                sensor_height=self.camera.data.sensor_height,
                sensor_fit=self.camera.data.sensor_fit,
                width=info["w"],
                height=info["h"],
                shift_x=self.camera.data.shift_x,
                shift_y=self.camera.data.shift_y,
            )
        )
        info["camera_model"] = "OPENCV"
        info["fps"] = self.exposed_get_original_fps()
        info["keyframe_scale"] = self._keyframe_scale
        return info

    @require_initialized_service
    def exposed_camera_extrinsics(self) -> npt.NDArray[np.floating]:
        """Get the 4x4 transform matrix encoding the current camera pose.

        Returns:
            npt.NDArray[np.floating]: Current camera pose in matrix form.
        """
        pose = np.array(self.camera.matrix_world)
        pose[:3, :3] /= np.linalg.norm(pose[:3, :3], axis=0)
        return pose

    @require_initialized_service
    @validate_camera_moved
    def exposed_position_camera(
        self,
        location: npt.ArrayLike | None = None,
        rotation: npt.ArrayLike | None = None,
        look_at: npt.ArrayLike | None = None,
        in_order: bool = True,
    ) -> None:
        """Positions and orients camera according to specified parameters. All transformations are local,
        use :meth:`unbind_camera <exposed_unbind_camera>` to ensure position is set in world coordinates.

        Note: Only one of ``look_at`` or ``rotation`` can be set at once.

        Args:
            location (npt.ArrayLike, optional): Location to place camera in 3D space. Defaults to none.
            rotation (npt.ArrayLike, optional): Rotation matrix for camera. Defaults to none.
            look_at (npt.ArrayLike, optional): Location to point camera. Defaults to none.
            in_order (bool, optional): If set, assume current camera pose is from previous/next
                frame and ensure new rotation set by ``look_at`` is compatible with current position.
                Without this, a rotations will stay in the [-pi, pi] range and this wrapping will
                mess up interpolations. Only used when ``look_at`` is set. Defaults to True.

        Raises:
            ValueError: raised if camera orientation is over-defined.
        """
        if look_at is not None and rotation is not None:
            raise ValueError("Only one of `look_at` or `rotation` can be set.")

        if location is not None:
            self.camera.location = mathutils.Vector(location)

        if look_at is not None:
            # point the camera's '-Z' towards `look_at` and use its 'Y' as up
            direction = mathutils.Vector(look_at) - self.camera.location
            rot_euler = direction.to_track_quat("-Z", "Y").to_euler()

            if in_order:
                rot_euler.make_compatible(self.camera.rotation_euler)
            self.camera.rotation_euler = rot_euler

        if rotation is not None:
            location = self.camera.location.copy()
            self.camera.matrix_world = mathutils.Matrix(rotation).to_4x4()
            self.camera.location = location
        self.view_layer.update()

    @require_initialized_service
    @validate_camera_moved
    def exposed_rotate_camera(self, angle: float) -> None:
        """Rotate camera around it's optical axis, relative to current orientation. All transformations are local,
        use :meth:`unbind_camera <exposed_unbind_camera>` to ensure position is set in world coordinates.

        Args:
            angle: Relative amount to rotate by (clockwise, in radians).
        """
        # Camera's '-Z' point outwards, so we negate angle such that
        # camera turns clockwise for a positive angle
        rot_euler = self.camera.rotation_euler.copy()
        rot_euler.rotate_axis("Z", -angle)
        rot_euler.make_compatible(self.camera.rotation_euler)
        self.camera.rotation_euler = rot_euler
        self.view_layer.update()

    @require_initialized_service
    @validate_camera_moved
    def exposed_offset_camera(self, offset: npt.ArrayLike) -> None:
        """Move camera by a given vector in its local coordinate frame.

        Args:
            offset (npt.ArrayLike): Amount to offset by (x, y, z) in local coordinates.
        """
        self.camera.location += self.camera.matrix_world.to_3x3() @ mathutils.Vector(offset)
        self.view_layer.update()

    @require_initialized_service
    def exposed_set_camera_keyframe(self, frame_num: int, matrix: npt.ArrayLike | None = None) -> None:
        """Set camera keyframe at given frame number.
        If camera matrix is not supplied, currently set camera position/rotation/scale will be used,
        this allows users to set camera position using :meth:`position_camera <exposed_position_camera>`
        and :meth:`rotate_camera <exposed_rotate_camera>`.

        Args:
            frame_num (int): index of frame to set keyframe for.
            matrix (npt.ArrayLike | None, optional): 4x4 camera transform, if not supplied,
                use current camera matrix. Defaults to None.
        """
        if matrix is not None:
            self.camera.matrix_world = mathutils.Matrix(matrix)
        self.camera.keyframe_insert(data_path="location", frame=frame_num)
        self.camera.keyframe_insert(data_path="rotation_euler", frame=frame_num)
        self.camera.keyframe_insert(data_path="scale", frame=frame_num)

    @require_initialized_service
    def exposed_set_animation_range(
        self, start: int | None = None, stop: int | None = None, step: int | None = None
    ) -> None:
        """Set animation range for scene.

        Args:
            start (int | None, optional): frame start, inclusive. Defaults to None.
            stop (int | None, optional): frame stop, exclusive. Defaults to None.
            step (int | None, optional): frame interval. Defaults to None.
        """
        if start is not None:
            self.scene.frame_start = start
        if stop:
            self.scene.frame_end = stop - 1
        if step is not None:
            self.scene.frame_step = step

    def _frame_indices(self, frame: int) -> tuple[str, str]:
        """Return the subfolder and filename stem for a frame."""
        return (
            f"{frame // ITEMS_PER_SUBFOLDER:04}",
            f"{frame % ITEMS_PER_SUBFOLDER:0{INDEX_PADDING}}",
        )

    def _warn_if_no_outputs(self) -> None:
        if not self._outputs and not self._warned_no_outputs:
            self.log.warning(
                "No outputs are selected, so nothing will be rendered. "
                "Consider including different types of ground truth annotations using "
                "the `include_X` methods (eg: `include_frames`) or equivalently using "
                "`--config.include-frames` if using the CLI."
            )
            self._warned_no_outputs = True

    def _frame_output_paths(self, frame: int) -> dict[str, Path]:
        """Return the expected output path for every registered output at ``frame``."""
        folder_index, frame_index = self._frame_indices(frame)
        paths = {}
        for subpath, (node, slot, *_) in self._outputs.items():
            if subpath == "composites":
                path = (self.root_path / subpath / folder_index / frame_index).with_suffix(
                    self.scene.render.file_extension
                )
            else:
                path = self.root_path / subpath / folder_index / f"{frame_index}{Path(slot.name).suffix}"
            paths[subpath] = path
        return paths

    def _set_output_locations(self, frame: int, *, staging_root: Path | None = None) -> None:
        """Point outputs at ``frame``.

        ``staging_root`` redirects writes into a per-frame staging directory. In that
        mode ``slot.name`` is deliberately left unchanged: Blender versions differ in
        how they expand it, and the staged file is renamed to the canonical path later.
        Only its extension is used when computing that final path.

        Final paths are computed separately by :meth:`_frame_output_paths`.
        """
        folder_index, frame_index = self._frame_indices(frame)
        output_root = staging_root or self.root_path

        for subpath, (node, slot, *_) in self._outputs.items():
            leaf = str(frame) if staging_root is not None else folder_index
            target = output_root / subpath / leaf
            target.mkdir(parents=True, exist_ok=True)
            if subpath == "composites":
                suffix = os.sep if staging_root is not None else os.sep + frame_index
                self.scene.render.filepath = str(target) + suffix
            else:
                if bpy.app.version >= (5, 0, 0):
                    node.directory = str(target)
                else:
                    node.base_path = str(target)
                if staging_root is None:
                    slot.name = f"{frame_index}{Path(slot.name).suffix}"

    def _save_frame_metadata(self, frame: int) -> None:
        paths = self._frame_output_paths(frame)
        self._save_metadata(
            paths={k: p.relative_to(self.root_path / k) for k, p in paths.items()},
            transform_matrix=self.exposed_camera_extrinsics().tolist(),
            camera_info=self.exposed_camera_info(),
            index=frame,
        )

    @contextmanager
    def _temporary_scene_range(self, start: int, end: int, step: int) -> Iterator[None]:
        """Temporarily set the scene frame range."""
        original = self.scene.frame_start, self.scene.frame_end, self.scene.frame_step
        self.scene.frame_start, self.scene.frame_end, self.scene.frame_step = start, end, step
        try:
            yield
        finally:
            self.scene.frame_start, self.scene.frame_end, self.scene.frame_step = original

    @contextmanager
    def _preserve_render_filepath(self) -> Iterator[None]:
        """Restore the scene render filepath after a batch changes it."""
        original = self.scene.render.filepath
        try:
            yield
        finally:
            self.scene.render.filepath = original

    def _render_batch(
        self, frame_start: int, frame_end: int, frame_step: int, update_fn: UpdateFn | None = None
    ) -> None:
        """Render one contiguous run through Blender's animation loop.

        Outputs go to per-frame staging directories because Blender versions differ in
        how they expand file-output filenames. Each frame is renamed to the canonical
        dataset path in ``render_post``; the next frame's directory is staged there too.
        Without a composites output, the main render result is also staged and discarded.
        """
        self.root_path.mkdir(parents=True, exist_ok=True)
        with (
            self._temporary_scene_range(frame_start, frame_end, frame_step),
            self._preserve_render_filepath(),
            tempfile.TemporaryDirectory(prefix=".visionsim-batch-", dir=self.root_path) as staging,
        ):
            staging_root = Path(staging)
            if "composites" not in self._outputs:
                # Animation rendering always writes the main result to
                # ``scene.render.filepath``; keep it disposable.
                main = staging_root / "main"
                main.mkdir(parents=True, exist_ok=True)
                self.scene.render.filepath = str(main) + os.sep
            self._set_output_locations(frame_start, staging_root=staging_root)

            def _post(scene: bpy.types.Scene, *_: Any) -> None:
                # The render loop may not have flushed the frame's depsgraph by the
                # time post-render handlers run; refresh before reading the camera.
                bpy.context.view_layer.update()
                current = scene.frame_current

                for subpath, final_path in self._frame_output_paths(current).items():
                    # Staging is one file per output per frame; anything else is ambiguous.
                    source_dir = staging_root / subpath / str(current)
                    sources = [path for path in source_dir.glob("*") if path.is_file()]
                    if len(sources) != 1:
                        raise RuntimeError(
                            f"Expected one staged output for '{subpath}' at frame {current}, "
                            f"found {len(sources)} in {source_dir}."
                        )
                    (source,) = sources
                    final_path.parent.mkdir(parents=True, exist_ok=True)
                    source.replace(final_path)
                if current + frame_step <= frame_end:
                    self._set_output_locations(current + frame_step, staging_root=staging_root)
                self._save_frame_metadata(current)

                if update_fn is not None:
                    update_fn(advance=1)

            with ExitStack() as stack:
                bpy.app.handlers.render_post.append(_post)
                stack.callback(bpy.app.handlers.render_post.remove, _post)
                bpy.ops.render.render(animation=True)

    @require_initialized_service
    def exposed_render_current_frame(self, allow_skips=True, dry_run=False) -> None:
        """Generates a single frame in Blender at the current camera location,
        return the file paths for that frame, potentially including depth, normals, etc.

        Note:
            This method renders the current frame as-is, it assumes the camera position,
            frame number and all other parameters have been set.

        Args:
            allow_skips (bool, optional): if true, blender will not re-render and overwrite existing frames.
                Applies to every selected output; the render is skipped only when all of them exist. Defaults to True.
            dry_run (bool, optional): if true, nothing will be rendered at all. Defaults to False.
        """
        frame = self.scene.frame_current
        folder_index, frame_index = self._frame_indices(frame)
        self._warn_if_no_outputs()
        self._set_output_locations(frame)
        paths = self._frame_output_paths(frame)

        if not dry_run:  # noqa: SIM102
            # Render frame(s), skip the render iff all files exist and `allow_skips`
            if not allow_skips or any(not Path(self.root_path / p).exists() for p in paths.values()):
                if self.camera.data.type == "PANO":
                    self._require_panorama_engine()
                if self._thermal_transient is not None:
                    self._apply_transient_frame()
                # Mute thermal_radiance and snapshot the other nodes' mute states: the main
                # render must not write an RGB-material radiance file, and the finally below
                # restores every state across both passes. The "composites" entry holds an
                # `object` placeholder (no `.mute`) and is suppressed by write_still=False.
                _thermal_armed = getattr(self, "_thermal_radiance", None)
                _orig_mute: dict[str, bool] = {}
                _thermal_state = None
                _geometry_stack = ExitStack()
                try:
                    if self._thermal_atlas_plan is not None:
                        from visionsim.simulate.heatsim import adapter

                        _geometry_stack.enter_context(adapter.use_atlas_geometry(self.scene, self._thermal_atlas_plan))
                    if _thermal_armed:
                        from visionsim.simulate.heatsim import thermal_shader

                        for _sp, _entry in self._outputs.items():
                            if _sp != "composites":
                                _orig_mute[_sp] = _entry[0].mute
                        self._outputs["thermal_radiance"][0].mute = True

                    # If `write_still` is false, depth/normals/etc can be written but composites will be skipped
                    bpy.ops.render.render(animation=False, write_still="composites" in self._outputs)

                    # Thermal radiance second render pass: swap to gray-body materials and re-render
                    # so the `thermal_radiance` output node captures the emitted thermal-camera radiance
                    # for this frame. The node path reuses the same per-frame indexing as the main loop.
                    if _thermal_armed:
                        node, slot, *_ = self._outputs["thermal_radiance"]
                        if bpy.app.version >= (5, 0, 0):
                            node.directory = str(self.root_path / "thermal_radiance" / folder_index)
                        else:
                            node.base_path = str(self.root_path / "thermal_radiance" / folder_index)
                        slot.name = str(Path(slot.name).with_stem(frame_index).name)

                        # Mute every real output-file node except thermal_radiance so only
                        # the gray-body radiance EXR is written during this pass.
                        for _sp, _entry in self._outputs.items():
                            if _sp == "composites":
                                continue
                            _entry[0].mute = _sp != "thermal_radiance"

                        _thermal_state = thermal_shader.enter_thermal_scene(
                            self.scene,
                            radiance_scale=_thermal_armed["radiance_scale"],
                            assignment=self._thermal_assignment,
                        )
                        bpy.ops.render.render(animation=False, write_still=False)
                finally:
                    # Restore the thermal scene (if entered) and all node mute states to their
                    # pre-render originals, regardless of which render pass (if any) raised.
                    try:
                        if _thermal_state is not None:
                            from visionsim.simulate.heatsim import thermal_shader

                            thermal_shader.restore_scene(self.scene, _thermal_state)
                    finally:
                        _geometry_stack.close()
                        for _sp, _was_muted in _orig_mute.items():
                            self._outputs[_sp][0].mute = _was_muted

        # Before Blender 5.0 file output nodes ALWAYS appended the frame number
        # to the filename making our path incorrect, here we rename the file.
        # This does not apply to composites as they are not saved via a output file node.
        # See: https://projects.blender.org/blender/blender/issues/134920
        if bpy.app.version < (5, 0, 0):
            for subpath, path in paths.items():
                if subpath != "composites":
                    path.with_stem(f"{self.scene.frame_current:04}").rename(path)

        # Update databases with frame paths and camera info
        self._save_frame_metadata(frame)

    @require_initialized_service
    def exposed_render_frame(self, frame_number: int, allow_skips=True, dry_run=False) -> None:
        """Render one camera frame using the current scene state."""
        self.exposed_set_current_frame(frame_number)
        self.exposed_render_current_frame(allow_skips=allow_skips, dry_run=dry_run)

    @require_initialized_service
    def exposed_render_frames(
        self, frame_numbers: Iterable[int], allow_skips=True, dry_run=False, update_fn: UpdateFn | None = None
    ) -> None:
        """Render all requested frames and return associated transforms dictionary.

        Args:
            frame_numbers (Iterable[int]): frames to render.
            allow_skips (bool, optional): if true, blender will not re-render and overwrite existing frames.
                Applies to every selected output; the render is skipped only when all of them exist. Defaults to True.
            dry_run (bool, optional): if true, nothing will be rendered at all. Defaults to False.
            update_fn (UpdateFn, optional): callback function to track render progress. Will first be called with ``total`` kwarg,
                indicating number of steps to be taken, then will be called with ``advance=1`` at every step. Closely mirrors the
                `rich.Progress API <https://rich.readthedocs.io/en/stable/reference/progress.html#rich.progress.Progress.update>`_.
                Defaults to None.

        Raises:
            RuntimeError: raised if trying to render frames beyond blender's limits.
        """
        # Ensure frame_numbers is a list to find extrema
        frame_numbers = list(frame_numbers)

        # Set total number of steps
        if update_fn is not None:
            update_fn(total=len(frame_numbers))

        if not frame_numbers:
            return

        # Max number of frames is 1,048,574 as of Blender 3.4
        # See: https://docs.blender.org/manual/en/latest/advanced/limits.html
        if (frame_end := max(frame_numbers)) >= 1_048_574:
            raise RuntimeError(
                f"Blender cannot currently render more than 1,048,574 frames, yet requested you "
                f"requested {max(frame_numbers)} frames to be rendered. For more please see: "
                f"https://docs.blender.org/manual/en/latest/advanced/limits.html"
            )
        if (frame_start := min(frame_numbers)) < 0:
            raise RuntimeError("Cannot render frames at negative indices. You can try shifting keyframes.")

        # Warn if requested frames lie outside animation range
        if self._use_animation and (frame_start < self.scene.frame_start or self.scene.frame_end < frame_end):
            self.log.warning(
                f"Current animation starts at frame #{self.scene.frame_start} and ends at "
                f"#{self.scene.frame_end} (with step={self.scene.frame_step}), but you requested "
                f"some frames between #{frame_start} and to #{frame_end} to be rendered.\n"
            )

        ordered = sorted(frame_numbers)
        # include_thermal() sets _thermal_radiance; prepare_thermal/transient can
        # also require the per-frame path without registering a radiance output.
        has_thermal = (
            self._thermal_radiance is not None
            or self._thermal_transient is not None
            or self._thermal_atlas_plan is not None
        )
        if not dry_run and not has_thermal and len(ordered) > 1:
            # Batch only a single arithmetic run; mixed steps use the per-frame path.
            first_step = ordered[1] - ordered[0]
            is_contiguous = first_step > 0 and all(
                right - left == first_step for left, right in itertools.pairwise(ordered)
            )
            # Leave existing files to the per-frame path so its skip and metadata
            # semantics are preserved.
            skip_existing = allow_skips and (
                not self._outputs
                or any(
                    all(path.exists() for path in paths.values())
                    for paths in (self._frame_output_paths(frame) for frame in ordered)
                )
            )
            if is_contiguous and not skip_existing:
                self._warn_if_no_outputs()
                self._render_batch(ordered[0], ordered[-1], first_step, update_fn=update_fn)
                return

        # If we request to render frames outside the nominal animation range,
        # blender will just wrap around and go back to that range. As a workaround,
        # extend the animation range to it's maximum, even if we do not exceed it,
        # it will be restored at the end.
        scene_original_range = self.scene.frame_start, self.scene.frame_end
        self.scene.frame_start, self.scene.frame_end = 0, 1_048_574

        try:
            for frame_number in frame_numbers:
                self.exposed_render_frame(frame_number, allow_skips=allow_skips, dry_run=dry_run)
                if update_fn is not None:
                    update_fn(advance=1)
        finally:
            self.scene.frame_start, self.scene.frame_end = scene_original_range

    @require_initialized_service
    def exposed_render_animation(
        self,
        frame_start: int | None = None,
        frame_end: int | None = None,
        frame_step: int | None = None,
        allow_skips=True,
        dry_run=False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Determines frame range to render, sets camera positions and orientations, and renders all frames in animation range.

        Note: All frame start/end/step arguments are absolute quantities, applied after any keyframe moves.
              If the animation is from (1-100) and you've scaled it by calling :meth:`move_keyframes(scale=2.0) <exposed_move_keyframes>`
              then calling :meth:`render_animation(frame_start=1, frame_end=100) <exposed_render_animation>` will only render half of the animation.
              By default the whole animation will render when no start/end and step values are set.

        Args:
            frame_start (int, optional): Starting index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_end (int, optional): Ending index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_step (int, optional): Skip every nth frame. Defaults to None, meaning value from ``.blend`` file.
            allow_skips (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            dry_run (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            update_fn (UpdateFn, optional): Same as :meth:`render_frames <exposed_render_frames>`.

        Raises:
            ValueError: raised if scene and camera are entirely static.
        """
        frame_start = self.scene.frame_start if frame_start is None else frame_start
        frame_end = self.scene.frame_end if frame_end is None else frame_end
        frame_step = self.scene.frame_step if frame_step is None else frame_step
        frame_range = range(frame_start, frame_end + 1, frame_step)

        if not self._use_animation:
            raise ValueError(
                "Animations are disabled, scene will be entirely static. "
                "To instead render a single frame, use `render_frame`."
            )
        elif all(p.animation_data is None for p in self.get_parents(self.camera)) and self.camera.animation_data is None:
            self.log.warning("Active camera nor it's parents are animated, camera will be static.")

        self.exposed_render_frames(frame_range, allow_skips=allow_skips, dry_run=dry_run, update_fn=update_fn)

    @require_initialized_service
    def exposed_render_playblast(
        self,
        frame_start: int | None = None,
        frame_end: int | None = None,
        frame_step: int | None = None,
        video: bool = True,
        allow_skips=True,
        dry_run=False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Render a fast preview of the animation using Blender's viewport/OpenGL renderer.

        This uses :meth:`bpy.ops.render.opengl <bpy.ops.render.opengl>` in animation mode, which reuses
        whatever viewport engine, shading and anti-aliasing settings are configured in the blend-file
        (these are NOT affected by :class:`RenderConfig <visionsim.simulate.config.RenderConfig>`).
        Output is written to a dedicated ``playblast/`` directory, separate from any ground truth outputs.

        Note: All frame start/end/step arguments are absolute quantities, applied after any keyframe moves.
              By default the whole animation will render when no start/end and step values are set.
        Note: This does NOT restore the context it was called in. Like the other render methods, the scene
              is mutated in place (frame range, render filepath, image/file format and registered outputs).
              Reopen the blend-file if you need to reset these attributes.

        Args:
            frame_start (int, optional): Starting index (inclusive) of frames to render as seen in blender.
                Defaults to None, meaning value from ``.blend`` file.
            frame_end (int, optional): Ending index (inclusive) of frames to render as seen in blender.
                Defaults to None, meaning value from ``.blend`` file.
            frame_step (int, optional): Skip every nth frame. Defaults to None, meaning value from ``.blend`` file.
            video (bool, optional): If true, encode the preview as a single video file (``playblast/playblast.mp4``).
                If false, save a sequence of PNG images (``playblast/0001.png``, ...) along with a ``playblast/transforms.db``
                metadata database. Defaults to True.
            allow_skips (bool, optional): If true, skip rendering when the output already exists. Defaults to True.
            dry_run (bool, optional): If true, nothing will be rendered at all. Defaults to False.
            update_fn (UpdateFn, optional): Same as :meth:`render_frames <exposed_render_frames>`.

        Raises:
            RuntimeError: raised if the running Blender version is too old to support this feature, or if
                there is no window/3D-viewport context available (eg: Blender is running in background mode).
            ValueError: raised if scene and camera are entirely static.
        """
        if bpy.app.version < (4, 2, 0):
            raise RuntimeError(
                f"Playblast rendering requires Blender >= 4.2, found {'.'.join(map(str, bpy.app.version))}."
            )
        if self.camera.data.type == "PANO":
            raise RuntimeError(
                "Playblast uses Blender's OpenGL viewport renderer, which does not support "
                "panoramic cameras. Render with Cycles or EEVEE 5.3+ instead."
            )

        frame_start = self.scene.frame_start if frame_start is None else frame_start
        frame_end = self.scene.frame_end if frame_end is None else frame_end
        frame_step = self.scene.frame_step if frame_step is None else frame_step
        frames = range(frame_start, frame_end + 1, frame_step)

        if not self._use_animation:
            raise ValueError(
                "Animations are disabled, scene will be entirely static. "
                "To instead render a single frame, use `render_frame`."
            )
        elif all(p.animation_data is None for p in self.get_parents(self.camera)) and self.camera.animation_data is None:
            self.log.warning("Active camera nor it's parents are animated, camera will be static.")

        # Viewport rendering has no notion of ground truth output nodes, reset any registered outputs.
        self._outputs = {}

        blasts = self.root_path / "playblast"
        blasts.mkdir(parents=True, exist_ok=True)
        # Narrow the scene range to the frames actually rendered: when `frame_step` doesn't evenly
        # divide the range, the last rendered frame is before `frame_end` (eg: range(1, 101, 7)[-1] is 99).
        self.scene.frame_start, self.scene.frame_end, self.scene.frame_step = min(frames), max(frames), frame_step

        if video:
            output_path = (blasts / "playblast").with_suffix(".mp4")
            # Blender 5 gates video output behind `media_type`: `file_format` rejects "FFMPEG"
            #   until the media type is switched to "VIDEO". Older versions have no such property.
            if bpy.app.version >= (5, 0, 0):
                self.scene.render.image_settings.media_type = "VIDEO"
            self.scene.render.image_settings.file_format = "FFMPEG"
            self.scene.render.ffmpeg.format = "MPEG4"
            # Note: keep the `.mp4` extension in the filepath, otherwise Blender appends the
            #   frame range to the filename (eg: `playblast0010-0014.mp4`).
            self.scene.render.filepath = str(output_path)
            skip = allow_skips and output_path.exists()
        else:
            if bpy.app.version >= (5, 0, 0):
                self.scene.render.image_settings.media_type = "IMAGE"
            self.scene.render.image_settings.file_format = "PNG"
            skip = allow_skips and all(
                (blasts / f"{f // ITEMS_PER_SUBFOLDER:04}" / f"{f % ITEMS_PER_SUBFOLDER:0{INDEX_PADDING}}.png").exists()
                for f in frames
            )

            # Register a database-only output (no compositor node is involved in viewport renders),
            # mirroring `register_output_type` so `_save_metadata` can persist camera info.
            if (db_path := blasts / "transforms.db").exists():
                self.log.info(f"Database at {db_path} already exists, overwriting...")
                db_path.unlink()
            self._outputs["playblast"] = (None, None, _sqlite_database(db_path), {})

        # Render, letting any error (e.g. no GL context, missing ffmpeg) propagate from Blender itself.
        # Viewport rendering needs a live window/3D-viewport context, which is invalidated by loading
        # the blend-file; supply it explicitly.
        if not (dry_run or skip):
            windows = bpy.context.window_manager.windows
            if bpy.app.background or not windows:
                raise RuntimeError(
                    "Playblast rendering requires a headful (non-background) Blender instance with a window."
                )

            # Search every window/area/region for a 3D viewport; any one of them will do.
            window = area = region = None
            for w in windows:
                for a in w.screen.areas:
                    if a.type != "VIEW_3D":
                        continue
                    for r in a.regions:
                        if r.type == "WINDOW":
                            window, area, region = w, a, r
                            break
                    if region:
                        break
                if region:
                    break

            if region is None:
                raise RuntimeError(
                    "Playblast rendering requires a 3D viewport (VIEW_3D area with a WINDOW region) "
                    "in one of the open windows, but none was found."
                )

            with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region):
                if video:
                    bpy.ops.render.opengl(animation=True, view_context=False)
                else:
                    # Write each frame to its final path so an interrupted run leaves no staging files.
                    for frame in frames:
                        folder = f"{frame // ITEMS_PER_SUBFOLDER:04}"
                        index = f"{frame % ITEMS_PER_SUBFOLDER:0{INDEX_PADDING}}"
                        (blasts / folder).mkdir(parents=True, exist_ok=True)
                        self.scene.frame_set(frame)
                        self.scene.render.filepath = str(blasts / folder / index)
                        bpy.ops.render.opengl(write_still=True, view_context=False)

        if not video:
            for frame in frames:
                self.exposed_set_current_frame(frame)
                self._save_metadata(
                    paths={
                        "playblast": Path(f"{frame // ITEMS_PER_SUBFOLDER:04}")
                        / f"{frame % ITEMS_PER_SUBFOLDER:0{INDEX_PADDING}}.png"
                    },
                    transform_matrix=self.exposed_camera_extrinsics().tolist(),
                    camera_info=self.exposed_camera_info(),
                    index=frame,
                )

        if update_fn is not None:
            update_fn(total=len(frames))
            for _ in frames:
                update_fn(advance=1)

    @require_initialized_service
    def exposed_save_file(self, path: str | os.PathLike) -> None:
        """Save the opened blender file. This is useful for introspecting the state of the compositor/scene/etc.

        Args:
            path (str | os.PathLike): path where to save blendfile.

        Raises:
            ValueError: raised if file already exists.
        """
        if (path := Path(str(path)).resolve()) == Path(str(self.blend_file)).resolve():
            raise ValueError("Cannot overwrite currently loaded blend-file!")

        self.log.info(f"Saving scene to {path}...")
        path.parent.mkdir(exist_ok=True, parents=True)
        current_persistent = self.scene.render.use_persistent_data
        try:
            if self._persistent_data_before_thermal is not None:
                self.scene.render.use_persistent_data = self._persistent_data_before_thermal
            from visionsim.simulate.heatsim.adapter import use_atlas_geometry

            with use_atlas_geometry(self.scene, self._thermal_atlas_plan):
                bpy.ops.wm.save_as_mainfile(filepath=str(path))
        finally:
            self.scene.render.use_persistent_data = current_persistent


class BlenderClient:
    """Client-side API to interact with blender and render novel views.

    The :class:`BlenderClient` is responsible for communicating with (and potentially spawning)
    separate :class:`BlenderServer`s that will actually perform the rendering via a :class:`BlenderService`.

    The client acts as a context manager, it will connect to it's server when the context is
    entered and cleanly disconnect and close the connection in case of errors or when exiting
    the with-block.

    Many useful methods to interact with blender are provided, such as
    :meth:`set_resolution <BlenderService.exposed_set_resolution>` or
    :meth:`render_animation <BlenderService.exposed_render_animation>`.
    These methods are dynamically generated when the client connects to
    the server. Available methods are directly inherited from :class:`BlenderService`
    (or whichever service the server is exposing), specifically any service method
    starting with ``exposed_`` will be accessible to the client at runtime.
    For example, ``BlenderClient.include_depths`` is a remote procedure call
    to :meth:`BlenderService.exposed_include_depths`.
    """

    def __init__(self, addr: tuple[str, int], timeout: float = 10.0) -> None:
        """Initialize a client with known address of server.
        Note: Using :meth:`auto_connect` or :meth:`spawn` is often more convenient.

        Args:
            addr (tuple[str, int]): Connection tuple containing the hostname and port
            timeout (float, optional): Maximum time in seconds the client will attempt
                to connect to the server for before an error is thrown. Only used when
                entering context manager. Defaults to 10 seconds.
        """
        self.addr: tuple[str, int] = addr
        self.conn: rpyc.Connection | None = None
        self.awaitable: rpyc.AsyncResult | None = None
        self.process: subprocess.Popen | None = None
        self.timeout: float = timeout

    @classmethod
    def auto_connect(cls, timeout: float = 10.0) -> Self:
        """Automatically connect to available server.

        Use :meth:`BlenderServer.discover` to find available server within ``timeout``.

        Note: This doesn't actually connect to the server instance, the connection happens
            when the context manager is entered. This simply creates a client instance with
            the connection settings (i.e: hostname, port) of an existing server. The connection
            might still fail when entering the with-block.

        Args:
            timeout (float, optional): try to discover server instance for ``timeout``
                (in seconds) before giving up. Defaults to 10.0 seconds.

        Raises:
            TimeoutError: raise if unable to discover server in ``timeout`` seconds.

        Returns:
            Self: client instance initialized with connection settings of existing server.
        """
        start = time.time()

        while True:
            if (time.time() - start) > timeout:
                raise TimeoutError("Unable to discover server in alloted time.")
            if conns := set(BlenderServer.discover()):
                break
            time.sleep(0.1)
        return cls(conns.pop())

    @classmethod
    @contextmanager
    def spawn(
        cls,
        timeout: float = 0.0,
        log: str | os.PathLike | FILE | tuple[FILE, FILE] = subprocess.DEVNULL,
        autoexec: bool = False,
        executable: str | os.PathLike | None = None,
        service: str | None = None,
        background: bool = True,
        factory_startup: bool = False,
        env: dict[str, str] | None = None,
    ) -> Generator[Self]:
        """Spawn and connect to a blender server.
        The spawned process is accessible through the client's ``process`` attribute.

        Args:
            timeout (float, optional): wait up to ``timeout`` seconds for each spawned server to accept
                connections on its reserved port before giving up. Zero (the default) skips the wait and
                yields immediately, even if a server is not yet ready to accept incoming connections; the
                client connecting to it is expected to retry.
            log (str | os.PathLike | FILE | tuple[FILE, FILE], optional): path to log directory, file handle,
                descriptor or tuple thereof. Stdout and stderr will be captured and saved if supplied.
                Defaults to subprocess.DEVNULL for both stdout/stderr.
            autoexec (bool, optional): if true, allow execution of any embedded python scripts within blender.
                For more, see blender's CLI documentation. Defaults to False.
            executable (str | os.PathLike | None, optional): path to Blender's executable. Defaults to looking
                for blender on $PATH, but is useful when targeting a specific blender install, or when it's installed
                via a package manager such as flatpak. Setting it to "flatpak run --die-with-parent org.blender.Blender"
                might be required when using flatpaks. Defaults to None (system PATH).
            service (str | None, optional): path of the :class:`BlenderService` subclass the spawned server
                should expose, either dotted (``module:ClassName``) or a ``/path/to/service.py:ClassName``
                file. Defaults to None (the base :class:`BlenderService`).
            background (bool, optional): if true, spawn blender in background mode (``-b``). Background mode
                has no OpenGL context, so viewport renders (playblasts) require ``background=False``, which
                also requires a display. Defaults to True.
            factory_startup (bool, optional): if true, pass ``--factory-startup`` so the run ignores the
                machine's blender preferences and startup file. Defaults to False.
            env (dict[str, str] | None, optional): extra environment variables for the spawned blender,
                such as ``PYTHONPATH``. Merged over the parent's ``os.environ``, which is inherited by
                default. Defaults to None.

        Yields:
            Generator[Self]: the connected client
        """
        with (
            BlenderServer.spawn(
                jobs=1,
                timeout=timeout,
                log=log,
                autoexec=autoexec,
                executable=executable,
                service=service,
                background=background,
                factory_startup=factory_startup,
                env=env,
            ) as (
                procs,
                conns,
            ),
            cls(conns.pop()) as client,
        ):
            client.process = procs[0]
            yield client
            client.process = None

    @require_connected_client
    def render_animation_async(self, *args, **kwargs) -> rpyc.AsyncResult:
        """Asynchronously call :meth:`render_animation <BlenderService.exposed_render_animation>`
        and return an rpyc.AsyncResult.

        Args:
            *args: Same as :meth:`BlenderService.exposed_render_animation`
            *kwargs: Same as :meth:`BlenderService.exposed_render_animation`

        Returns:
            rpyc.AsyncResult: Result encapsulating the return value of ``render_animation``.
                After ``wait``ing for the render to finish, it can be accessed using
                the ``.value`` attribute.
        """
        self.conn = cast(rpyc.Connection, self.conn)
        render_animation_async = rpyc.async_(self.conn.root.render_animation)
        async_result = render_animation_async(*args, **kwargs)
        self.awaitable = async_result
        async_result.add_callback(lambda _: setattr(self, "awaitables", None))
        return async_result

    @require_connected_client
    def render_frames_async(self, *args, **kwargs) -> rpyc.AsyncResult:
        """Asynchronously call :meth:`render_frames <BlenderService.exposed_render_frames>`
        and return an rpyc.AsyncResult.

        Args:
            *args: Same as :meth:`BlenderService.exposed_render_frames`
            *kwargs: Same as :meth:`BlenderService.exposed_render_frames`

        Returns:
            rpyc.AsyncResult: Result encapsulating the return value of ``render_frames``.
                After ``wait``ing for the render to finish, it can be accessed using
                the ``.value`` attribute.
        """
        self.conn = cast(rpyc.Connection, self.conn)
        render_frames_async = rpyc.async_(self.conn.root.render_frames)
        async_result = render_frames_async(*args, **kwargs)
        self.awaitable = async_result
        async_result.add_callback(lambda _: setattr(self, "awaitables", None))
        return async_result

    @require_connected_client
    def render_playblast_async(self, *args, **kwargs) -> rpyc.AsyncResult:
        """Asynchronously call :meth:`render_playblast <BlenderService.exposed_render_playblast>`
        and return an rpyc.AsyncResult.

        Args:
            *args: Same as :meth:`BlenderService.exposed_render_playblast`
            *kwargs: Same as :meth:`BlenderService.exposed_render_playblast`

        Returns:
            rpyc.AsyncResult: Result encapsulating the return value of ``render_playblast``.
                After ``wait``ing for the render to finish, it can be accessed using
                the ``.value`` attribute.
        """
        self.conn = cast(rpyc.Connection, self.conn)
        render_playblast_async = rpyc.async_(self.conn.root.render_playblast)
        async_result = render_playblast_async(*args, **kwargs)
        self.awaitable = async_result
        async_result.add_callback(lambda _: setattr(self, "awaitables", None))
        return async_result

    def wait(self) -> None:
        """Block and await any async results."""
        if self.awaitable:
            self.awaitable.wait()

    def __enter__(self) -> Self:
        """Connect to the render server via a context manager.

        Raises:
            TimeoutError: raised if unable to connect to server in time.
        """
        # Loop until we connect or timeout
        start = time.time()

        while True:
            try:
                self.conn = rpyc.connect(*self.addr, config={"sync_request_timeout": -1, "allow_all_attrs": True})
                break
            except ConnectionRefusedError:
                pass

            if (time.time() - start) > self.timeout:
                raise TimeoutError("Unable to connect to server in alloted time.")
            time.sleep(0.1)

        # Setup default logger for client, otherwise warnings
        # in the render service won't propagate to the client
        logger = logging.getLogger(__name__ + str(self.addr))
        logger.setLevel(logging.INFO)
        self.with_logger(logger)
        return self

    def common_animation_range(self) -> range:
        """Get the animation range of this client as range(start, end+1, step).

        Returns:
            range: Range of frames in animation.
        """
        start, end, step = self.animation_range_tuple()
        return range(start, end + 1, step)

    def __getattr__(self, name: str) -> rpyc.BaseNetref:
        """Retrieve remote attribute if client is connected.
        This will be called when local attribute is not found.

        Args:
            name (str): Name of attribute.

        Raises:
            AttributeError: raised if attribute is not found.

        Returns:
            rpyc.BaseNetref: remote proxy object.
        """
        # Spoof all `exposed_` methods from the service
        if self.conn is not None and EXPOSED_PREFIX + name in dir(self.conn.root):
            return getattr(self.conn.root, EXPOSED_PREFIX + name)
        raise AttributeError

    def __exit__(
        self, type: type[BaseException] | None, value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Disconnect to the render server via a context manager.

        Args:
            type (type[BaseException] | None): Type of exception that was caught, if any.
            value (BaseException | None): Value of exception if any.
            traceback (TracebackType | None): Traceback of exception if any.
        """
        if self.conn is not None:
            self.conn.close()


class BlenderClients(tuple):
    """Collection of :class:`BlenderClient` instances.

    Most methods in this class simply call the equivalent method of each client, that is,
    calling ``clients.set_resolution`` is equivalent to calling :meth:`set_resolution <BlenderService.exposed_set_resolution>`
    for each client in clients. Some special methods, namely the :meth:`render_frames` and :meth:`render_animation`
    methods will instead distribute the rendering load to all clients.

    Finally, entering each client's context-manager, and closing each client connection
    is ensured by using this class' context-manager.
    """

    def __new__(cls, *objs: Iterator[BlenderClient | tuple[str, int]]) -> Self:
        """Create a new instance from iterable of clients, or their connection settings.

        Args:
            *objs (Iterator[BlenderClient | tuple[str, int]]): :class:`BlenderClient` instances or their hostnames and ports.

        Raises:
            TypeError: raised when input objects are of incorrect type.
        """
        clients = [BlenderClient(o) if isinstance(o, tuple) else o for o in objs]
        if not all(isinstance(o, BlenderClient) for o in clients):
            raise TypeError("'BlenderClients' can only contain 'BlenderClient' instances or their hostnames and ports.")
        return super().__new__(cls, clients)

    def __init__(self, *objs) -> None:
        """Initialize collection of :class:`BlenderClient` from iterable of clients, or their connection settings.

        Args:
            *objs (Iterator[BlenderClient | tuple[str, int]]): :class:`BlenderClient` instances or their hostnames and ports.
        """
        # Note: At this point the tuple is already initialized because of __new__, i.e: objs == list(self)
        # Not sure why mypy can't resolve the following...
        self.stack: ExitStack = ExitStack()

    def _method_dispatch_factory(self, name: str, method: Callable) -> Callable:
        @functools.wraps(method)
        def inner(*args, **kwargs):
            # Call method for each client, collect results into tuple
            retval = tuple(getattr(client, name)(*args, **kwargs) for client in self)
            return None if all(i is None for i in retval) else retval

        return inner

    def __getattr__(self, name: str) -> Callable[..., Any]:
        """Dispatch a remote service method across the connected clients.

        Names resolve against :class:`BlenderService` so an unconnected client list still
        offers the standard API; the connected servers answer for anything else, such as the
        ``exposed_`` methods a service passed to :meth:`spawn` adds.

        Args:
            name (str): Name of the method, without the ``exposed_`` prefix.

        Raises:
            AttributeError: raised if no connected service exposes the method.

        Returns:
            Callable[..., Any]: Function calling the method on every connected client.
        """
        method: Any = getattr(BlenderService, EXPOSED_PREFIX + name, None)
        if method is None:
            connected = next((client for client in self if client.conn is not None), None)
            if connected is None or EXPOSED_PREFIX + name not in dir(connected.conn.root):
                raise AttributeError(name)
            method = getattr(connected.conn.root, EXPOSED_PREFIX + name)
        return self._method_dispatch_factory(name, method)

    def __enter__(self) -> Self:
        """Connect all clients to their render servers via a context manager.

        Raises:
            TimeoutError: raised if unable to connect to servers in time.
        """
        self.stack.__enter__()
        for client in self:
            # Enter each client's context, connecting them all to servers
            self.stack.enter_context(client)

        return self

    def __exit__(
        self,
        type: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Disconnect from each render server via a context manager.

        Args:
            type (type[BaseException] | None): Type of exception that was caught, if any.
            value (BaseException | None): Value of exception if any.
            traceback (TracebackType | None): Traceback of exception if any.
        """
        self.stack.__exit__(type, value, traceback)

    @classmethod
    @contextmanager
    def spawn(
        cls,
        jobs: int = 1,
        timeout: float = 0.0,
        log: str | os.PathLike | FILE | tuple[FILE, FILE] = subprocess.DEVNULL,
        autoexec: bool = False,
        executable: str | os.PathLike | None = None,
        service: str | None = None,
        background: bool = True,
        factory_startup: bool = False,
        env: dict[str, str] | None = None,
    ) -> Generator[Self]:
        """Spawn and connect to one or more blender servers.
        The spawned processes are accessible through the client's ``process`` attribute.

        Args:
            jobs (int, optional): number of jobs to spawn. Defaults to 1.
            timeout (float, optional): wait up to ``timeout`` seconds for each spawned server to accept
                connections on its reserved port before giving up. Zero (the default) skips the wait and
                yields immediately, even if a server is not yet ready to accept incoming connections; the
                client connecting to it is expected to retry.
            log (str | os.PathLike | FILE | tuple[FILE, FILE], optional): path to log directory, file handle,
                descriptor or tuple thereof. Stdout and stderr will be captured and saved if supplied.
                Defaults to subprocess.DEVNULL for both stdout/stderr.
            autoexec (bool, optional): if true, allow execution of any embedded python scripts within blender.
                For more, see blender's CLI documentation. Defaults to False.
            executable (str | os.PathLike | None, optional): path to Blender's executable. Defaults to looking
                for blender on $PATH, but is useful when targeting a specific blender install, or when it's installed
                via a package manager such as flatpak. Setting it to "flatpak run --die-with-parent org.blender.Blender"
                might be required when using flatpaks. Defaults to None (system PATH).
            service (str | None, optional): path of the :class:`BlenderService` subclass the spawned server
                should expose, either dotted (``module:ClassName``) or a ``/path/to/service.py:ClassName``
                file. Defaults to None (the base :class:`BlenderService`).
            background (bool, optional): if true, spawn blender instances in background mode (``-b``). Background
                mode has no OpenGL context, so viewport renders (playblasts) require ``background=False``, which
                also requires a display. Defaults to True.
            factory_startup (bool, optional): if true, pass ``--factory-startup`` so the run ignores the
                machine's blender preferences and startup file. Defaults to False.
            env (dict[str, str] | None, optional): extra environment variables for the spawned blender
                instances, such as ``PYTHONPATH``. Merged over the parent's ``os.environ``, which is
                inherited by default. Defaults to None.

        Yields:
            Generator[Self]: the connected clients
        """
        with (
            BlenderServer.spawn(
                jobs=jobs,
                timeout=timeout,
                log=log,
                autoexec=autoexec,
                executable=executable,
                service=service,
                background=background,
                factory_startup=factory_startup,
                env=env,
            ) as (procs, conns),
            cls(*conns) as clients,
        ):
            for client, p in zip(clients, procs):
                client.process = p

            yield clients

            for client in clients:
                client.process = None

    @contextmanager
    @staticmethod
    def pool(
        jobs: int = 1,
        timeout: float = 0.0,
        log: str | os.PathLike | FILE | tuple[FILE, FILE] = subprocess.DEVNULL,
        autoexec: bool = False,
        executable: str | os.PathLike | None = None,
        service: str | None = None,
        background: bool = True,
        factory_startup: bool = False,
        env: dict[str, str] | None = None,
        conns: list[tuple[str, int]] | None = None,
    ) -> Generator[multiprocess.Pool]:
        """Spawns a multiprocessing-like worker pool, each with their own :class:`BlenderClient` instance.
        The function supplied to pool.map/imap/starmap and their async variants will be automagically
        passed a client instance as their first argument that they can use for rendering.

        Example:
            .. code-block:: python

                def render(client, blend_file):
                    root = Path("renders") / Path(blend_file).stem
                    client.initialize(blend_file, root)
                    client.render_animation()

                if __name__ == "__main__":
                    with BlenderClients.pool(2) as pool:
                        pool.map(render, ["monkey.blend", "cube.blend", "metaballs.blend"])

        Note:
            Here we use ``multiprocess`` instead of the builtin multiprocessing library to take
            advantage of the more advanced dill serialization (as opposed to the standard pickling).

        Args:
            jobs (int, optional): number of jobs to spawn. Defaults to 1.
            timeout (float, optional): wait up to ``timeout`` seconds for each spawned server to accept
                connections on its reserved port before giving up. Zero (the default) skips the wait and
                yields immediately, even if a server is not yet ready to accept incoming connections; the
                client connecting to it is expected to retry.
            log (str | os.PathLike | FILE | tuple[FILE, FILE], optional): path to log directory, file handle,
                descriptor or tuple thereof. Stdout and stderr will be captured and saved if supplied.
                Defaults to subprocess.DEVNULL for both stdout/stderr.
            autoexec (bool, optional): if true, allow execution of any embedded python scripts within blender.
                For more, see blender's CLI documentation. Defaults to False.
            executable (str | os.PathLike | None, optional): path to Blender's executable. Defaults to looking
                for blender on $PATH, but is useful when targeting a specific blender install, or when it's installed
                via a package manager such as flatpak. Setting it to "flatpak run --die-with-parent org.blender.Blender"
                might be required when using flatpaks. Defaults to None (system PATH).
            service (str | None, optional): path of the :class:`BlenderService` subclass each spawned
                server should expose, either dotted (``module:ClassName``) or a ``/path/to/service.py:ClassName``
                file. Defaults to None (the base :class:`BlenderService`).
            background (bool, optional): if true, spawn blender instances in background mode (``-b``). Background
                mode has no OpenGL context, so viewport renders (playblasts) require ``background=False``, which
                also requires a display. Defaults to True.
            factory_startup (bool, optional): if true, pass ``--factory-startup`` so the runs ignore the
                machine's blender preferences and startup file. Defaults to False.
            env (dict[str, str] | None, optional): extra environment variables for the spawned blender
                instances, such as ``PYTHONPATH``. Merged over the parent's ``os.environ``, which is
                inherited by default. Defaults to None.
            conns: List of connection tuples containing the hostnames and ports of existing servers.
                If specified, the pool will use these servers (and ``jobs`` and other spawn arguments will
                be ignored) instead of spawning new ones.

        Yields:
            Generator[multiprocess.Pool]: A ``multiprocess.Pool`` instance which has had it's applicator methods
                (map/imap/starmap/etc) monkey-patched to inject a client instance as first argument.
        """
        # Note import here as this is a dependency only on the client-side
        import multiprocess
        import multiprocess.pool

        def inject_client(func, conns):
            # Note: Usually it's good practice to add `@functools.wraps(func)`
            # here, but it makes dill freak out with a rather cryptic
            # "disallowed for security reasons" error... Works fine otherwise.
            def inner(*args, **kwargs):
                conn = conns.get()

                try:
                    with BlenderClient(conn) as client:
                        retval = func(client, *args, **kwargs)
                finally:
                    conns.put(conn)
                return retval

            return inner

        def modify_applicator(applicator, conns):
            @functools.wraps(applicator)
            def inner(func, *args, **kwargs):
                func = inject_client(func, conns)
                return applicator(func, *args, **kwargs)

            return inner

        context_manager = (
            BlenderServer.spawn(
                jobs=jobs,
                timeout=timeout,
                log=log,
                autoexec=autoexec,
                executable=executable,
                service=service,
                background=background,
                factory_startup=factory_startup,
                env=env,
            )
            if conns is None
            else nullcontext(enter_result=(None, conns))
        )

        with multiprocess.Manager() as manager, context_manager as (_, connections):
            q = manager.Queue()

            for conn in connections:
                q.put(conn)

            with multiprocess.Pool(len(connections)) as pool:
                for name, method in inspect.getmembers(pool, predicate=inspect.ismethod):
                    params = list(inspect.signature(method).parameters.keys())

                    # Get all map/starmap/apply/etc variants
                    if not name.startswith("_") and next(iter(params), None) == "func":
                        setattr(pool, name, modify_applicator(method, q))
                yield pool

    @require_connected_clients
    def common_animation_range(self) -> range:
        """Get animation range shared by all clients as range(start, end+1, step).

        Raises:
            RuntimeError: animation ranges for all clients are expected to be the same.

        Returns:
            range: Range of frames in animation.
        """
        start, end, step = self.common_animation_range_tuple()
        return range(start, end + 1, step)

    @require_connected_clients
    def common_animation_range_tuple(self) -> tuple[int, int, int]:
        """Get animation range shared by all clients as a tuple of (start, end, step).

        Raises:
            RuntimeError: animation ranges for all clients are expected to be the same.

        Returns:
            tuple[int, int, int]: Frame start, end, and step of animation.
        """
        if len(ranges := set(self.animation_range_tuple())) != 1:  # type: ignore
            raise RuntimeError("Found different animation ranges. All connected servers should be in the same state.")
        return ranges.pop()

    @require_connected_clients
    def render_frames(
        self,
        frame_numbers: Collection[int],
        allow_skips: bool = True,
        dry_run: bool = False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Render all requested frames by distributing workload across connected clients and return associated transforms dictionary.

        Warning:
            Assumes all clients are initialized in the same manner, that is, to the same blendfile, with the same animation range,
            render settings, etc.

        Args:
            frame_numbers (Collection[int]): frames to render.
            allow_skips (bool, optional): if true, blender will not re-render and overwrite existing frames.
                Applies to every selected output; the render is skipped only when all of them exist. Defaults to True.
            dry_run (bool, optional): if true, nothing will be rendered at all. Defaults to False.
            update_fn (UpdateFn, optional): callback function to track render progress. Will first be called with ``total`` kwarg,
                indicating number of steps to be taken, then will be called with ``advance=1`` at every step. Closely mirrors the
                `rich.Progress API <https://rich.readthedocs.io/en/stable/reference/progress.html#rich.progress.Progress.update>`_.
                Defaults to None.

        Raises:
            RuntimeError: raised if trying to render frames beyond blender's limits.
        """
        # An empty client collection has nothing to render; divmod would divide by zero.
        if not self:
            return

        # Set total number of steps, disable updates of total from child processes
        def ignore_total(*args, total=None, **kwargs):
            if update_fn is not None:
                return update_fn(*args, **kwargs)

        if update_fn is not None:
            update_fn(total=len(frame_numbers))

        # Contiguous balanced chunks let each client batch without rendering
        # alternating frames.
        frames = list(frame_numbers)
        chunk_size, remainder = divmod(len(frames), len(self))
        start = 0
        for index, client in enumerate(self):
            end = start + chunk_size + int(index < remainder)
            if end > start:
                client.render_frames_async(
                    frames[start:end], allow_skips=allow_skips, dry_run=dry_run, update_fn=ignore_total
                )
            start = end

        # Important: wait for all async renders to finish
        self.wait()

    @require_connected_clients
    def render_animation(
        self,
        frame_start: int | None = None,
        frame_end: int | None = None,
        frame_step: int | None = None,
        allow_skips=True,
        dry_run=False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Determines frame range to render, sets camera positions and orientations, and renders all frames in animation range by distributing
        workload onto all connected clients.

        Note: All frame start/end/step arguments are absolute quantities, applied after any keyframe moves.
              If the animation is from (1-100) and you've scaled it by calling :meth:`move_keyframes(scale=2.0) <exposed_move_keyframes>`
              then calling :meth:`render_animation(frame_start=1, frame_end=100) <exposed_render_animation>` will only render half of the animation.
              By default the whole animation will render when no start/end and step values are set.

        Args:
            frame_start (int, optional): Starting index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_end (int, optional): Ending index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_step (int, optional): Skip every nth frame. Defaults to None, meaning value from ``.blend`` file.
            allow_skips (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            dry_run (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            update_fn (UpdateFn, optional): Same as :meth:`render_frames <exposed_render_frames>`.

        Raises:
            ValueError: raised if scene and camera are entirely static.
        """
        start, end, step = self.common_animation_range_tuple()
        frame_start = start if frame_start is None else frame_start
        frame_end = end if frame_end is None else frame_end
        frame_step = step if frame_step is None else frame_step
        frame_range = range(frame_start, frame_end + 1, frame_step)

        self.render_frames(frame_range, allow_skips=allow_skips, dry_run=dry_run, update_fn=update_fn)

    @require_connected_clients
    def save_file(self, path: str | os.PathLike) -> None:
        """Save opened blender file. This is useful for introspecting the state of the compositor/scene/etc.

        Note: Only saves file once (from a single connected client), assumes all clients have
            been initialized in the same manner.

        Args:
            path (str | os.PathLike): path where to save blendfile.

        Raises:
            ValueError: raised if file already exists.
        """
        client, *_ = self
        client.save_file(path)

    def wait(self) -> None:
        """Wait for all clients at once."""
        awaitables = [client.awaitable for client in self if client.awaitable is not None]

        while awaitables:
            awaitables = [a for a in awaitables if a._waiting()]

            for awaitable in awaitables:
                # Here we query the property `awaitable.ready` which enables
                # the underlying connection to poll and serve any incoming events.
                # Roughly equivalent to the following (but does not rely on private API):
                #     awaitable._conn.serve(awaitable._ttl, waiting=awaitable._waiting)
                _ = awaitable.ready


if __name__ == "__main__":
    if bpy is None:
        sys.exit()

    if bpy.app.version < (3, 6, 0):
        raise RuntimeError("Please use newer blender version, at least 3.6.")

    # Get script specific arguments
    try:
        index = sys.argv.index("--") + 1
    except ValueError:
        index = len(sys.argv)

    parser = argparse.ArgumentParser("Startup a BlenderServer on a given port.")
    parser.add_argument("-p", "--port", type=int, default=0)
    parser.add_argument(
        "-s",
        "--service",
        type=str,
        default="visionsim.simulate.blender:BlenderService",
        help="Path of the BlenderService subclass to expose, dotted 'module:ClassName' "
        "or a '/path/to/service.py:ClassName' file.",
    )
    args, unknown = parser.parse_known_args(sys.argv[index:])

    # Executed as a script, this module is "__main__"; importing it again by its canonical
    # name would define a second, distinct BlenderService, so a subclass defined against
    # the canonical module would fail the issubclass check below. Alias the running module
    # unconditionally (not setdefault: if something already imported the canonical name,
    # setdefault is a no-op and the dual-class failure returns).
    sys.modules["visionsim.simulate.blender"] = sys.modules["__main__"]

    # Split on the last colon: a Windows file spec is ``C:\...\service.py:Class``.
    where, _, class_name = args.service.rpartition(":")

    if where.endswith(".py"):
        # Run the file as a script: importing it would execute each parent package's
        # __init__ inside blender's python, which commonly lacks their dependencies.
        spec = importlib.util.spec_from_file_location("_blender_service", where)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load BlenderService from file: {where}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["_blender_service"] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)

    service_cls = getattr(module, class_name)

    server = BlenderServer(service=service_cls, port=args.port)
    server.start()
