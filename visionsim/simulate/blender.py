from __future__ import annotations

import argparse
import functools
import importlib
import importlib.util
import inspect
import logging
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, closing, contextmanager, nullcontext
from multiprocessing import Process
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import rpyc  # type: ignore
import rpyc.utils.registry  # type: ignore
import rpyc.utils.server  # type: ignore

from visionsim.simulate.common import (
    COLOR_MODE_CHANNELS,
    EXPOSED_PREFIX,
    FORMATS,
    INDEX_PADDING,
    ITEMS_PER_SUBFOLDER,
    server_log,
)
from visionsim.types import FILE

__all__ = [
    "COLOR_MODE_CHANNELS",
    "EXPOSED_PREFIX",
    "FORMATS",
    "INDEX_PADDING",
    "ITEMS_PER_SUBFOLDER",
    "BlenderClient",
    "BlenderClients",
    "BlenderServer",
    "require_connected_client",
    "require_connected_clients",
    "server_log",
]

# Import only when type checking as to not introduce
# dependency for blender. Block module typechecking.
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterator
    from types import TracebackType

    import multiprocess  # type: ignore
    import multiprocess.pool  # type: ignore
    from typing_extensions import Self

    from visionsim.simulate.service import BlenderService
    from visionsim.types import UpdateFn

REGISTRY: tuple[Process, rpyc.utils.registry.UDPRegistryClient] | None = None
_REGISTRY_REUSE_LOGGED: bool = False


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
        from visionsim.simulate.service import BlenderService

        if "bpy" not in sys.modules:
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
        from visionsim.simulate.service import BlenderService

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
    try:
        import bpy  # type: ignore
    except ImportError:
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
        default="visionsim.simulate.service:BlenderService",
        help="Path of the BlenderService subclass to expose, dotted 'module:ClassName' "
        "or a '/path/to/service.py:ClassName' file.",
    )
    args, unknown = parser.parse_known_args(sys.argv[index:])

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
