Changelog
=========

All notable changes to VisionSIM are documented here. The format follows
`Keep a Changelog <https://keepachangelog.com/en/1.1.0/>`_ and the project uses
`Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[Unreleased]
------------

Added
^^^^^

- ``--config.load`` and ``--config.dump`` options for render commands, so a ``RenderConfig``
  can be read from a YAML or JSON file and the effective configuration written back.
- EEVEE Next support via ``--config.engine EEVEE``, including frames, depth, normal, flow,
  point maps, diffuse/specular/emission light passes, and thermal rendering after the Cycles
  bake. Segmentation and material maps remain Cycles-only, as do transmission light passes.
- Warnings when EEVEE falls back to a software renderer or Cycles falls back to CPU.
- ``eevee.use_taa`` makes EEVEE temporal reprojection opt-in. It stays off by
  default so frame order and job partitioning do not change output.
- An EEVEE tutorial covering engine selection, scene preparation, light probes, raytracing,
  and why EEVEE output differs from Cycles.
- Cycles transmission light passes via ``--config.include-transmission-pass``, written to
  ``transmission/direct``, ``transmission/indirect`` and ``transmission/color``. EEVEE has
  no transmission passes; explicit requests fail and ``include_all`` skips them.
- Emission light pass via ``--config.include-emission-pass``, written to ``emission`` for
  both Cycles and EEVEE.
- Environment light pass via ``--config.include-environment-pass``, written to
  ``environment`` for both Cycles and EEVEE as a raw RGB EXR without denoising.
- Fisheye panorama rendering with ``FISHEYE_LENS_POLYNOMIAL`` and conversion of
  ``FISHEYE_EQUIDISTANT``/``FISHEYE_EQUISOLID`` to OpenCV fisheye intrinsics.
- Camera metadata now stores Blender camera settings and fit provenance, including
  per-frame intrinsic changes.
- ``--config.film-transparent`` to enable or disable transparent film during a render.

Changed
^^^^^^^

- Cycles settings moved under ``config.cycles``: ``device_type``, ``adaptive_threshold``,
  ``max_samples``, and ``use_denoising``. CLI flags become ``--config.cycles.*``.
  Python callers must construct ``RenderConfig(cycles=CyclesConfig(...))`` instead of
  passing those fields directly to ``RenderConfig``.
- Multi-frame renders now batch contiguous frames through Blender's animation loop instead
  of issuing one still render per frame, avoiding repeated render-engine initialization.
  Output paths, metadata, skip handling, and thermal fallback are unchanged. Multi-client
  jobs now split frames into contiguous chunks. EEVEE benefits most; benchmark the target
  scene, resolution, and sample counts before choosing an engine.
- Camera metadata now declares ``camera_model="OPENCV"`` for perspective cameras and
  ``"OPENCV_FISHEYE"`` for panorama cameras.
- Panorama cameras require Cycles, or EEVEE on Blender 5.3+. Playblast rejects panoramas.
- ``initialize`` no longer overrides ``film_transparent``; the value saved in the blend-file is
  kept unless ``--config.film-transparent`` is given.
- ``BlenderService`` moved from ``visionsim.simulate.blender`` to ``visionsim.simulate.service``.
  Update imports to the new module. Explicit ``--service visionsim.simulate.blender:BlenderService``
  values must use ``visionsim.simulate.service:BlenderService``; the default already does.
  ``visionsim.simulate.blender`` also no longer re-exports ``bpy``; import it directly.

Fixed
^^^^^

- Perspective camera metadata: focal lengths now use the sensor-fit axis instead of
  applying the fit-axis field of view to both axes, and ``cx``/``cy`` use the correct
  shift sign and fit dimension. This changes metadata for non-square sensors, resolution
  percentages below 100% and nonzero lens shift. Re-render datasets whose consumers rely
  on those intrinsics; rendered images are unchanged.
- Depth-to-points now unprojects fisheye depth with the OpenCV fisheye model. Perspective
  datasets keep the pinhole projection. Point clouds now discard depth samples at or beyond
  the recorded ``clip_end``.

[0.2.0]
-------

Added
^^^^^

- Thermal modality simulation: a Cycles irradiance bake feeds an FEM heat solve whose
  temperature field drives temperature and thermal-camera radiance passes. Includes the
  ``thermal`` config tree, a per-scene ``.blend.heatsim`` cache, the ``blender.heatsim-solve``
  CLI, and a thermal tutorial with material-assignment guidance.
- Indirect time-of-flight (iToF) sensor emulation, with a tutorial and figure task.
- A passive single photon camera (SPC) emulation tutorial covering the CLI, the bitpacked output format, image recovery and dynamic-range figures.
- An event camera (DVS) emulation tutorial covering the CLI, output format, Python API and parameter figures.
- Standalone ``render-playblast`` CLI for fast viewport previews, plus a playblast tutorial.
- ``blender.render-frame`` CLI for rendering a single frame with the ``render-animation`` output layout.
- ``blender.optimize-rate`` CLI and a ``resolution-percentage`` option for finding a keyframe
  multiplier from rendered optical flow.
- ID-to-name tables written beside the material and segmentation passes, so label values can be
  resolved back to Blender data names.
- HDR, stereo, light-pass, and large-dataset tutorials backed by per-page figure tasks.
- A grouped tutorials index (Sensors, Rendering & Simulation, Applications) and new
  camera-types, optimize-rate, changelog and troubleshooting pages.
- A varying-focal-lengths tutorial with a rendered contrazoom preview, and an IMU trajectory
  preview built from five integrated runs.
- Materials, diffuse, specular, and position/point-map render passes, with a ``dataset.to-pointcloud`` CLI.
- ``transforms.db`` metadata backed by peewee, alongside the existing ``transforms.json``.
- A ``completion`` CLI command that installs bash, zsh, or fish tab-completion scripts for
  ``visionsim`` and ``vsim``.
- Pre-commit format check, mypy configuration, and type checking for the package and tasks.

Changed
^^^^^^^

- Python 3.10 or newer is now required; Python 3.9 is end-of-life.
- ``RenderConfig.timeout`` defaults to 0; negative timeouts are deprecated and behave like zero.
- Rebuilt the documentation around per-page figure tasks, sphinx-design grids for figure rows,
  and UTF-8 reading of doc sources.
- Blender 5 support for nodes and fcurves, with the Blender version selected through
  ``VSIM_BLENDER`` or ``--executable``.
- Dataset format evolution (#26): material and segmentation refactor, transforms coordinate
  convention fix, and dataset paths resolved through a glob pattern.
- Interpolation gained scale decay, a stall watchdog with debug dump, and rate/resolution
  defaults tuned for long jobs.
- IMU emulation converts ``transforms.json`` pose matrices out of the OpenGL camera frame
  by default, since those matrices map OpenGL camera coordinates directly into Blender's
  world axes and are not plain rotations. Passing ``--no-convert-coords`` emulates them as-is, and
  the coordinate helpers were renamed to ``camcoord_opengl_to_blender`` and
  ``camcoord_blender_to_opengl``.
- Thermal radiance is written as a single-channel EXR on Blender 4.3 and newer; earlier versions
  write RGB with the channels duplicated.
- ``post-install`` accepts ``--version`` to install a specific release from PyPI, ``--path`` to
  install from a source tree, and ``--torch-index-url`` for machines without CUDA.
- Split CI into separate docs and tests workflows, build the Docker image on push, and run
  viewport tests under a virtual display.

Fixed
^^^^^

- Event generation blur and pattern handling, ffprobe output capture, and RIFE weight caching.
- Camera-change warnings and material-preview connections, plus docstring backtick and math
  escaping errors.
- Material previews no longer show the wrong hue on Blender 5 mix-node wiring.
- Playblast renders the full frame range and reports incomplete renders instead of silently
  reusing stale frames.
- Thermal configuration no longer crashes over RPC when paths are assigned.
- iToF emulation handles non-finite depths and validates its inputs.
- Autoscaling no longer resolves to zero render jobs without raising.
- Spawning servers no longer depends on the rpyc registry: readiness is checked on each reserved
  TCP port, and an existing registry is reused rather than treated as an error. UDP port 18811 is
  only needed by ``auto_connect``/``discover``.

[0.1.0-alpha2]
--------------

Added
^^^^^

- ``post-install`` task that installs VisionSIM editable into Blender's own Python, so the
  Blender side and the client share versions.
- Read the Docs build configuration, a ``vsim`` alias, and dashed CLI names.
- Docstrings for the ``simulate`` module, typing stubs for dynamic attributes, and passive SPC
  documentation.
- Package metadata and build system, plus a citation entry in the README.

Changed
^^^^^^^

- Moved render-job and config code out of the CLI and scripts into modules so the Blender
  client pool imports cleanly.
- Reworked the render and ``mkdatasets`` CLIs, replaced ``tqdm`` with ``rich``, raised the
  default log level to ``INFO``, and surfaced the EXR codec as an option.
- Extended Blender compatibility down to 2.9, assigned the port when spawning a
  ``BlenderServer``, and added a connection timeout.
- Autoscaling now validates that a CUDA device exists, and tdigest was replaced with a faster
  digest.

Fixed
^^^^^

- Import errors in the Blender client pool, a missing render import, and normals are now
  enforced as RGB channels in EXR files.
- CI and editable-install fixes.

[0.1.0-alpha]
-------------

Added
^^^^^

- Blender client/server API with a render pool, so renders run across several Blender processes.
- Ground-truth outputs for depth, normals, segmentation, and forward/backward optical flow,
  with debug visualizations.
- Sensor simulation for IMUs and a v2e-based event camera.
- RIFE interpolation with automatic weight download, spline-based pose interpolation with
  derivatives, and an extended-interpolation example.
- ``Dataset`` abstraction with schema validation, ``transforms.json`` metadata, and
  numpy writers.
- Emulation and colorization CLIs, type annotations throughout, and Sphinx docs with a
  quickstart and examples.

Changed
^^^^^^^

- Renamed the project from ``spsim`` to ``visionsim`` and moved to a modern ``pyproject`` layout.
- Migrated the CLI to Tyro.
- Standardized depth to a single channel and stopped tonemapping ground-truth outputs.

Fixed
^^^^^

- Tonemapping and sRGB conversion, and segmentation colorization.
- Removed the dependency on ``spsim.io``.
