Camera Types and Intrinsics
===========================

Every frame rendered with :func:`blender.render-animation <visionsim.cli.blender.render_animation>` records the camera intrinsics and extrinsics alongside the image, as listed under :doc:`groundtruths`.

|

Supported Camera Models
-----------------------

Perspective cameras (``PERSP``)
    Exported as ``camera_model="OPENCV"`` with ``fl_x``, ``fl_y``, ``cx`` and ``cy``.
    Brown-Conrady coefficients are omitted; their absence means zero distortion.

Fisheye panorama cameras (``PANO``)
    Exported as ``camera_model="OPENCV_FISHEYE"`` with ``fl_x``, ``fl_y``, ``cx``,
    ``cy`` and radial coefficients ``k1`` through ``k4``. Blender's
    ``FISHEYE_LENS_POLYNOMIAL`` projection is fitted directly. ``FISHEYE_EQUIDISTANT``
    and ``FISHEYE_EQUISOLID`` are converted to the equivalent OpenCV fisheye model and
    emit one warning per render service.

Other camera types and panorama projections are rejected.

Fisheye metadata is fitted to Blender's
`lens polynomial <https://projects.blender.org/blender/blender/src/branch/main/intern/cycles/blender/camera.cpp>`__,
which stores angle as a quartic of sensor radius,
``theta(r) = -(k0 + k1*r + k2*r**2 + k3*r**3 + k4*r**4)``.
OpenCV's `fisheye model <https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html>`__
stores pixel radius as
``f * theta * (1 + k1*theta**2 + k2*theta**4 + k3*theta**6 + k4*theta**8)``.
The renderer samples Blender's mapping across the effective sensor and least-squares
fits the focal length and OpenCV coefficients. The maximum radial error and source
projection are recorded under ``provenance`` on the camera entry.

``w``, ``h``
    Image size in pixels.

``c``, ``fps``
    Output channels (optional, e.g. 4 for RGBA) and framerate (optional).

Lens shift is folded into ``cx``/``cy``. For panorama cameras the shift is relative to
the full image; for perspective cameras it follows Blender's sensor-fit dimension.
The exported ``shift_x``/``shift_y`` are pixel offsets for both camera models.

Engine Support
--------------

Cycles renders both perspective and fisheye panorama cameras. EEVEE renders panorama
cameras only on Blender 5.3 and newer; older EEVEE versions are rejected because they
silently fall back to a perspective projection.

Playblast has no panorama support. Use Cycles or EEVEE 5.3+ for a final render.

Camera metadata requires a constant camera type and panorama projection for the whole
render; changing either mid-animation is rejected. Focal length, field of view and lens
shift may still animate; each frame then records its own intrinsics.

The format is a Nerfstudio superset. Intrinsics are either global or defined for every
frame, but never both; ``camera_model`` is global only. The schema and coordinate
conventions are described under :doc:`../datasets`.

|

.. seealso::

    - :doc:`../../tutorials/fisheye` for rendering and consuming panorama datasets.
    - :doc:`../../tutorials/varying-focal-lengths` for animating the lens and what it does to the recorded intrinsics.
    - :doc:`keyframing` for the camera trajectory workflow.
    - :doc:`groundtruths` for the full list of recorded annotations.
    - :doc:`../datasets` for the ``transforms.json`` schema and coordinate conventions.
