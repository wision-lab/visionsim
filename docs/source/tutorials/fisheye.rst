Fisheye Panoramas
=================

Fisheye cameras record a much wider field of view than perspective lenses, but they introduce strong radial distortion that grows toward the image edges. Blender's panorama cameras use their own fisheye projections. VisionSIM converts the selected projection to an OpenCV fisheye camera model before writing the camera metadata, so calibration and sensor tools see the standard OpenCV fisheye representation instead of Blender-specific panorama settings.

The preview below uses `loft.blend <https://drive.google.com/drive/folders/1gRxhL3rbGDTfgKytre8WkbBu-QDJFy15?usp=sharing>`_ with a ``FISHEYE_EQUISOLID`` camera, an 18 mm lens and a 180° field of view.

.. video:: ../_static/fisheye/fisheye-preview.mp4
   :loop:
   :autoplay:
   :nocontrols:
   :playsinline:
   :align: center
   :width: 65%

|

Camera Setup
------------

In order to change the camera type, you have to open a scene in Blender as you currently cannot do this through the API. Open the scene in Blender and select the camera, in the camera data properties, set the type to ``Panoramic`` and choose a panorama type.

In the equations below, :math:`\theta` is the angle from the optical axis, :math:`r` is radial distance from the image center, and :math:`f` is focal length. For the exported intrinsics, :math:`f_x` and :math:`f_y` are focal lengths in pixels, and :math:`w` and :math:`h` are the image width and height. The polynomial measures :math:`r` on the sensor in millimetres; the other projections describe the projected image radius.

``Fisheye Lens Polynomial``
    Blender maps angle as :math:`\theta(r) = -(k_0 + k_1 r + \cdots + k_4 r^4)`. Use this when the scene already has a calibrated polynomial. The renderer fits the equivalent OpenCV coefficients and records the residual under ``provenance``; see :doc:`../sections/blender/cameras` for the fit.

``Fisheye Equidistant``
    Blender maps field of view linearly to image radius and ignores the lens value. The exported camera uses :math:`f_x = w / \mathrm{fov}`, :math:`f_y = h / \mathrm{fov}` and :math:`k_1 = k_2 = k_3 = k_4 = 0`. The zero coefficients remove the higher-order radial terms, not the fisheye mapping: :math:`r = f \theta` still bends the image. Use this for a simple 180° projection when you do not need a physical lens model. Real fisheye lenses only approximate this mapping.

``Fisheye Equisolid``
    Models an equal-area lens with :math:`r = 2f \sin(\theta / 2)`. Use this when the scene specifies a lens focal length and you want the equal-area mapping. The renderer fits the OpenCV model from the lens and sensor and records the residual under ``provenance``. Real lenses approximate this mapping; use the polynomial form when you have measured coefficients.

|

Camera Metadata
---------------

Intrinsics that stay constant across the sequence are stored at the top level, and each entry in ``frames`` carries the pose and file path. The schema is described in :doc:`../sections/datasets`. Switch between tabs to compare the camera entry for a 16 mm perspective camera and each fisheye projection. The three fisheye examples use a 180° diagonal field of view, so the differences come from the projection rather than the zoom:

.. tab-set::
    :class: fisheye-metadata-tabs

    .. tab-item:: Fisheye Lens Polynomial
        :selected:

        .. grid:: 2
            :gutter: 2

            .. grid-item::

                .. image:: ../_static/fisheye/polynomial.webp
                    :alt: Fisheye lens polynomial rendering of a living room.
                    :width: 100%

            .. grid-item::

                .. code-block:: json

                    {
                      "camera_model": "OPENCV_FISHEYE",
                      "fl_x": 180.8348,
                      "fl_y": 180.8348,
                      "cx": 256.0,
                      "cy": 256.0,
                      "w": 512,
                      "h": 512,
                      "k1": 0.0902431,
                      "k2": -0.0030743,
                      "k3": 0.0076280,
                      "k4": -0.0012035,
                      "fps": 50.0,
                      "provenance": {
                        "source": "FISHEYE_LENS_POLYNOMIAL",
                        "fit": {
                          "focal_scale": 11.3022,
                          "max_error_px": 0.0204
                        }
                      }
                    }

    .. tab-item:: Fisheye Equidistant

        .. grid:: 2
            :gutter: 2

            .. grid-item::

                .. image:: ../_static/fisheye/equidistant.webp
                    :alt: Fisheye equidistant rendering of a living room.
                    :width: 100%

            .. grid-item::

                .. code-block:: json

                    {
                      "camera_model": "OPENCV_FISHEYE",
                      "fl_x": 230.4810,
                      "fl_y": 230.4810,
                      "cx": 256.0,
                      "cy": 256.0,
                      "w": 512,
                      "h": 512,
                      "k1": 0.0,
                      "k2": 0.0,
                      "k3": 0.0,
                      "k4": 0.0,
                      "fps": 50.0,
                      "provenance": {
                        "source": "FISHEYE_EQUIDISTANT",
                        "fit": {
                          "focal_scale": 14.4051,
                          "max_error_px": 0.0
                        }
                      }
                    }

    .. tab-item:: Fisheye Equisolid

        .. grid:: 2
            :gutter: 2

            .. grid-item::

                .. image:: ../_static/fisheye/equisolid.webp
                    :alt: Fisheye equisolid rendering of a living room.
                    :width: 100%

            .. grid-item::

                .. code-block:: json

                    {
                      "camera_model": "OPENCV_FISHEYE",
                      "fl_x": 256.0,
                      "fl_y": 256.0,
                      "cx": 256.0,
                      "cy": 256.0,
                      "w": 512,
                      "h": 512,
                      "k1": -0.0416666665,
                      "k2": 0.0005208330,
                      "k3": -3.0998386e-06,
                      "k4": 1.0608784e-08,
                      "fps": 50.0,
                      "provenance": {
                        "source": "FISHEYE_EQUISOLID",
                        "fit": {
                          "focal_scale": 16.0,
                          "max_error_px": 2.8e-09
                        }
                      }
                    }

    .. tab-item:: Perspective

        .. grid:: 2
            :gutter: 2

            .. grid-item::

                .. image:: ../_static/fisheye/perspective.webp
                    :alt: Perspective rendering of a living room.
                    :width: 100%

            .. grid-item::

                .. code-block:: json

                    {
                      "camera_model": "OPENCV",
                      "fl_x": 256.0,
                      "fl_y": 256.0,
                      "cx": 256.0,
                      "cy": 256.0,
                      "w": 512,
                      "h": 512,
                      "fps": 50.0
                    }


The perspective entry omits all distortion coefficients; their absence means zero Brown-Conrady distortion. The fisheye entries carry the coefficients of the `OpenCV fisheye model <https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html>`__. Blender's polynomial, lens and sensor settings are kept under ``provenance`` and do not replace these fields.

|

Depth and Points
----------------

Fisheye depth maps store Euclidean range from the camera center. Perspective depth maps store Z along the view axis, so treating fisheye range as Z pushes points away from the image center.

The projection is available directly in Python. :func:`fisheye_depth_to_points <visionsim.camera.fisheye_depth_to_points>` unprojects fisheye range, and :func:`perspective_depth_to_points <visionsim.camera.perspective_depth_to_points>` unprojects view-axis Z depth. Both return camera-space points and take ``fl_x``, ``fl_y``, ``cx`` and ``cy``; the fisheye version also takes ``k1`` through ``k4``. For perspective depth, :func:`perspective_depth_to_range <visionsim.camera.perspective_depth_to_range>` converts Z to Euclidean range.

The ``points`` pass already contains world-space geometry and does not depend on the camera model. If you have only frames and depth, ``dataset.to-pointcloud`` unprojects the depth with the recorded camera model:

.. code-block:: bash

    visionsim dataset.to-pointcloud --colors=fisheye-gt/frames \
        --depths=fisheye-gt/depths --output=fisheye.ply

It reads ``camera_model="OPENCV_FISHEYE"``, inverts the radial polynomial for each sampled pixel and writes world-space points.

|

Limitations
-----------

Cycles renders all three fisheye projections. EEVEE renders panorama cameras only on Blender 5.3 and newer. Playblast has no panorama support.

``FISHEYE_LENS_POLYNOMIAL`` and ``FISHEYE_EQUISOLID`` are converted to OpenCV by least squares. Check ``provenance.fit.max_error_px`` before using the coefficients as a calibration. ``FISHEYE_EQUIDISTANT`` exports zero distortion by construction.

Optical flow is recorded as a pixel displacement. Distortion makes that displacement depend on where the pixel sits, so the same angular motion produces a larger flow vector near the edge than at the center.

|

.. seealso::

    - :doc:`../sections/blender/cameras` for the metadata and fitting reference.
    - :doc:`../sections/datasets` for the ``transforms.json`` schema.
