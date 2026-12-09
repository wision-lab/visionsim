from visionsim.dataset.models import Camera, Metadata


def _provenance(fov: float = 3.1415927, max_error_px: float = 0.03) -> dict:
    return {
        "source": "blender",
        "blender_camera": {
            "type": "PANO",
            "panorama_type": "FISHEYE_LENS_POLYNOMIAL",
            "sensor_width": 36.0,
            "sensor_height": 24.0,
            "sensor_fit": "AUTO",
            "shift_x": 0.0,
            "shift_y": 0.0,
            "fisheye_fov": fov,
            "fisheye_polynomial_k0": 0.0,
            "fisheye_polynomial_k1": -0.02,
            "fisheye_polynomial_k2": 0.0,
            "fisheye_polynomial_k3": 0.0,
            "fisheye_polynomial_k4": 0.0,
            "width": 800,
            "height": 400,
            "resolution_percentage": 100,
            "pixel_aspect": [1.0, 1.0],
        },
        "fit": {"focal_scale": 50.0, "max_error_px": max_error_px},
    }


def test_provenance_camera_is_hashable():
    first = Camera(camera_model="OPENCV_FISHEYE", provenance=_provenance(fov=3.0))
    second = Camera(camera_model="OPENCV_FISHEYE", provenance=_provenance(fov=3.0))

    assert hash(first) == hash(second)


def test_camera_hash_ignores_extra_order():
    first = Camera(camera_model="OPENCV", shift_x=0.1, shift_y=0.2)
    second = Camera(camera_model="OPENCV", shift_y=0.2, shift_x=0.1)

    assert first == second
    assert hash(first) == hash(second)


def test_per_frame_provenance_roundtrips():
    base_frame = {
        "file_path": "a.png",
        "transform_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "cx": 50.0,
        "cy": 25.0,
        "w": 100,
        "h": 50,
    }
    frames = []
    for fov, fl in ((3.0, 100.0), (3.2, 101.0)):
        frame = dict(base_frame)
        frame["fl_x"] = fl
        frame["fl_y"] = fl
        frame["provenance"] = _provenance(fov=fov)
        frames.append(frame)

    meta = Metadata.from_frames(frames)
    cameras = {camera.fl_x: camera for camera in meta.cameras}

    assert set(cameras) == {100.0, 101.0}
    assert cameras[100.0].provenance["blender_camera"]["fisheye_fov"] == 3.0
    assert cameras[101.0].provenance["blender_camera"]["fisheye_fov"] == 3.2


def test_provenance_roundtrips_through_metadata():
    provenance = _provenance()
    frame = {
        "file_path": "a.png",
        "transform_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "fl_x": 100.0,
        "fl_y": 100.0,
        "cx": 50.0,
        "cy": 25.0,
        "w": 100,
        "h": 50,
    }

    meta = Metadata.from_frames([frame], camera={"camera_model": "OPENCV_FISHEYE", "provenance": provenance})
    reloaded = Metadata.model_validate(meta.model_dump())

    assert reloaded.provenance == provenance
    assert reloaded.model_dump() == meta.model_dump()


def test_camera_hash_ignores_unhashable_extra():
    camera = Camera(camera_model="OPENCV", applied_transform=[[1.0, 0.0, 0.0]])

    assert isinstance(hash(camera), int)
