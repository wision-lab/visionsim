from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from visionsim.simulate.blender import BlenderClient, BlenderClients
from visionsim.simulate.service import BlenderService


def make_service():
    return SimpleNamespace(
        _initialized=True,
        scene=SimpleNamespace(render=SimpleNamespace(resolution_x=640, resolution_y=480, resolution_percentage=100)),
    )


def test_set_resolution_applies_keywords():
    service = make_service()

    BlenderService.exposed_set_resolution(service, height=720, width=1280, resolution_percentage=50)

    assert service.scene.render.resolution_y == 720
    assert service.scene.render.resolution_x == 1280
    assert service.scene.render.resolution_percentage == 50


def test_set_resolution_parses_tuple():
    service = make_service()

    BlenderService.exposed_set_resolution(service, height=(1080, 1920))

    assert service.scene.render.resolution_y == 1080
    assert service.scene.render.resolution_x == 1920


def test_set_resolution_leaves_unspecified_dimension():
    service = make_service()

    BlenderService.exposed_set_resolution(service, height=720)

    assert service.scene.render.resolution_y == 720
    assert service.scene.render.resolution_x == 640


def test_set_resolution_rejects_tuple_with_width():
    with pytest.raises(ValueError, match="tuple"):
        BlenderService.exposed_set_resolution(make_service(), height=(1080, 1920), width=640)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"height": 0},
        {"height": -1},
        {"width": 0},
        {"width": -1},
        {"resolution_percentage": 0},
        {"resolution_percentage": -5},
        {"height": (0, 640)},
        {"height": (480, 0)},
    ],
)
def test_set_resolution_rejects_non_positive_values(kwargs):
    with pytest.raises(ValueError, match="positive"):
        BlenderService.exposed_set_resolution(make_service(), **kwargs)


def test_skipped_render_does_not_apply_transient_frame(monkeypatch):
    """A frame whose outputs already exist must not refresh transient playback state."""
    applied = []
    monkeypatch.setattr("visionsim.simulate.service.bpy", SimpleNamespace(app=SimpleNamespace(version=(5, 0, 0))))
    service = SimpleNamespace(
        _initialized=True,
        _thermal_transient={"root": "unused"},
        _apply_transient_frame=lambda: applied.append(1),
        scene=SimpleNamespace(frame_current=1),
        _outputs={},
        _warned_no_outputs=True,
        root_path="unused",
        _frame_indices=lambda frame: (0, str(frame)),
        _frame_output_paths=lambda frame: {},
        _set_output_locations=lambda frame: None,
        _warn_if_no_outputs=lambda: None,
        _save_metadata=lambda **kwargs: None,
        _save_frame_metadata=lambda frame: None,
        exposed_camera_extrinsics=lambda: SimpleNamespace(tolist=list),
        exposed_camera_info=lambda: None,
    )

    BlenderService.exposed_render_current_frame(service, allow_skips=True)
    assert applied == []


def test_eevee_transmission_light_pass_raises():
    service = SimpleNamespace(
        log=MagicMock(),
        scene=SimpleNamespace(render=SimpleNamespace(engine="BLENDER_EEVEE")),
        _include_output=MagicMock(),
    )

    with pytest.raises(RuntimeError, match="EEVEE does not support transmission"):
        BlenderService._include_light_passes(service, "EEVEE", "transmission", "OPEN_EXR", "RGB", "DWAA", 32, True)

    service.log.warning.assert_not_called()
    service._include_output.assert_not_called()


def test_batch_main_output_stays_in_staging(monkeypatch, tmp_path):
    """The animation render must not write its main result to the blend output path."""
    rendered = []
    handlers = []
    original = str(tmp_path / "original.png")
    service = SimpleNamespace(
        root_path=tmp_path,
        _outputs={},
        scene=SimpleNamespace(
            frame_start=0,
            frame_end=0,
            frame_step=1,
            render=SimpleNamespace(filepath=original),
        ),
    )
    service._temporary_scene_range = lambda start, end, step: BlenderService._temporary_scene_range(
        service, start, end, step
    )
    service._preserve_render_filepath = lambda: BlenderService._preserve_render_filepath(service)
    service._frame_indices = lambda frame: ("0000", f"{frame:03}")
    service._set_output_locations = lambda frame, *, staging_root=None: BlenderService._set_output_locations(
        service, frame, staging_root=staging_root
    )
    bpy = SimpleNamespace(
        app=SimpleNamespace(handlers=SimpleNamespace(render_post=handlers)),
        ops=SimpleNamespace(
            render=SimpleNamespace(render=lambda **kwargs: rendered.append(service.scene.render.filepath))
        ),
    )
    monkeypatch.setattr("visionsim.simulate.service.bpy", bpy)

    BlenderService._render_batch(service, 10, 12, 1)

    assert len(rendered) == 1
    assert Path(rendered[0]).name == "main"
    assert service.scene.render.filepath == original
    assert handlers == []


def test_wait_ignores_clients_without_awaitable():
    clients = BlenderClients(BlenderClient(("localhost", 1)))

    clients.wait()


def test_render_frames_skips_empty_chunks_without_crashing():
    clients = BlenderClients(BlenderClient(("localhost", 1)), BlenderClient(("localhost", 2)))
    calls = []
    for client in clients:
        client.conn = object()
        client.render_frames_async = lambda frames, **kwargs: calls.append(list(frames))

    clients.render_frames([10])
    BlenderClients().render_frames([10])

    assert calls == [[10]]


def test_no_outputs_skips_batch_when_allow_skips():
    """An empty output set must not make the batch path render every frame."""
    batches = []
    rendered = []
    service = SimpleNamespace(
        _initialized=True,
        _use_animation=False,
        scene=SimpleNamespace(frame_start=0, frame_end=0, frame_step=1, frame_current=0),
        _thermal_radiance=None,
        _thermal_transient=None,
        _thermal_atlas_plan=None,
        _outputs={},
        _frame_output_paths=lambda frame: {},
        _warn_if_no_outputs=lambda: None,
        _render_batch=lambda *args, **kwargs: batches.append(args),
        exposed_render_frame=lambda frame, **kwargs: rendered.append(frame),
    )

    BlenderService.exposed_render_frames(service, [1, 2], allow_skips=True)

    assert batches == []
    assert rendered == [1, 2]


def test_include_ids_warns_for_non_cycles_non_eevee(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "visionsim.simulate.service.resolve_engine",
        lambda *_: (None, "BLENDER_WORKBENCH"),
        raising=False,
    )
    service = SimpleNamespace(
        _initialized=True,
        scene=SimpleNamespace(render=SimpleNamespace(engine="BLENDER_WORKBENCH")),
        log=SimpleNamespace(warning=warnings.append),
    )

    BlenderService._include_ids(service, "segmentations")

    assert warnings == ["Cannot produce segmentations map when not using CYCLES."]


def test_render_frames_batches_contiguous_frames():
    batches = []
    service = SimpleNamespace(
        _initialized=True,
        _use_animation=False,
        scene=SimpleNamespace(frame_start=0, frame_end=0, frame_step=1, frame_current=0),
        _thermal_radiance=None,
        _thermal_transient=None,
        _thermal_atlas_plan=None,
        _outputs={},
        _warn_if_no_outputs=lambda: None,
        _render_batch=lambda start, end, step, update_fn=None: batches.append((start, end, step)),
    )

    BlenderService.exposed_render_frames(service, [10, 11, 12], allow_skips=False)

    assert batches == [(10, 12, 1)]


def test_render_frames_does_not_batch_non_contiguous_frames():
    batches = []
    rendered = []
    service = SimpleNamespace(
        _initialized=True,
        _use_animation=False,
        scene=SimpleNamespace(frame_start=0, frame_end=0, frame_step=1, frame_current=0),
        _thermal_radiance=None,
        _thermal_transient=None,
        _thermal_atlas_plan=None,
        _outputs={},
        _warn_if_no_outputs=lambda: None,
        _render_batch=lambda *args, **kwargs: batches.append(args),
        exposed_render_frame=lambda frame, **kwargs: rendered.append(frame),
    )

    BlenderService.exposed_render_frames(service, [10, 11, 13], allow_skips=False)

    assert batches == []
    assert rendered == [10, 11, 13]


def test_render_frames_assigns_contiguous_client_chunks():
    clients = BlenderClients(BlenderClient(("localhost", 1)), BlenderClient(("localhost", 2)))
    calls = []
    for client in clients:
        client.conn = object()
        client.render_frames_async = lambda frames, **kwargs: calls.append(list(frames))

    clients.render_frames([10, 11, 12, 13, 14])

    assert calls == [[10, 11, 12], [13, 14]]
