"""Blender service that stages the kitchen for the light-pass figures."""

from __future__ import annotations

import os
from typing import Any

import bpy

from visionsim.simulate.service import BlenderService
from visionsim.types import RENDER_ENGINES

PENDANT_COLOR = (1.0, 0.58, 0.22)
PENDANT_STRENGTH = 8.0
EEVEE_WORLD_STRENGTH = 0.4
ENVIRONMENT_WORLD_COLOR = (0.18, 0.4, 0.85)


def _replace_window_glass() -> None:
    material = bpy.data.materials.get("Window-Fake-Glass")
    if material is None or not material.use_nodes or material.node_tree is None:
        raise RuntimeError("Window-Fake-Glass material with nodes not found")

    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    glass = tree.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.0
    glass.inputs["IOR"].default_value = 1.45
    tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])

    from mathutils import Vector  # type: ignore

    # The source panes are thin closed boxes; Cycles sends a two-interface glass
    # path to Transmission Indirect. Single-face panes keep Direct populated.
    for name in ("Window-Glass-Bottom", "Window-Glass-Top"):
        old = bpy.data.objects.get(name)
        if old is None or old.type != "MESH":
            raise RuntimeError(f"{name} mesh not found")

        corners = [old.matrix_world @ Vector(corner) for corner in old.bound_box]
        xs = [point.x for point in corners]
        ys = [point.y for point in corners]
        zs = [point.z for point in corners]
        y = min(ys)
        vertices = [
            (min(xs), y, min(zs)),
            (max(xs), y, min(zs)),
            (max(xs), y, max(zs)),
            (min(xs), y, max(zs)),
        ]
        mesh = bpy.data.meshes.new(f"{name}-Pane")
        mesh.from_pydata(vertices, [], [(0, 1, 2, 3)])
        mesh.update()

        pane = bpy.data.objects.new(f"{name}-Pane", mesh)
        bpy.context.scene.collection.objects.link(pane)
        pane.data.materials.append(material)
        old.hide_render = True


def _light_pendant() -> None:
    material = bpy.data.materials.get("Light-lamp")
    if material is None or not material.use_nodes or material.node_tree is None:
        raise RuntimeError("Light-lamp material with nodes not found")

    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*PENDANT_COLOR, 1.0)
    emission.inputs["Strength"].default_value = PENDANT_STRENGTH
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


def _environment_world() -> None:
    world = bpy.context.scene.world
    if world is None or not world.use_nodes or world.node_tree is None:
        raise RuntimeError("world with nodes not found")

    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    background = tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (*ENVIRONMENT_WORLD_COLOR, 1.0)
    background.inputs["Strength"].default_value = 1.0
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])


def _clear_window_view() -> None:
    for name in ("Window-Glass-Bottom", "Window-Glass-Top", "Window-Mesh-Emitter", "Background-image"):
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise RuntimeError(f"{name} not found")
        obj.hide_render = True
    for obj in bpy.data.objects:
        if obj.name.startswith("Blind"):
            obj.hide_render = True


class EnvironmentPassService(BlenderService):
    """Expose the kitchen's blue world through its window for the environment pass."""

    def exposed_initialize(
        self,
        blend_file: str | os.PathLike,
        root_path: str | os.PathLike,
        **kwargs: Any,
    ) -> None:
        super().exposed_initialize(blend_file, root_path, **kwargs)
        _clear_window_view()
        _environment_world()


class LightPassService(BlenderService):
    """Stage the kitchen with thin real glass, a lit pendant and an EEVEE world."""

    def exposed_initialize(
        self,
        blend_file: str | os.PathLike,
        root_path: str | os.PathLike,
        **kwargs: Any,
    ) -> None:
        super().exposed_initialize(blend_file, root_path, **kwargs)
        _replace_window_glass()
        _light_pendant()

    def exposed_set_engine(self, engine: RENDER_ENGINES | None = None) -> str:
        family = super().exposed_set_engine(engine)
        if family == "EEVEE":
            world = self.scene.world
            if world is None or not world.use_nodes or world.node_tree is None:
                raise RuntimeError("world with nodes not found")
            background = next((node for node in world.node_tree.nodes if node.type == "BACKGROUND"), None)
            if background is None:
                raise RuntimeError("world Background node not found")
            background.inputs["Strength"].default_value = EEVEE_WORLD_STRENGTH
        return family
