from __future__ import annotations

from pathlib import Path

from visionsim.simulate.service import BlenderService

SERVICE_PATH = f"{Path(__file__).resolve()}:LightPassSetupService"


class LightPassSetupService(BlenderService):
    """Test-only hook to put a glass object in view for transmission pass coverage."""

    def exposed_add_glass_probe(self) -> None:
        import bpy  # type: ignore
        from mathutils import Vector  # type: ignore

        # A flat pane keeps direct, indirect, and color transmission passes lit.
        mesh = bpy.data.meshes.new("GlassProbe")
        mesh.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
        mesh.update()

        probe = bpy.data.objects.new("GlassProbe", mesh)
        self.scene.collection.objects.link(probe)
        probe.location = self.camera.matrix_world @ Vector((0.0, 0.0, -4.0))
        probe.rotation_euler = self.camera.rotation_euler

        material = bpy.data.materials.new("GlassProbe")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
        probe.data.materials.append(material)
