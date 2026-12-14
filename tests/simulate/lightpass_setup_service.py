from __future__ import annotations

from pathlib import Path

from visionsim.simulate.service import BlenderService

SERVICE_PATH = f"{Path(__file__).resolve()}:LightPassSetupService"


class LightPassSetupService(BlenderService):
    """Test-only hook to put a glass object in view for transmission pass coverage."""

    def exposed_add_glass_probe(self) -> None:
        import bmesh  # type: ignore
        import bpy  # type: ignore
        from mathutils import Vector  # type: ignore

        mesh = bpy.data.meshes.new("GlassProbe")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.5)
        bm.to_mesh(mesh)
        bm.free()

        probe = bpy.data.objects.new("GlassProbe", mesh)
        self.scene.collection.objects.link(probe)
        probe.location = self.camera.matrix_world @ Vector((0.0, 0.0, -4.0))

        material = bpy.data.materials.new("GlassProbe")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
        probe.data.materials.append(material)
