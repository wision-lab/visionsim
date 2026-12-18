Using EEVEE Next
================

Cycles is the reference engine. Use EEVEE when throughput matters more than path-traced
output.

EEVEE Next is Blender's rasterizing render engine. It renders faster than Cycles by
approximating light transport with screen-space effects, light probes and fast global
illumination. The same scene can look different, and some Cycles features have no EEVEE
equivalent.

.. warning::

   EEVEE requires Blender 4.2 or newer and a GPU-backed graphics context. Rendering
   with a software OpenGL/Vulkan renderer may work. It is slow and will cause a warning
   to be logged.

|

Selecting and configuring EEVEE
-------------------------------

Only ``--config.engine EEVEE`` is required. The other flags set samples, raytracing and
output:

.. code-block:: bash

    visionsim blender.render-animation scene.blend renders/eevee \
        --config.engine EEVEE \
        --config.eevee.samples 128 \
        --config.eevee.use-raytracing \
        --config.include-frames

The same options work through :class:`RenderConfig <visionsim.simulate.config.RenderConfig>`:

.. code-block:: python

    from visionsim.simulate.blender import BlenderClient
    from visionsim.simulate.config import EeveeConfig, RenderConfig
    from visionsim.simulate.job import render_job

    config = RenderConfig(
        engine="EEVEE",
        eevee=EeveeConfig(samples=128, use_raytracing=True, use_shadows=True),
    )
    with BlenderClient.spawn() as client:
        render_job(client, "scene.blend", "renders/eevee", config)

Setting ``engine=None`` inherits the engine stored in the blend file.

|

VisionSIM exposes settings that control rendering effort and some screen-space effects:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Change
     - Effect
     - Limit
   * - ``eevee.samples``
     - Cleans up edges, thin geometry and shadows.
     - Does not create missing indirect light.
   * - ``eevee.use-raytracing``
     - Adds screen-space reflections and refractions.
     - Covers on-screen geometry only. Path-traced GI is missing.
   * - ``eevee.use-shadows``
     - Adds direct shadows and contact darkening.
     - Does not add indirect occlusion or color bleeding.
   * - ``eevee.use-taa``
     - Reuses previous frames across TAA samples.
     - Output can depend on frame order and job partitioning.

|

Preparing a scene and fixing artifacts
--------------------------------------

This page gives general guidance for VisionSIM renders, not a Blender tutorial. See
`Blender's EEVEE documentation <https://docs.blender.org/manual/en/latest/render/eevee/index.html>`__
for the full settings.

Use a scene authored for EEVEE when possible. Converting a Cycles scene at the end
leaves lighting and materials mismatched.

- Set the camera sensor fit explicitly. On square output, ``AUTO`` can resolve differently
  between Cycles and EEVEE; sensor width and height differ, so the framing can change.
  Use ``HORIZONTAL`` or ``VERTICAL`` when the two renders must align.
- Add an irradiance volume covering the room and bake it; EEVEE does not path trace diffuse
  bounce. Use plane or sphere reflection probes because screen-space reflections miss
  off-screen geometry. Check a probe's ``Capture`` view and ``Clip Start`` when reflections
  show black shapes, and hide fog or glass before baking.
- Enable fast global illumination (GI), EEVEE's approximation of diffuse bounce. Enable
  raytracing when the scene has visible reflections or refraction.
- Replace Cycles-only shading. Remove ``Light Path`` shadow proxies, replace emission-only
  fixtures with real lights, and enable raytraced refraction on glass. For thin panes, a
  Transparent plus Glossy mix can beat full transmission.
- Add wall thickness. Raise ``Shadow > Steps`` and ``Shadow Ray Count`` when light bleeds
  through walls or soft shadows show noise. Check that every light and emitter appears in
  the rendered scene.
- Disable raytracing temporal accumulation when textures look smudged. For fine hair,
  raise samples, use ``Hair Type`` Strip, reduce child count, or post-denoise.
- EEVEE world light has no wall occlusion. Lower world strength and use a volume probe for
  enclosed rooms.
- VisionSIM defaults temporal reprojection off because it reuses prior frames and makes
  output depend on frame order and job partitioning. Enable
  ``eevee.use-taa`` for a single sequential job when you can tolerate that
  dependence.

For difficult scenes, raise the ray-tracing resolution and screen-trace quality, and bake
the irradiance volume at a higher resolution. These improve reflections, contact shadows
and the first bounce. They do not add emission lighting or path-traced transport.


|

Interior lighting differences
-----------------------------

Cycles renders light that bounced off the ceiling, walls and furniture. A lamp can illuminate a
corner while sitting outside the frame. EEVEE starts from direct light and approximates
the first bounce through fast GI and probes. EEVEE leaves screen-space raytracing off, so
enable it when you need reflections or refraction. The result looks flatter, brighter or
cooler, with weaker contact shadows and less colored bounce.

.. grid:: 2
   :gutter: 2

   .. grid-item::

      .. figure:: ../_static/blender/eevee/ultramodern-eevee-default.webp
         :alt: EEVEE render of the ultramodern living room with default settings.

         EEVEE, 64 TAA samples

   .. grid-item::

      .. figure:: ../_static/blender/eevee/ultramodern-eevee-raytracing.webp
         :alt: EEVEE render with screen-space raytracing enabled.

         EEVEE plus raytracing

   .. grid-item::

      .. figure:: ../_static/blender/eevee/ultramodern-eevee-prepared.webp
         :alt: EEVEE render with interior lights, raytraced glass and a baked volume probe.

         EEVEE plus interior lights and a volume probe

   .. grid-item::

      .. figure:: ../_static/blender/eevee/ultramodern-cycles.webp
         :alt: Cycles render of the ultramodern living room.

         Cycles, 256 samples

EEVEE's baseline render is flatter and brighter, with a clipped window wall and none of
the warm bounce from the ceiling and lamps. Raytracing brings back reflections on the table
and floor, while real fixture lights, raytraced glass and a baked volume probe restore some
warmth across the curtains and sofa. The ceiling cove, curtain translucency, table
reflections and carpet differ from Cycles; more samples reduce noise, but they do
not close the transport gap.

Use Cycles when the shot depends on path-traced GI, emissive mesh lights, shadow-ray
shaders, thick glass, denoising or ID passes. For static scenes, bake Cycles indirect
diffuse and glossy contributions into textures or vertex colors, then feed them into EEVEE
materials. Post-denoise EEVEE output when noise remains.

|

Annotations and ground truth
----------------------------

EEVEE supports frames, depth, normal, flow, point maps and diffuse/specular/emission light passes.
It does not support segmentation or material index passes, or separate transmission passes;
explicit requests fail and ``--config.include-all`` skips them with a warning. Its diffuse/specular
passes are ``diffuse/light`` and ``specular/light`` rather than the Cycles direct/indirect split,
and emission is written to ``emission``. Denoising is Cycles-only, and thermal rendering uses a
Cycles bake before returning to EEVEE.

Do not mix EEVEE and Cycles frames in one dataset. Their depth, normal and point passes
are close on visible surfaces but differ at edges and background. Flow and lighting
passes differ more.

|

Performance
-----------

The first frame includes shader compilation and GPU initialization. Render an animation
range rather than many one-frame jobs; Blender batches contiguous frames through its
animation loop. VisionSIM disables autoscaling for explicit EEVEE runs, so choose ``jobs``
deliberately: each job owns its own GPU context.

Remove unused PBR maps from simple materials. Probes add cost; remove probes that do not
change the frame. Low ray-tracing resolutions can flicker in animation, so test a
short sequence. If the log reports a software renderer, fix the container or driver first.
Saving the prepared blend with ``--output-file`` shows the exact scene that was rendered.

|

.. seealso::

    - :doc:`../sections/blender/groundtruths` for the supported passes and output contract.
    - :doc:`light-passes` for the engine-specific light-pass layout.
    - :doc:`../sections/blender/rendering` for benchmarking and the render API.
