import bpy, math

def build_scene():
    # clear default scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene["real2sim_asset_kind"] = "rigid"
    scene["real2sim_front_axis"] = "+Y"
    scene["real2sim_up_axis"] = "+Z"
    scene["real2sim_units"] = "m"

    # body: cylinder 9cm diameter, 9.5cm tall, sitting on z=0
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.045, depth=0.095, location=(0.0, 0.0, 0.0475))
    body = bpy.context.active_object
    body.name = "MugBody"
    mat = bpy.data.materials.new("MugRedGlaze")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.55, 0.03, 0.03, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.35
        bsdf.inputs["Metallic"].default_value = 0.0
    body.data.materials.append(mat)
    # inner cavity cutter (boolean) for hollow mug top
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.039, depth=0.095, location=(0.0, 0.0, 0.056))
    cutter = bpy.context.active_object
    cutter.name = "MugCavityCutter"
    mod = body.modifiers.new("Cavity", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)

    # handle: torus arc on +X side, rotated to vertical plane
    bpy.ops.mesh.primitive_torus_add(major_radius=0.032, minor_radius=0.008, major_segments=32, minor_segments=12,
                                     location=(0.062, 0.0, 0.048), rotation=(math.pi/2, 0.0, 0.0))
    handle = bpy.context.active_object
    handle.name = "MugHandle"
    handle.data.materials.append(mat)
    # join handle into single rigid body while retaining editable source objects? keep as child of MugBody
    handle.parent = body
    body["real2sim_role"] = "mug_body"
    handle["real2sim_role"] = "mug_handle"
    return None
