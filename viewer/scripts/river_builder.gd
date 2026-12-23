class_name RiverBuilder
extends Node3D
## Builds the 3D scene of one package. Its Y scale is the vertical exaggeration.

const TRACERS := 12000

var package: RiverPackage
var water_material := ShaderMaterial.new()
var tracer_process := ShaderMaterial.new()
var tracers: GPUParticles3D
var overlay := Node3D.new()
var ground_node: MeshInstance3D
var bodies := Node3D.new()  # unscaled collision shapes for walking

var _patch_materials: Array[ShaderMaterial] = []
var _gates: Array[Dictionary] = []  # moving leaves: node, sign, opening series


func build(river: RiverPackage) -> void:
	package = river
	var bounds := _bounds()
	water_material.shader = preload("res://shaders/water.gdshader")
	water_material.render_priority = 1
	_set_results(water_material)
	if not river.comparison.is_empty():
		water_material.set_shader_parameter("results_c", river.texture_c)
		water_material.set_shader_parameter("max_change", float(river.comparison["max_change"]))
	for key in ["depth", "velocity"]:
		water_material.set_shader_parameter("max_" + key, float(river.manifest["max"][key]))
	for key in ["stage_low", "stage_high"]:
		water_material.set_shader_parameter(key, float(river.manifest["max"][key]))

	var bed_shader: Shader = preload("res://shaders/bed.gdshader")
	for mesh_name: String in river.meshes:
		var mesh: ArrayMesh = river.meshes[mesh_name]
		var material := ShaderMaterial.new()
		material.shader = bed_shader
		if river.mesh_kinds[mesh_name] == "junction":
			_patch_materials.append(material)
		_instance(mesh, material)
		var water := _instance(mesh, water_material)
		water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		water.custom_aabb = bounds
		_add_body(mesh)
	if river.ground != null:
		var material := ShaderMaterial.new()
		material.shader = preload("res://shaders/ground.gdshader")
		ground_node = _instance(river.ground, material)
		_add_body(river.ground)
	_build_structures()
	_build_overlay()
	add_child(overlay)
	_build_tracers(bounds)
	set_overlay(false)


func update(playback: Playback, delta: float) -> void:
	var frame := package.frame_of(playback.time)
	_move_gates(frame)
	water_material.set_shader_parameter("frame", frame)
	water_material.set_shader_parameter("flow_time", playback.flow_time)
	tracer_process.set_shader_parameter("frame", frame)
	tracer_process.set_shader_parameter("step_seconds",
			delta * playback.flow_speed if playback.playing else 0.0)


func set_overlay(shown: bool) -> void:
	overlay.visible = shown
	for material in _patch_materials:
		material.set_shader_parameter("estimate_tint", 1.0 if shown else 0.0)


func _set_results(material: ShaderMaterial) -> void:
	material.set_shader_parameter("results_a", package.texture_a)
	material.set_shader_parameter("results_b", package.texture_b)


func _bounds() -> AABB:
	var lo: Array = package.manifest["bounds"]["min"]
	var hi: Array = package.manifest["bounds"]["max"]
	var low := Vector3(lo[0], lo[1], lo[2])
	var size := Vector3(hi[0], hi[1], hi[2]) - low
	return AABB(low, size).grow(20.0)


func _instance(mesh: Mesh, material: Material) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	node.mesh = mesh
	node.material_override = material
	add_child(node)
	return node


func _add_body(mesh: ArrayMesh) -> void:
	var body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	var trimesh := mesh.create_trimesh_shape()
	trimesh.backface_collision = true
	shape.shape = trimesh
	body.add_child(shape)
	bodies.add_child(body)


func _build_structures() -> void:
	var concrete := _solid(Color(0.55, 0.54, 0.5), 0.0, 0.9)
	var steel := _solid(Color(0.2, 0.24, 0.27), 0.6, 0.45)
	for structure: Dictionary in package.manifest["structures"]:
		_instance(package.solids[structure["mesh"]], concrete)
		for gate: Dictionary in structure["gates"]:
			var node := _instance(package.solids[gate["mesh"]], steel)
			_gates.append({"node": node, "sign": float(gate["sign"]), "opening": gate["opening"]})


func _solid(color: Color, metallic: float, roughness: float) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.metallic = metallic
	material.roughness = roughness
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	return material


## Gate leaves move by the opening HEC-RAS computed.
func _move_gates(frame: float) -> void:
	for gate: Dictionary in _gates:
		var opening: Array = gate["opening"]
		var t0 := int(frame)
		var t1 := mini(t0 + 1, opening.size() - 1)
		var node: MeshInstance3D = gate["node"]
		node.position.y = gate["sign"] * lerpf(opening[t0], opening[t1], frame - t0)


func _build_overlay() -> void:
	var lines := ImmediateMesh.new()
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = Color(1.0, 0.85, 0.2)
	lines.surface_begin(Mesh.PRIMITIVE_LINES, material)
	for section: Dictionary in package.manifest["sections"]:
		var points: Array = section["points"]
		for i in points.size() - 1:
			for p: Array in [points[i], points[i + 1]]:
				lines.surface_add_vertex(Vector3(p[0], p[1] + 0.08, p[2]))
		var label := Label3D.new()
		var mark := " (interpolated)" if section["interpolated"] else ""
		label.text = "%s %s%s" % [section["reach"], section["rs"], mark]
		label.position = Vector3(points[0][0], points[0][1] + 1.0, points[0][2])
		label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		label.fixed_size = true
		label.pixel_size = 0.0007
		label.font_size = 24
		label.outline_size = 8
		label.visibility_range_end = 600.0
		overlay.add_child(label)
	lines.surface_end()
	var node := MeshInstance3D.new()
	node.mesh = lines
	overlay.add_child(node)


func _build_tracers(bounds: AABB) -> void:
	tracer_process.shader = preload("res://shaders/tracer_process.gdshader")
	_set_results(tracer_process)
	tracer_process.set_shader_parameter("lanes_position", package.lanes_position)
	tracer_process.set_shader_parameter("lanes_data", package.lanes_data)
	var lengths := PackedFloat32Array(package.manifest["lanes"]["lengths"])
	var image := Image.create_from_data(package.lane_count, 1, false, Image.FORMAT_RF, lengths.to_byte_array())
	tracer_process.set_shader_parameter("lane_lengths", ImageTexture.create_from_image(image))

	var total := 0.0
	for length in lengths:
		total += length
	var quad := QuadMesh.new()
	var draw := ShaderMaterial.new()
	draw.shader = preload("res://shaders/tracer_draw.gdshader")
	draw.render_priority = 2
	draw.set_shader_parameter("size", 0.12)
	quad.material = draw

	tracers = GPUParticles3D.new()
	tracers.amount = clampi(int(total / 2.0), 500, TRACERS)
	tracers.fixed_fps = 0  # one step per frame, as the step length assumes
	tracers.lifetime = 3600.0
	tracers.explosiveness = 1.0
	tracers.local_coords = true
	tracers.process_material = tracer_process
	tracers.draw_pass_1 = quad
	tracers.visibility_aabb = bounds
	tracers.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(tracers)
