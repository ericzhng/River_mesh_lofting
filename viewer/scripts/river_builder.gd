class_name RiverBuilder
extends Node3D
## Builds the 3D scene of one package. Its Y scale is the vertical exaggeration.

const TRACERS := 12000
const ARROWS := 20000  # places for flow arrows at most
const FINEST := 4.0  # between flow arrows [m], closer only than that where there is room
enum { NO_TRACERS, STREAKS, ARROWS_SHOWN }
const MAX_FOAMS := 8  # weirs and gates with foam, as many as the water shader takes

var package: RiverPackage
var water_material := ShaderMaterial.new()
var area_material := ShaderMaterial.new()  # the same water, fed by 2D cells
var tracer_process := ShaderMaterial.new()
var cell_tracer_process := ShaderMaterial.new()
var tracers := Node3D.new()
var overlay := Node3D.new()
var ground_node: MeshInstance3D
var solids: Array = []  # [node, RayReflections kind] of what the water can mirror
var bodies := Node3D.new()  # unscaled collision shapes for walking

var _bed_materials := {}  # mesh kind -> ShaderMaterial
var _land_materials: Array[ShaderMaterial] = []  # beds and ground
var _face_material := ShaderMaterial.new()  # faces of water where the land is cut
var _gates: Array[Dictionary] = []  # moving leaves: node, sign, opening series
var _foams: Array = []  # of weirs and gates: what sizes the foam below them
var tracer_kind := STREAKS  # as the user chose; none show at the maximum, where nothing flows
var arrows := Node3D.new()
var arrow_processes: Array[ShaderMaterial] = []


func build(river: RiverPackage) -> void:
	package = river
	var bounds := _bounds()
	for material: ShaderMaterial in [water_material, area_material]:
		material.shader = preload("res://shaders/water.gdshader")
		material.render_priority = 1
	if river.n_sections > 0:
		_set_results(water_material)
		if not river.comparison.is_empty():
			water_material.set_shader_parameter("results_c", river.texture_c)
	for material: ShaderMaterial in [water_material, area_material]:
		material.set_shader_parameter("ripple_map", WaterLook.texture())
	_build_water_faces()
	if not river.areas.is_empty():
		area_material.set_shader_parameter("cells", true)
		_set_cells(area_material)
		if river.heights_texture != null:
			_set_heights(area_material)
		if not river.comparison.is_empty():
			area_material.set_shader_parameter("cells_c", river.cells_texture_c)
			_set_range(area_material, "c")

	var draped := {}  # areas that lie on the terrain, which is their bed
	for area: Dictionary in river.areas:
		if area["draped"]:
			draped[area["mesh"]] = true
	for mesh_name: String in river.meshes:
		var mesh: ArrayMesh = river.meshes[mesh_name]
		if not draped.has(mesh_name):
			solids.append([_instance(mesh, _bed_material(river.mesh_kinds[mesh_name])), RayReflections.BED])
			_add_body(mesh)
		var water := _instance(mesh, area_material if river.mesh_kinds[mesh_name] == "area" else water_material)
		water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		water.custom_aabb = _water_bounds(mesh)
	if river.ground != null:
		var material := ShaderMaterial.new()
		material.shader = preload("res://shaders/ground.gdshader")
		_land_materials.append(material)
		_set_ground_textures(material)
		_set_photo(material)
		ground_node = _instance(river.ground, material)
		solids.append([ground_node, RayReflections.GROUND])
		_add_body(river.ground)
		if river.sides != null:
			var sides := MeshInstance3D.new()
			sides.mesh = river.sides
			sides.material_override = _solid(Color(0.33, 0.27, 0.21), 0.0, 1.0)
			ground_node.add_child(sides)  # hidden with the ground
			solids.append([sides, RayReflections.SIDES])
	_build_structures()
	_build_overlay()
	add_child(overlay)
	add_child(tracers)
	add_child(arrows)
	if river.lane_count > 0:
		_build_tracers(bounds)
	if not river.areas.is_empty():
		_build_cell_tracers(bounds)
	set_overlay(false)


func _build_water_faces() -> void:
	if package.water_faces.is_empty():
		return
	_face_material.shader = preload("res://shaders/water_wall.gdshader")
	_face_material.render_priority = 1
	_set_results(_face_material)
	if not package.comparison.is_empty():
		_face_material.set_shader_parameter("results_c", package.texture_c)
	for mesh in package.water_faces:
		var face := _instance(mesh, _face_material)
		face.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		face.custom_aabb = _water_bounds(mesh)


func update(playback: Playback, delta: float) -> void:
	var frame := package.frame_of(playback.time)
	tracers.visible = tracer_kind == STREAKS and not package.maximum
	arrows.visible = tracer_kind == ARROWS_SHOWN and not package.maximum
	_move_gates(frame)
	_set_foam(frame)
	for material: ShaderMaterial in [water_material, area_material]:
		material.set_shader_parameter("frame", frame)
		material.set_shader_parameter("flow_time", playback.flow_time)
	_follow_in_depth_pass()
	_face_material.set_shader_parameter("frame", frame)
	for material: ShaderMaterial in _bed_materials.values():
		material.set_shader_parameter("frame", frame)
	for material: ShaderMaterial in arrow_processes:
		material.set_shader_parameter("frame", frame)
	for material: ShaderMaterial in [tracer_process, cell_tracer_process]:
		material.set_shader_parameter("frame", frame)
		material.set_shader_parameter("step_seconds",
				delta * playback.flow_speed if playback.playing else 0.0)


## How far off the camera looks [m]: arrows thin out by it.
func set_view_distance(metres: float) -> void:
	for child in arrows.get_children():
		var particles := child as GPUParticles3D
		(particles.draw_pass_1.surface_get_material(0) as ShaderMaterial).set_shader_parameter("view_distance", metres)


## Pixels of the picture being made for each pixel on the screen: streaks and arrows keep their share of it.
func set_pixel_scale(scale_: float) -> void:
	for child in arrows.get_children() + tracers.get_children():
		var particles := child as GPUParticles3D
		(particles.draw_pass_1.surface_get_material(0) as ShaderMaterial).set_shader_parameter("pixel_scale", scale_)


## Mirror the ray-traced image in the water, or none. The rays start on the surface, so its depth has to be
## in the picture: a second, unseen pass lays it down after everything that is see-through. Written by the
## water itself, it would hide what lies on the water, such as the arrows.
func set_rays(image: Texture2D) -> void:
	var surface: Shader = null
	if image != null:
		surface = Shader.new()
		var plain: Shader = preload("res://shaders/water.gdshader")
		surface.code = plain.code.replace("depth_draw_opaque", "depth_draw_always")
	for material: ShaderMaterial in [water_material, area_material]:
		material.set_shader_parameter("rays", image)
		material.set_shader_parameter("rays_on", image != null)
		var second: ShaderMaterial = null
		if image != null:
			second = ShaderMaterial.new()
			second.shader = surface
			second.render_priority = 3  # after the water and the tracers
		material.next_pass = second
	_follow_in_depth_pass()


## The depth pass shows the same surface as the water: give it the water's values.
func _follow_in_depth_pass() -> void:
	for material: ShaderMaterial in [water_material, area_material]:
		var second := material.next_pass as ShaderMaterial
		if second == null:
			continue
		for uniform: Dictionary in material.shader.get_shader_uniform_list():
			second.set_shader_parameter(uniform["name"], material.get_shader_parameter(uniform["name"]))
		second.set_shader_parameter("depth_only", true)


## The colour bands of the data view in use.
func set_scale_bands(bands: ColorMap) -> void:
	for material: ShaderMaterial in [water_material, area_material, _face_material]:
		bands.apply(material)


## How clear the water is: an index into WaterLook.NAMES.
func set_water(kind: int) -> void:
	for material: ShaderMaterial in [water_material, area_material]:
		material.set_shader_parameter("absorption", WaterLook.ABSORB[kind])
		material.set_shader_parameter("body_colour", _colour(WaterLook.BODY[kind]))
	_face_material.set_shader_parameter("face_top", WaterLook.FACE_TOP[kind])
	_face_material.set_shader_parameter("face_bottom", WaterLook.FACE_BOTTOM[kind])


## How finely the water searches the picture for what it mirrors; 0 mirrors the sky alone.
func set_reflections(steps: int) -> void:
	for material: ShaderMaterial in [water_material, area_material]:
		material.set_shader_parameter("reflect_steps", steps)


## A source_color uniform takes a colour as shown on screen, which these amounts of light are not.
func _colour(light: Vector3) -> Color:
	return Color(light.x, light.y, light.z).linear_to_srgb()


func set_color_mode(mode: int) -> void:
	water_material.set_shader_parameter("color_mode", mode)
	area_material.set_shader_parameter("color_mode", mode)
	_face_material.set_shader_parameter("color_mode", mode)
	for material in _land_materials:
		material.set_shader_parameter("map_mode", mode > 0)


func set_overlay(shown: bool) -> void:
	overlay.visible = shown
	if _bed_materials.has("junction"):
		_bed_materials["junction"].set_shader_parameter("estimate_tint", 1.0 if shown else 0.0)


## The bed of one kind of mesh, which looks wet next to the water.
func _bed_material(kind: String) -> ShaderMaterial:
	if not _bed_materials.has(kind):
		var material := ShaderMaterial.new()
		material.shader = preload("res://shaders/bed.gdshader")
		_set_ground_textures(material)
		_set_photo(material)
		if kind == "area":
			material.set_shader_parameter("cells", true)
			_set_cells(material)
		else:
			_set_results(material)
		_bed_materials[kind] = material
		_land_materials.append(material)
	return _bed_materials[kind]


func _set_ground_textures(material: ShaderMaterial) -> void:
	material.set_shader_parameter("ground_colour", preload("res://textures/ground_colour.jpg"))
	material.set_shader_parameter("ground_normal", preload("res://textures/ground_normal.jpg"))


func _set_photo(material: ShaderMaterial) -> void:
	if package.photo_texture == null:
		return
	var found: Dictionary = package.manifest["photo"]
	material.set_shader_parameter("photo", package.photo_texture)
	material.set_shader_parameter("photo_mask", package.photo_mask_texture)
	material.set_shader_parameter("photo_map",
			Vector4(found["origin"][0], found["origin"][1], found["size"][0], found["size"][1]))


func _set_results(material: ShaderMaterial) -> void:
	material.set_shader_parameter("results_a", package.texture_a)
	material.set_shader_parameter("results_b", package.texture_b)


func _set_cells(material: ShaderMaterial) -> void:
	material.set_shader_parameter("cells_a", package.cells_texture_a)
	material.set_shader_parameter("cell_rows", package.cell_rows)
	_set_range(material, "a")


## What the 16-bit cell textures span.
func _set_range(material: ShaderMaterial, table: String) -> void:
	var found: Dictionary = package.manifest["cells"][table]
	for key: String in ["low", "span"]:
		var v: Array = found[key]
		material.set_shader_parameter("cells_%s_%s" % [table, key], Vector4(v[0], v[1], v[2], v[3]))


func _set_heights(material: ShaderMaterial) -> void:
	var found: Dictionary = package.manifest["heights"]
	var size := Vector2(found["columns"], found["rows"]) * float(found["step"])
	material.set_shader_parameter("heights", package.heights_texture)
	material.set_shader_parameter("heights_map",
			Vector4(found["origin"][0], found["origin"][1], size.x, size.y))
	material.set_shader_parameter("heights_low", float(found["low"]))
	material.set_shader_parameter("heights_span", float(found["span"]))


func _bounds() -> AABB:
	var lo: Array = package.manifest["bounds"]["min"]
	var hi: Array = package.manifest["bounds"]["max"]
	var low := Vector3(lo[0], lo[1], lo[2])
	var size := Vector3(hi[0], hi[1], hi[2]) - low
	return AABB(low, size).grow(20.0)


## Where the water of a mesh can be: over its plan, between its lowest ground and the highest level of the
## run. The shader moves the vertices, so the mesh alone does not say.
func _water_bounds(mesh: Mesh) -> AABB:
	var box := mesh.get_aabb()
	var low := minf(box.position.y, float(package.manifest["max"]["stage_low"])) - 0.5
	var high := maxf(box.end.y, float(package.manifest["max"]["stage_high"])) + 0.5
	box.position.y = low
	box.size.y = high - low
	return box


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
		if structure.has("foam") and _foams.size() < MAX_FOAMS:
			_foams.append(structure["foam"])
		solids.append([_instance(package.solids[structure["mesh"]], concrete), RayReflections.CONCRETE])
		for gate: Dictionary in structure["gates"]:
			var node := _instance(package.solids[gate["mesh"]], steel)
			_gates.append({"node": node, "sign": float(gate["sign"]), "opening": gate["opening"]})
			solids.append([node, RayReflections.STEEL])


## Foam below weirs and gates: longer and denser the more the water drops while it flows. An estimate, for
## the look only.
func _set_foam(frame: float) -> void:
	if _foams.is_empty():
		return
	if package.maximum:  # the flow at the highest level is not known
		water_material.set_shader_parameter("foam_count", 0)
		return
	var lines := PackedVector4Array()
	var shapes := PackedVector4Array()
	var t0 := int(frame)
	var t1 := mini(t0 + 1, package.n_times - 1)
	for foam: Dictionary in _foams:
		var drop := lerpf(foam["drop"][t0], foam["drop"][t1], frame - t0)
		var flow := lerpf(foam["per_width"][t0], foam["per_width"][t1], frame - t0)
		var strength := smoothstep(0.1, 0.8, drop) * smoothstep(0.02, 0.4, flow)
		var line: Array = foam["line"]
		lines.append(Vector4(line[0], line[1], line[2], line[3]))
		shapes.append(Vector4(foam["flow"][0], foam["flow"][1], clampf(5.0 * drop, 1.5, 40.0), strength))
	water_material.set_shader_parameter("foam_count", lines.size())
	water_material.set_shader_parameter("foam_line", lines)
	water_material.set_shader_parameter("foam_shape", shapes)


func _solid(color: Color, metallic: float, roughness: float) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.metallic = metallic
	material.roughness = roughness
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	return material


## Gate leaves move by the opening HEC-RAS computed; in the maximum view they stand at their widest.
func _move_gates(frame: float) -> void:
	for gate: Dictionary in _gates:
		var opening: Array = gate["opening"]
		var open: float = opening.max()
		if not package.maximum:
			var t0 := int(frame)
			open = lerpf(opening[t0], opening[mini(t0 + 1, opening.size() - 1)], frame - t0)
		var node: MeshInstance3D = gate["node"]
		node.position.y = gate["sign"] * open


func _build_overlay() -> void:
	var lines := ImmediateMesh.new()
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = Color(1.0, 0.85, 0.2)
	if package.n_sections == 0 and package.cell_edges.is_empty():
		return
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
	for mesh_name: String in package.cell_edges:
		for point: Vector3 in package.cell_edges[mesh_name]:
			lines.surface_add_vertex(point + Vector3(0.0, 0.08, 0.0))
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
	_emit(tracer_process, clampi(int(total / 2.0), 500, TRACERS), bounds)

	# Arrows stand along five lanes of every route: see tracer_process.gdshader.
	var across := int(package.manifest["lanes"].get("across", 16))
	var routes := lengths.size() / across
	var longest := 0.0
	var drawn := 0.0
	for route in routes:
		var length: float = lengths[route * across + across / 2]
		drawn += 5.0 * length
		longest = maxf(longest, length)
	var spacing := maxf(FINEST, drawn / ARROWS)
	var still := _emit_arrows(tracer_process, ceili(longest / spacing) * 5 * routes, spacing, bounds)
	still.set_shader_parameter("across", across)
	var flags := repeated_samples(package.lanes_values, package.manifest["sections"], package.lane_samples, across,
			routes)
	var shared := Image.create_from_data(package.lane_samples, routes, false, Image.FORMAT_R8, flags)
	still.set_shader_parameter("repeated", ImageTexture.create_from_image(shared))


func _build_cell_tracers(bounds: AABB) -> void:
	cell_tracer_process.shader = preload("res://shaders/tracer_cells.gdshader")
	_set_cells(cell_tracer_process)
	var found: Dictionary = package.manifest["lookup"]
	var values := {
		"cells_centre": package.centre_texture,
		"lookup": package.lookup_texture,
		"lookup_origin": Vector2(found["origin"][0], found["origin"][1]),
		"lookup_step": float(found["step"]),
		"cell_count": package.n_cells,
	}
	for key: String in values:
		cell_tracer_process.set_shader_parameter(key, values[key])
	_emit(cell_tracer_process, clampi(package.n_cells * 3, 500, TRACERS), bounds)

	var extent := Vector2(found["columns"], found["rows"]) * float(found["step"])
	var spacing := maxf(FINEST, sqrt(extent.x * extent.y / ARROWS))
	var columns := ceili(extent.x / spacing)
	var still := _emit_arrows(cell_tracer_process, columns * ceili(extent.y / spacing), spacing, bounds)
	still.set_shader_parameter("columns", columns)


## (route, sample): 255 where a route runs along a reach that an earlier route passes. Below a junction the
## routes run together, and their arrows would stand on top of each other.
static func repeated_samples(lanes: PackedFloat32Array, sections: Array, samples: int, across: int,
		routes: int) -> PackedByteArray:
	var flags := PackedByteArray()
	flags.resize(samples * routes)
	var passed := {}  # reaches of the routes so far
	for route in routes:
		var first := (route * across + across / 2) * samples * 4  # the values of its middle lane
		var here := {}
		for i in samples:
			var at := first + 4 * i  # section 0, section 1, weight of the second
			var section := int(lanes[at + 1] if lanes[at + 2] > 0.5 else lanes[at])
			var reach := int(sections[section]["reach_index"])
			flags[route * samples + i] = 255 if passed.has(reach) else 0
			here[reach] = true
		passed.merge(here)
	return flags


## Arrows are tracers that stay where they are: the same shader, told to stand still.
func _emit_arrows(drifting: ShaderMaterial, amount: int, spacing: float, bounds: AABB) -> ShaderMaterial:
	var process := drifting.duplicate() as ShaderMaterial
	process.set_shader_parameter("still", true)
	process.set_shader_parameter("spacing", spacing)
	arrow_processes.append(process)
	var draw := ShaderMaterial.new()
	draw.shader = preload("res://shaders/arrow_draw.gdshader")
	draw.render_priority = 2
	draw.set_shader_parameter("spacing", spacing)
	draw.set_shader_parameter("fastest", float(package.manifest["max"]["velocity"]))
	_particles(arrows, process, draw, amount, bounds)
	return process


func _emit(process: ShaderMaterial, amount: int, bounds: AABB) -> void:
	var draw := ShaderMaterial.new()
	draw.shader = preload("res://shaders/tracer_draw.gdshader")
	draw.render_priority = 2
	draw.set_shader_parameter("size", 0.12)
	_particles(tracers, process, draw, amount, bounds)


func _particles(parent: Node3D, process: ShaderMaterial, draw: ShaderMaterial, amount: int, bounds: AABB) -> void:
	var quad := QuadMesh.new()
	quad.material = draw
	var particles := GPUParticles3D.new()
	particles.amount = amount
	particles.fixed_fps = 0  # one step per frame, as the step length assumes
	particles.lifetime = 3600.0
	particles.explosiveness = 1.0
	particles.local_coords = true
	particles.process_material = process
	particles.draw_pass_1 = quad
	particles.visibility_aabb = bounds
	particles.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(particles)
