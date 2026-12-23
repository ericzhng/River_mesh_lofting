# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name RayReflections
extends CompositorEffect
## Trial: ray-traced reflections. After the picture is drawn, a ray is traced for each pixel of a half-size
## image against the bed, ground and structures (shaders/rays.glsl); the water mirrors that image in the next
## frame. Needs Vulkan and a card with ray tracing.

const GROUND := 0
const BED := 1
const SIDES := 2
const CONCRETE := 3
const STEEL := 4
const PARAMS := 288  # [bytes] of the uniform block

var texture := Texture2DRD.new()  # what the water mirrors: colour, and in alpha whether anything was hit
var milliseconds := 0.0  # of the card, for the last measured trace

var _rd := RenderingServer.get_rendering_device()
var _nodes: Array[MeshInstance3D] = []  # read on the main thread by update()
var _meshes: Array[Dictionary] = []  # vertices, indices and kind of each node
var _frame := {}  # what update() found: transforms, shown, sun and light
var _photo: Array = []  # rendering device textures: photo and mask
var _photo_map := Vector4.ZERO
var _built: Array[Dictionary] = []  # per mesh: blas, id
var _owned: Array[RID] = []  # to free, in this order reversed
var _shader := RID()
var _pipeline := RID()
var _sbt := RID()
var _range := 0
var _tlas := RID()
var _params := RID()
var _normals := RID()
var _nearest := RID()
var _linear := RID()
var _output := RID()
var _size := Vector2i.ZERO
var _failed := false


static func supported() -> bool:
	var device := RenderingServer.get_rendering_device()
	return device != null and device.has_feature(RenderingDevice.SUPPORTS_RAYTRACING_PIPELINE)


func _init() -> void:
	effect_callback_type = CompositorEffect.EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
	access_resolved_color = true
	access_resolved_depth = true


## `solids` lists what reflects as [node, kind]; `package` gives the aerial photo.
func setup(solids: Array, package: RiverPackage) -> void:
	for entry: Array in solids:
		var node: MeshInstance3D = entry[0]
		for surface in node.mesh.get_surface_count():
			var arrays := node.mesh.surface_get_arrays(surface)
			var points: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			var order := PackedInt32Array(range(points.size()))
			if arrays[Mesh.ARRAY_INDEX] != null:
				order = arrays[Mesh.ARRAY_INDEX]
			if order.size() >= 3:
				_nodes.append(node)
				_meshes.append({"points": points, "order": order, "kind": entry[1]})
	if package.photo_texture != null:
		_photo = [RenderingServer.texture_get_rd_texture(package.photo_texture.get_rid(), true),
				RenderingServer.texture_get_rd_texture(package.photo_mask_texture.get_rid())]
		var found: Dictionary = package.manifest["photo"]
		_photo_map = Vector4(found["origin"][0], found["origin"][1], found["size"][0], found["size"][1])


## Where everything is now; call once a frame on the main thread.
func update(sun: DirectionalLight3D, environment: Environment) -> void:
	var places: Array[Transform3D] = []
	var shown: Array[bool] = []
	for node in _nodes:
		places.append(node.global_transform)
		shown.append(node.is_visible_in_tree())
	var light := sun.light_color.srgb_to_linear() * sun.light_energy
	var fill := environment.ambient_light_color.srgb_to_linear() * environment.ambient_light_energy
	_frame = {"places": places, "shown": shown, "towards": sun.global_basis.z, "light": light, "fill": fill}


## Free everything on the rendering device; the effect does nothing afterwards.
func dispose() -> void:
	enabled = false
	texture.texture_rd_rid = RID()
	RenderingServer.call_on_render_thread(_free)


func _free() -> void:
	_failed = true
	if _output.is_valid():
		_rd.free_rid(_output)
	_owned.reverse()
	for rid in _owned:
		if rid.is_valid():
			_rd.free_rid(rid)
	_owned.clear()
	_output = RID()


func _keep(rid: RID) -> RID:
	_owned.append(rid)
	return rid


func _build() -> void:
	var file: RDShaderFile = load("res://shaders/rays.glsl")
	_shader = _keep(_rd.shader_create_from_spirv(file.get_spirv()))
	var stage := RDPipelineShader.new()
	stage.shader = _shader
	var group := RDHitGroup.new()
	group.closest_hit_shader = stage
	_pipeline = _keep(_rd.raytracing_pipeline_create([stage], [stage], [group], 1))
	if not _pipeline.is_valid():
		_failed = true
		push_error("The ray tracing pipeline could not be made.")
		return
	_sbt = _keep(_rd.hit_sbt_create(_pipeline, 1))
	_range = _rd.hit_sbt_range_alloc(_sbt, 1)
	_rd.hit_sbt_range_update(_sbt, _range, 0, PackedInt32Array([0]))

	var bits := (RenderingDevice.BUFFER_CREATION_DEVICE_ADDRESS_BIT
			| RenderingDevice.BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT)
	var normals := PackedVector4Array()
	for mesh in _meshes:
		var points: PackedVector3Array = mesh["points"]
		var order: PackedInt32Array = mesh["order"]
		var id: int = mesh["kind"] | (normals.size() << 3)
		for i in range(0, order.size() - 2, 3):
			var a := points[order[i]]
			var normal := (points[order[i + 2]] - a).cross(points[order[i + 1]] - a).normalized()
			normals.append(Vector4(normal.x, normal.y, normal.z, 0.0))
		var bytes := points.to_byte_array()
		var geometry := RDAccelerationStructureGeometry.new()
		geometry.vertex_buffer = _keep(_rd.vertex_buffer_create(bytes.size(), bytes, bits))
		geometry.vertex_stride = 12
		geometry.vertex_count = points.size()
		geometry.vertex_format = RenderingDevice.DATA_FORMAT_R32G32B32_SFLOAT
		geometry.index_buffer = _keep(_rd.index_buffer_create(order.size(), RenderingDevice.INDEX_BUFFER_FORMAT_UINT32,
				order.to_byte_array(), false, bits))
		geometry.index_count = order.size()
		geometry.flags = RenderingDevice.ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT
		var blas := _keep(_rd.blas_create([geometry], RenderingDevice.ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT))
		_rd.blas_build(blas)
		_built.append({"blas": blas, "id": id})
	_tlas = _keep(_rd.tlas_create(_built.size(), RenderingDevice.ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT))
	var table := normals.to_byte_array()
	_normals = _keep(_rd.storage_buffer_create(table.size(), table))
	_params = _keep(_rd.uniform_buffer_create(PARAMS))
	var state := RDSamplerState.new()
	_nearest = _keep(_rd.sampler_create(state))
	state.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	state.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	state.mip_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	_linear = _keep(_rd.sampler_create(state))


func _render_callback(_type: int, data: RenderData) -> void:
	if _failed or _frame.is_empty() or _meshes.is_empty():
		return
	if _built.is_empty():
		_build()
		if _failed:
			return
	var buffers := data.get_render_scene_buffers() as RenderSceneBuffersRD
	var scene := data.get_render_scene_data()
	var size := (buffers.get_internal_size() + Vector2i.ONE) / 2
	if size != _size:
		_resize(size)

	var instances: Array = []
	var places: Array = _frame["places"]
	for i in _built.size():
		var instance := RDAccelerationStructureInstance.new()
		instance.blas = _built[i]["blas"]
		instance.id = _built[i]["id"]
		instance.mask = 0xff if _frame["shown"][i] else 0
		instance.transform = places[i]
		instance.hit_sbt_range = _range
		instances.append(instance)
	_rd.tlas_build(_tlas, instances)

	var eye := scene.get_cam_transform()
	var projection := scene.get_cam_projection()
	var numbers := PackedFloat32Array()
	# The projection is the one the depth buffer was drawn with. Inverting it alone, not with the camera's
	# place, keeps the positions exact far from the origin.
	for matrix: Projection in [projection * Projection(eye.affine_inverse()), projection.inverse(), Projection(eye)]:
		for column: Vector4 in [matrix.x, matrix.y, matrix.z, matrix.w]:
			numbers.append_array([column.x, column.y, column.z, column.w])
	var forward := -eye.basis.z
	var towards: Vector3 = _frame["towards"]
	var light: Color = _frame["light"]
	var fill: Color = _frame["fill"]
	numbers.append_array([eye.origin.x, eye.origin.y, eye.origin.z, 1.0 if projection.is_orthogonal() else 0.0,
			forward.x, forward.y, forward.z, 0.0, towards.x, towards.y, towards.z, 0.0,
			light.r, light.g, light.b, 0.0, fill.r, fill.g, fill.b, 0.0,
			_photo_map.x, _photo_map.y, _photo_map.z, _photo_map.w])
	var bytes := numbers.to_byte_array()
	_rd.buffer_update(_params, 0, bytes.size(), bytes)

	var depth := buffers.get_depth_layer(0)
	var color := buffers.get_color_layer(0)
	var photo: RID = _photo[0] if not _photo.is_empty() else color
	var mask: RID = _photo[1] if not _photo.is_empty() else color
	var uniforms: Array[RDUniform] = [
		_uniform(RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, [_tlas]),
		_uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 1, [_output]),
		_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, [_nearest, depth]),
		_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, [_linear, color]),
		_uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 4, [_params]),
		_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 5, [_normals]),
		_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, [_linear, photo]),
		_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 7, [_linear, mask]),
	]
	var set_ := UniformSetCacheRD.get_cache(_shader, 0, uniforms)
	_rd.capture_timestamp("rays")
	var list := _rd.raytracing_list_begin()
	_rd.raytracing_list_bind_raytracing_pipeline(list, _pipeline)
	_rd.raytracing_list_bind_uniform_set(list, set_, 0)
	_rd.raytracing_list_trace_rays(list, 0, _sbt, size.x, size.y, 1)
	_rd.raytracing_list_end()
	_rd.capture_timestamp("rays done")
	_read_time()


func _resize(size: Vector2i) -> void:
	_size = size
	var format := RDTextureFormat.new()
	format.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	format.width = size.x
	format.height = size.y
	format.usage_bits = (RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
			| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT)  # to look at it when something is wrong
	var old := _output
	_output = _rd.texture_create(format, RDTextureView.new())
	texture.texture_rd_rid = _output
	if old.is_valid():
		_rd.free_rid(old)


func _read_time() -> void:
	var from := 0
	for i in _rd.get_captured_timestamps_count():
		if _rd.get_captured_timestamp_name(i) == "rays":
			from = _rd.get_captured_timestamp_gpu_time(i)
		elif _rd.get_captured_timestamp_name(i) == "rays done":
			milliseconds = (_rd.get_captured_timestamp_gpu_time(i) - from) / 1e6


func _uniform(type: RenderingDevice.UniformType, binding: int, ids: Array) -> RDUniform:
	var uniform := RDUniform.new()
	uniform.uniform_type = type
	uniform.binding = binding
	for id: RID in ids:
		uniform.add_id(id)
	return uniform
