class_name RiverPackage
extends RefCounted
## Reads a .river package written by riverbake and answers questions about it.

const FORMAT := 2
const GRAVITY := 9.80665

var error := ""
var manifest: Dictionary
var times: PackedFloat64Array
var n_sections := 0
var n_times := 0
var profiles: Array = []  # names of steady profiles; empty for an unsteady run
var results_a: PackedFloat32Array  # (time, section, 4): stage, flow, velocity, phi
var results_b: PackedFloat32Array  # (time, section, 4): wet left, wet right, froude, top width
var texture_a: ImageTexture
var texture_b: ImageTexture
var comparison: Dictionary = {}  # name and largest change of a second plan; empty without one
var results_c: PackedFloat32Array  # (time, section, 4): change in stage, valid, other stage, unused
var texture_c: ImageTexture
var meshes: Dictionary = {}  # name -> ArrayMesh
var mesh_kinds: Dictionary = {}  # name -> "reach" or "junction"
var ground: ArrayMesh
var solids: Dictionary = {}  # name -> ArrayMesh of a structure or gate
var lanes_position: ImageTexture
var lanes_data: ImageTexture
var lane_count := 0
var lane_samples := 0

var _zip := ZIPReader.new()


static func load_file(path: String) -> RiverPackage:
	var package := RiverPackage.new()
	package._load(path)
	return package


func _load(path: String) -> void:
	if _zip.open(path) != OK:
		error = "Cannot open %s" % path
		return
	var parsed: Variant = JSON.parse_string(_zip.read_file("manifest.json").get_string_from_utf8())
	if not parsed is Dictionary or int(parsed.get("format", -1)) != FORMAT:
		error = "%s is not a river package of format %d" % [path, FORMAT]
		return
	manifest = parsed
	times = PackedFloat64Array(manifest["time_s"])
	n_sections = int(manifest["n_sections"])
	n_times = times.size()
	profiles = manifest.get("profiles", [])
	results_a = _floats("results_a")
	results_b = _floats("results_b")
	texture_a = _texture(_bytes("results_a"), n_sections, n_times)
	texture_b = _texture(_bytes("results_b"), n_sections, n_times)
	if manifest.get("compare") != null:
		comparison = manifest["compare"]
		results_c = _floats("results_c")
		texture_c = _texture(_bytes("results_c"), n_sections, n_times)
	for entry: Dictionary in manifest["meshes"]:
		var mesh_name: String = entry["name"]
		meshes[mesh_name] = _channel_mesh(mesh_name)
		mesh_kinds[mesh_name] = entry["kind"]
	if manifest["has_ground"]:
		ground = _ground_mesh()
	for structure: Dictionary in manifest["structures"]:
		solids[structure["mesh"]] = _solid_mesh(structure["mesh"])
		for gate: Dictionary in structure["gates"]:
			solids[gate["mesh"]] = _solid_mesh(gate["mesh"])
	lane_count = int(manifest["lanes"]["count"])
	lane_samples = int(manifest["lanes"]["samples"])
	lanes_position = _texture(_bytes("lanes_position"), lane_samples, lane_count)
	lanes_data = _texture(_bytes("lanes_data"), lane_samples, lane_count)
	_zip.close()


func _bytes(entry: String) -> PackedByteArray:
	return _zip.read_file(entry + ".bin")


func _floats(entry: String) -> PackedFloat32Array:
	return _bytes(entry).to_float32_array()


func _texture(data: PackedByteArray, width: int, height: int) -> ImageTexture:
	return ImageTexture.create_from_image(
			Image.create_from_data(width, height, false, Image.FORMAT_RGBAF, data))


func _channel_mesh(mesh_name: String) -> ArrayMesh:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = _bytes(mesh_name + "/position").to_vector3_array()
	arrays[Mesh.ARRAY_NORMAL] = _bytes(mesh_name + "/normal").to_vector3_array()
	arrays[Mesh.ARRAY_CUSTOM0] = _floats(mesh_name + "/sections")
	arrays[Mesh.ARRAY_CUSTOM1] = _floats(mesh_name + "/weights")
	arrays[Mesh.ARRAY_CUSTOM2] = _floats(mesh_name + "/data")
	arrays[Mesh.ARRAY_INDEX] = _bytes(mesh_name + "/index").to_int32_array()
	var flags := 0
	for shift in [Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT, Mesh.ARRAY_FORMAT_CUSTOM1_SHIFT,
			Mesh.ARRAY_FORMAT_CUSTOM2_SHIFT]:
		flags |= Mesh.ARRAY_CUSTOM_RGBA_FLOAT << shift
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, flags)
	return mesh


func _ground_mesh() -> ArrayMesh:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = _bytes("ground/position").to_vector3_array()
	arrays[Mesh.ARRAY_NORMAL] = _bytes("ground/normal").to_vector3_array()
	arrays[Mesh.ARRAY_INDEX] = _bytes("ground/index").to_int32_array()
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


## Loose triangles, given flat normals.
func _solid_mesh(mesh_name: String) -> ArrayMesh:
	var surface := SurfaceTool.new()
	surface.begin(Mesh.PRIMITIVE_TRIANGLES)
	surface.set_smooth_group(-1)
	for vertex in _bytes(mesh_name + "/position").to_vector3_array():
		surface.add_vertex(vertex)
	surface.generate_normals()
	return surface.commit()


## Fractional row of the results at a model time [s]. Steady profiles are never blended.
func frame_of(time: float) -> float:
	if not profiles.is_empty():
		return float(clampi(int(time), 0, n_times - 1))
	if time <= times[0]:
		return 0.0
	if time >= times[n_times - 1]:
		return float(n_times - 1)
	var i := times.bsearch(time, false) - 1
	return i + (time - times[i]) / (times[i + 1] - times[i])


func _value(table: PackedFloat32Array, section: int, channel: int, frame: float) -> float:
	var t0 := int(frame)
	var t1 := mini(t0 + 1, n_times - 1)
	var a := table[(t0 * n_sections + section) * 4 + channel]
	var b := table[(t1 * n_sections + section) * 4 + channel]
	return lerpf(a, b, frame - t0)


## Everything shown in the probe panel, in metres and seconds (stage is absolute).
func probe(section: int, time: float) -> Dictionary:
	var frame := frame_of(time)
	var info: Dictionary = manifest["sections"][section]
	var stage := _value(results_a, section, 0, frame) + float(manifest["origin"][2])
	var lowest := INF
	for z: float in info["elevation"]:
		lowest = minf(lowest, z)
	var values := {
		"stage": stage,
		"flow": _value(results_a, section, 1, frame),
		"velocity": _value(results_a, section, 2, frame),
		"depth": maxf(stage - lowest, 0.0),
		"wet_left": _value(results_b, section, 0, frame) + float(info["centre_station"]),
		"wet_right": _value(results_b, section, 1, frame) + float(info["centre_station"]),
		"froude": _value(results_b, section, 2, frame),
		"width": _value(results_b, section, 3, frame),
	}
	if not comparison.is_empty() and _value(results_c, section, 1, frame) > 0.999:
		values["change"] = _value(results_c, section, 0, frame)
	return values


## The second plan's stage of one section at every output time; NaN where there is none.
func other_series(section: int) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(n_times)
	var offset := float(manifest["origin"][2])
	for t in n_times:
		var at := (t * n_sections + section) * 4
		out[t] = results_c[at + 2] + offset if results_c[at + 1] > 0.5 else NAN
	return out


## Stage or flow of one section at every output time.
func series(section: int, channel: int) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(n_times)
	var offset := float(manifest["origin"][2]) if channel == 0 else 0.0
	for t in n_times:
		out[t] = results_a[(t * n_sections + section) * 4 + channel] + offset
	return out
