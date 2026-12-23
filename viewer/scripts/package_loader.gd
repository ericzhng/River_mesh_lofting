class_name RiverPackage
extends RefCounted
## Reads a .river package written by riverbake and answers questions about it.

const FORMAT := 3
const GRAVITY := 9.80665

var error := ""
var progress := 0.0  # share of the file read so far; read() writes it, also from a thread
var manifest: Dictionary
var times: PackedFloat64Array
var n_sections := 0
var n_times := 0
var has_maximum := false  # a row of maxima follows the output times in every results table
var maximum := false  # show that row: the highest water of the run instead of a time
var profiles: Array = []  # names of steady profiles; empty for an unsteady run
var results_a: PackedFloat32Array  # (time, section, 4): stage, flow, velocity, phi
var results_b: PackedFloat32Array  # (time, section, 4): wet left, wet right, froude, top width
var texture_a: ImageTexture
var texture_b: ImageTexture
var comparison: Dictionary = {}  # name and largest change of a second plan; empty without one
var results_c: PackedFloat32Array  # (time, section, 4): change in stage, valid, other stage, unused
var texture_c: ImageTexture
var meshes: Dictionary = {}  # name -> ArrayMesh
var mesh_kinds: Dictionary = {}  # name -> "reach", "junction" or "area"
var areas: Array = []  # 2D flow areas: name, mesh, first, count, perimeter
var n_cells := 0
var cell_rows := 0  # texture rows one output time takes
var cells_a: PackedByteArray  # (time, cell, 4) 16-bit: stage, velocity x, velocity z, depth
var cells_c: PackedByteArray  # (time, cell, 4) 16-bit: change in stage, valid, other stage, unused
var cells_centre: PackedFloat32Array  # (cell, 4): x, lowest ground, z, size
var cells_texture_a: ImageTexture
var cells_texture_c: ImageTexture
var centre_texture: ImageTexture
var lookup_texture: ImageTexture
var heights_texture: ImageTexture  # ground under the areas that lie on a terrain; null without one
var photo_texture: ImageTexture  # aerial photo of the land; null without one
var photo_mask_texture: ImageTexture  # where the photo shows
var cell_edges: Dictionary = {}  # mesh name -> PackedVector3Array of side ends
var _lookup: PackedInt32Array
var _width := 0  # cells in one texture row
var ground: ArrayMesh
var sides: ArrayMesh  # walls of the block of land; null without ground
var water_faces: Array[ArrayMesh] = []  # where the land is cut across a river
var solids: Dictionary = {}  # name -> ArrayMesh of a structure or gate
var lanes_position: ImageTexture
var lanes_data: ImageTexture
var lanes_values: PackedFloat32Array  # (lane, sample, 4): what lanes_data holds
var lane_count := 0
var lane_samples := 0

var _raw := {}  # entry name -> bytes, between read() and unpack()
var _photo: Image  # decoded by read()
var _photo_mask: Image


static func load_file(path: String) -> RiverPackage:
	var package := RiverPackage.new()
	package.read(path)
	package.unpack()
	return package


## Read and decompress the whole file. Touches no rendering resource, so it may run in a thread.
func read(path: String) -> void:
	var zip := ZIPReader.new()
	if zip.open(path) != OK:
		error = "Cannot open %s" % path
		return
	var parsed: Variant = JSON.parse_string(zip.read_file("manifest.json").get_string_from_utf8())
	if not parsed is Dictionary or int(parsed.get("format", -1)) != FORMAT:
		error = "%s is not a river package of format %d" % [path, FORMAT]
		return
	manifest = parsed
	var entries := zip.get_files()
	for i in entries.size():
		_raw[entries[i]] = zip.read_file(entries[i])
		progress = float(i + 1) / entries.size()
	zip.close()
	_append_maxima()
	if manifest.get("photo") != null:
		_read_photo()


## The maxima come as entries of their own; they become the last row of each results table.
func _append_maxima() -> void:
	has_maximum = bool(manifest.get("maximum", false))
	if not has_maximum:
		return
	for pair: Array in [["results_a", "max_a"], ["results_b", "max_b"], ["results_c", "max_c"],
			["cells_a", "cells_max_a"], ["cells_c", "cells_max_c"]]:
		var series: String = pair[0] + ".bin"
		var highest: String = pair[1] + ".bin"
		if _raw.has(series) and _raw.has(highest):
			var joined: PackedByteArray = _raw[series]
			joined.append_array(_raw[highest])
			_raw[series] = joined
			_raw.erase(highest)


## The photo comes compressed for the graphics card, with its mipmaps; its mask as a PNG file.
func _read_photo() -> void:
	var pixels: Array = manifest["photo"]["pixels"]
	_photo = Image.create_from_data(int(pixels[0]), int(pixels[1]), true, Image.FORMAT_DXT1,
			_raw["photo.dxt1"])
	_photo_mask = Image.new()
	if _photo == null or _photo.is_empty() or _photo_mask.load_png_from_buffer(_raw["photo_mask.png"]) != OK:
		error = "The aerial photo of this package cannot be read"
		return
	_photo_mask.convert(Image.FORMAT_L8)
	_photo_mask.generate_mipmaps()


## Make the textures and meshes of what read() read; does nothing after an error.
func unpack() -> void:
	if not error.is_empty():
		return
	times = PackedFloat64Array(manifest["time_s"])
	n_sections = int(manifest["n_sections"])
	n_times = times.size()
	profiles = manifest.get("profiles", [])
	if n_sections > 0:
		results_a = _floats("results_a")
		results_b = _floats("results_b")
		texture_a = _texture(_bytes("results_a"), n_sections, _rows())
		texture_b = _texture(_bytes("results_b"), n_sections, _rows())
	if manifest.get("compare") != null:
		comparison = manifest["compare"]
		if n_sections > 0:
			results_c = _floats("results_c")
			texture_c = _texture(_bytes("results_c"), n_sections, _rows())
	areas = manifest["areas"]
	if not areas.is_empty():
		_load_areas()
	for entry: Dictionary in manifest["meshes"]:
		var mesh_name: String = entry["name"]
		meshes[mesh_name] = _channel_mesh(mesh_name)
		mesh_kinds[mesh_name] = entry["kind"]
	if manifest["has_ground"]:
		ground = _ground_mesh()
	if manifest.get("has_sides", false):
		sides = _solid_mesh("sides")
	for face_name: String in manifest.get("water_faces", []):
		water_faces.append(_channel_mesh(face_name))
	for structure: Dictionary in manifest["structures"]:
		solids[structure["mesh"]] = _solid_mesh(structure["mesh"])
		for gate: Dictionary in structure["gates"]:
			solids[gate["mesh"]] = _solid_mesh(gate["mesh"])
	lane_count = int(manifest["lanes"]["count"])
	lane_samples = int(manifest["lanes"]["samples"])
	if lane_count > 0:
		lanes_position = _texture(_bytes("lanes_position"), lane_samples, lane_count)
		lanes_data = _texture(_bytes("lanes_data"), lane_samples, lane_count)
		lanes_values = _floats("lanes_data")
	if _photo != null:
		photo_texture = ImageTexture.create_from_image(_photo)
		photo_mask_texture = ImageTexture.create_from_image(_photo_mask)
		_photo = null
		_photo_mask = null
	_raw.clear()


func _load_areas() -> void:
	var layout: Dictionary = manifest["cells"]
	n_cells = int(layout["count"])
	_width = int(layout["width"])
	cell_rows = int(layout["rows"])
	cells_a = _bytes("cells_a")
	cells_texture_a = _texture(cells_a, _width, cell_rows * _rows(), Image.FORMAT_RGBA16)
	if not comparison.is_empty():
		cells_c = _bytes("cells_c")
		cells_texture_c = _texture(cells_c, _width, cell_rows * _rows(), Image.FORMAT_RGBA16)
	cells_centre = _floats("cells_centre")
	centre_texture = _texture(_bytes("cells_centre"), _width, cell_rows)
	if manifest["heights"] != null:
		var size := Vector2i(int(manifest["heights"]["columns"]), int(manifest["heights"]["rows"]))
		heights_texture = ImageTexture.create_from_image(
				Image.create_from_data(size.x, size.y, false, Image.FORMAT_R16, _bytes("heights")))
	_lookup = _bytes("lookup_index").to_int32_array()
	var ids := PackedFloat32Array(Array(_lookup))
	var found: Dictionary = manifest["lookup"]
	lookup_texture = ImageTexture.create_from_image(Image.create_from_data(int(found["columns"]),
			int(found["rows"]), false, Image.FORMAT_RF, ids.to_byte_array()))
	for area: Dictionary in areas:
		var mesh_name: String = area["mesh"]
		meshes[mesh_name] = _channel_mesh(mesh_name)
		mesh_kinds[mesh_name] = "area"
		cell_edges[mesh_name] = _bytes(mesh_name + "/edges").to_vector3_array()


## Rows of the results tables: the output times, and the maxima if the package has them.
func _rows() -> int:
	return n_times + int(has_maximum)


func _bytes(entry: String) -> PackedByteArray:
	return _raw[entry + ".bin"]


func _floats(entry: String) -> PackedFloat32Array:
	return _bytes(entry).to_float32_array()


func _texture(data: PackedByteArray, width: int, height: int,
		format := Image.FORMAT_RGBAF) -> ImageTexture:
	return ImageTexture.create_from_image(Image.create_from_data(width, height, false, format, data))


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
	var flags := 0
	if _raw.has("ground/bank.bin"):  # roughness of the nearest bank and how much it shows
		arrays[Mesh.ARRAY_CUSTOM0] = _floats("ground/bank")
		flags = Mesh.ARRAY_CUSTOM_RG_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, flags)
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
	if maximum:
		return float(n_times)  # the row after the last time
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


## Water surface of one section [m, absolute] at a frame of the results.
func stage_at(section: int, frame: float) -> float:
	return _value(results_a, section, 0, frame) + float(manifest["origin"][2])


## The second plan's water surface there; NaN where there is none.
func other_stage_at(section: int, frame: float) -> float:
	if _value(results_c, section, 1, frame) <= 0.999:
		return NAN
	return _value(results_c, section, 2, frame) + float(manifest["origin"][2])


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


## The 2D cell at a plan position in viewer coordinates, or -1.
func cell_at(x: float, z: float) -> int:
	if areas.is_empty():
		return -1
	var found: Dictionary = manifest["lookup"]
	var column := floori((x - float(found["origin"][0])) / float(found["step"]))
	var row := floori((z - float(found["origin"][1])) / float(found["step"]))
	if column < 0 or row < 0 or column >= int(found["columns"]) or row >= int(found["rows"]):
		return -1
	return _lookup[row * int(found["columns"]) + column]


## Name of the area a cell belongs to, and its number within it.
func cell_label(cell: int) -> String:
	for area: Dictionary in areas:
		var local := cell - int(area["first"])
		if local >= 0 and local < int(area["count"]):
			return "%s · cell %d" % [area["name"], local]
	return "cell %d" % cell


func _cell_index(time_index: int, cell: int) -> int:
	return (time_index * cell_rows * _width + cell) * 4


## One value of the 16-bit cell table "a" or "c".
func _stored(table: String, time_index: int, cell: int, channel: int) -> float:
	var found: Dictionary = manifest["cells"][table]
	var raw := (cells_a if table == "a" else cells_c).decode_u16(2 * (_cell_index(time_index, cell) + channel))
	return float(found["low"][channel]) + raw / 65535.0 * float(found["span"][channel])


func _cell_value(table: String, cell: int, channel: int, frame: float) -> float:
	var t0 := int(frame)
	var t1 := mini(t0 + 1, n_times - 1)
	return lerpf(_stored(table, t0, cell, channel), _stored(table, t1, cell, channel), frame - t0)


## The probe panel's values for one 2D cell (stage is absolute).
func probe_cell(cell: int, time: float) -> Dictionary:
	var frame := frame_of(time)
	var velocity := Vector2(_cell_value("a", cell, 1, frame), _cell_value("a", cell, 2, frame))
	var offset := float(manifest["origin"][2])
	var values := {
		"stage": _cell_value("a", cell, 0, frame) + offset,
		"depth": _cell_value("a", cell, 3, frame),
		"velocity": velocity.length(),
		"heading": fposmod(rad_to_deg(atan2(velocity.x, -velocity.y)), 360.0),
		"ground": cells_centre[cell * 4 + 1] + offset,
	}
	if not comparison.is_empty() and _cell_value("c", cell, 1, frame) > 0.999:
		values["change"] = _cell_value("c", cell, 0, frame)
	return values


## Water surface (channel 0) or speed (channel 1) of one cell at every output time.
func cell_series(cell: int, channel: int) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(n_times)
	var offset := float(manifest["origin"][2])
	for t in n_times:
		if channel == 0:
			out[t] = _stored("a", t, cell, 0) + offset
		else:
			out[t] = Vector2(_stored("a", t, cell, 1), _stored("a", t, cell, 2)).length()
	return out


## The second plan's water surface in one cell; NaN where there is none.
func other_cell_series(cell: int) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(n_times)
	var offset := float(manifest["origin"][2])
	for t in n_times:
		out[t] = _stored("c", t, cell, 2) + offset if _stored("c", t, cell, 1) > 0.5 else NAN
	return out
