# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name LongProfile
extends Control
## Long profile of the river through one reach: bed, water, highest water and structures. A click goes there.

signal picked(x: float, z: float)

const LEFT := 58.0  # room for the elevations
const TOP := 30.0
const RIGHT := 12.0
const BOTTOM := 22.0
const WATER := Color(0.45, 0.8, 1.0)
const HIGHEST := Color(1.0, 0.85, 0.2)
const OTHER := Color(1.0, 0.55, 0.15)

var time := 0.0  # model time shown [s]
var here := Vector2.ZERO  # where the camera looks, x and z
var selected := -1  # section whose panel is open
var reach := -1  # the reach the profile was made through

var sections := PackedInt32Array()  # from upstream to downstream, through junctions
var distance := PackedFloat64Array()  # of each, from the first [m]

var _package: RiverPackage
var _units: Units
var _reaches := PackedInt32Array()  # in the same order
var _bed := PackedFloat64Array()
var _places: Array[Vector2] = []  # plan position of each section's lowest point
var _hover := -1


func setup(package: RiverPackage, units: Units) -> void:
	_package = package
	_units = units
	reach = -1


## Lay out the river through `index`: its reaches upstream of it and downstream, as far as they go.
func show_reach(index: int) -> void:
	reach = index
	var reaches: Array = _package.manifest["reaches"]
	_reaches = PackedInt32Array([index])
	for upward: bool in [true, false]:
		var at := index
		while true:
			at = _neighbour(at, upward)
			if at < 0 or _reaches.has(at):
				break
			if upward:
				_reaches.insert(0, at)
			else:
				_reaches.append(at)
	sections = PackedInt32Array()
	distance = PackedFloat64Array()
	_bed = PackedFloat64Array()
	_places = []
	_hover = -1
	var offset := 0.0
	for r in _reaches:
		var members: Array = reaches[r]["sections"]
		var first: float = _package.manifest["sections"][int(members[0])]["chainage"]
		for member: float in members:
			var section: Dictionary = _package.manifest["sections"][int(member)]
			var place := _lowest(section)
			# Across a junction, the straight distance from the reach above.
			if int(member) == int(members[0]) and not _places.is_empty():
				offset = distance[-1] + _places[-1].distance_to(place)
			sections.append(int(member))
			distance.append(offset + float(section["chainage"]) - first)
			_bed.append((section["elevation"] as Array).min())
			_places.append(place)
	queue_redraw()


## The reach joined to `index` upstream or downstream, preferring the same river; -1 if there is none.
func _neighbour(index: int, upward: bool) -> int:
	var reaches: Array = _package.manifest["reaches"]
	for junction: Dictionary in _package.manifest.get("junctions", []):
		var below: Array = junction["downstream"]
		var above: Array = junction["upstream"]
		if not (below if upward else above).has(float(index)):
			continue
		var found: Array = above if upward else below
		for other: float in found:
			if reaches[int(other)]["river"] == reaches[index]["river"]:
				return int(other)
		return int(found[0]) if not found.is_empty() else -1
	return -1


func _lowest(section: Dictionary) -> Vector2:
	var z: Array = section["elevation"]
	var point: Array = section["points"][z.find(z.min())]
	return Vector2(point[0], point[2])


## Water surface of every section, at a frame of the results.
func _levels(frame: float) -> PackedFloat64Array:
	var out := PackedFloat64Array()
	out.resize(sections.size())
	for i in sections.size():
		out[i] = _package.stage_at(sections[i], frame)
	return out


func _nearest(along: float) -> int:
	var best := 0
	for i in distance.size():
		if absf(distance[i] - along) < absf(distance[best] - along):
			best = i
	return best


func _plot() -> Rect2:
	return Rect2(LEFT, TOP, maxf(size.x - LEFT - RIGHT, 1.0), maxf(size.y - TOP - BOTTOM, 1.0))


func _gui_input(event: InputEvent) -> void:
	if sections.is_empty() or not event is InputEventMouse:
		return
	var plot := _plot()
	var share := ((event as InputEventMouse).position.x - plot.position.x) / plot.size.x
	_hover = _nearest(clampf(share, 0.0, 1.0) * distance[-1])
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		picked.emit(_places[_hover].x, _places[_hover].y)
	accept_event()
	queue_redraw()


func _notification(what: int) -> void:
	if what == NOTIFICATION_MOUSE_EXIT:
		_hover = -1
		queue_redraw()


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.04, 0.06, 0.08, 0.88))
	if sections.is_empty():
		return
	var plot := _plot()
	var water := _levels(_package.frame_of(time))
	var highest := _levels(float(_package.n_times)) if _package.has_maximum else PackedFloat64Array()
	var other := PackedFloat64Array()
	if not _package.comparison.is_empty():
		for i in sections.size():
			other.append(_package.other_stage_at(sections[i], _package.frame_of(time)))
	var structures := _structures()
	var low := Array(_bed).min() as float
	var high := Array(water if highest.is_empty() else highest).max() as float
	for structure: Dictionary in structures:
		high = maxf(high, structure["levels"][1])
	for level in other:
		if not is_nan(level):
			high = maxf(high, level)
	var rise := maxf(high - low, 0.5)
	low -= 0.08 * rise
	high += 0.08 * rise
	var span := maxf(distance[-1], 1.0)
	var place := func(along: float, level: float) -> Vector2:
		return Vector2(plot.position.x + along / span * plot.size.x,
				plot.end.y - (level - low) / (high - low) * plot.size.y)
	_draw_grid(plot, low, high, span)

	for i in sections.size() - 1:
		var bed_a: Vector2 = place.call(distance[i], _bed[i])
		var bed_b: Vector2 = place.call(distance[i + 1], _bed[i + 1])
		_quad(bed_a, bed_b, Vector2(bed_b.x, plot.end.y), Vector2(bed_a.x, plot.end.y), Color(0.36, 0.29, 0.2))
		_quad(place.call(distance[i], maxf(water[i], _bed[i])), place.call(distance[i + 1], maxf(water[i + 1],
				_bed[i + 1])), bed_b, bed_a, Color(0.14, 0.36, 0.6))
	for structure: Dictionary in structures:
		_draw_structure(structure, plot, place)
	for i in sections.size() - 1:
		draw_line(place.call(distance[i], _bed[i]), place.call(distance[i + 1], _bed[i + 1]), Color(0.85, 0.72, 0.52),
				2.0, true)
		draw_line(place.call(distance[i], water[i]), place.call(distance[i + 1], water[i + 1]), WATER, 2.0, true)
		if not highest.is_empty():
			draw_dashed_line(place.call(distance[i], highest[i]), place.call(distance[i + 1], highest[i + 1]), HIGHEST,
					1.5, 5.0)
		if not other.is_empty() and not is_nan(other[i]) and not is_nan(other[i + 1]):
			draw_line(place.call(distance[i], other[i]), place.call(distance[i + 1], other[i + 1]), OTHER, 1.5, true)
	_draw_marks(plot, span)
	_draw_text(water, highest, other)


## Two triangles; a polygon would be refused where the water meets the bed.
func _quad(a: Vector2, b: Vector2, c: Vector2, d: Vector2, color: Color) -> void:
	var colors := PackedColorArray([color, color, color])
	draw_primitive(PackedVector2Array([a, b, c]), colors, PackedVector2Array())
	draw_primitive(PackedVector2Array([a, c, d]), colors, PackedVector2Array())


func _structures() -> Array:
	var found: Array = []
	for structure: Dictionary in _package.manifest["structures"]:
		var at := _reaches.find(int(structure["reach_index"]))
		if at < 0 or not structure.has("chainage"):
			continue
		var members: Array = _package.manifest["reaches"][_reaches[at]]["sections"]
		var first := sections.find(int(members[0]))
		var offset := distance[first] - float(_package.manifest["sections"][sections[first]]["chainage"])
		var copy := structure.duplicate()
		copy["along"] = offset + float(structure["chainage"])
		found.append(copy)
	return found


func _draw_structure(structure: Dictionary, plot: Rect2, place: Callable) -> void:
	var along: float = structure["along"]
	var half := 0.5 * float(structure["width"])
	var lower: Vector2 = place.call(along - half, structure["levels"][0])
	var upper: Vector2 = place.call(along + half, structure["levels"][1])
	var width := maxf(upper.x - lower.x, 4.0)
	var concrete := Color(0.68, 0.67, 0.63)
	if structure["kind"] == "bridge":  # the deck
		draw_rect(Rect2(lower.x, upper.y, width, maxf(lower.y - upper.y, 3.0)), concrete)
	else:  # solid to the crest, a line to the top of its ends
		var bed: float = _bed[_nearest(along)]
		var foot: Vector2 = place.call(along, bed)
		draw_rect(Rect2(lower.x, lower.y, width, maxf(minf(foot.y, plot.end.y) - lower.y, 2.0)), concrete)
		draw_line(Vector2(lower.x + 0.5 * width, lower.y), Vector2(lower.x + 0.5 * width, upper.y), concrete, 1.0)


func _draw_grid(plot: Rect2, low: float, high: float, span: float) -> void:
	var font := get_theme_default_font()
	var per_metre := 1.0 / ColorMap.FOOT if _units.us else 1.0
	var faint := Color(1, 1, 1, 0.1)
	var ink := Color(0.7, 0.75, 0.8)
	var step := ColorMap.rounded((high - low) * per_metre / 4.0)
	for k in range(ceili(low * per_metre / step), floori(high * per_metre / step) + 1):
		var y := plot.end.y - (k * step / per_metre - low) / (high - low) * plot.size.y
		draw_line(Vector2(plot.position.x, y), Vector2(plot.end.x, y), faint)
		draw_string(font, Vector2(4, y + 4), "%.*f" % [0 if step >= 1.0 else 2, k * step], HORIZONTAL_ALIGNMENT_RIGHT,
				LEFT - 10, 12, ink)
	step = ColorMap.rounded(span * per_metre / maxf(plot.size.x / 110.0, 2.0))
	for k in range(0, floori(span * per_metre / step) + 1):
		var x := plot.position.x + k * step / per_metre / span * plot.size.x
		draw_line(Vector2(x, plot.position.y), Vector2(x, plot.end.y), faint)
		draw_string(font, Vector2(x - 20, plot.end.y + 15), "%.0f %s" % [k * step, "ft" if _units.us else "m"],
				HORIZONTAL_ALIGNMENT_CENTER, 40, 12, ink)


## Lines at the open section, where the mouse is and where the camera looks.
func _draw_marks(plot: Rect2, span: float) -> void:
	var at := func(i: int) -> float:
		return plot.position.x + distance[i] / span * plot.size.x
	var found := sections.find(selected)
	if found >= 0:
		draw_line(Vector2(at.call(found), plot.position.y), Vector2(at.call(found), plot.end.y), Color(1, 1, 1, 0.5))
	if _hover >= 0:
		draw_line(Vector2(at.call(_hover), plot.position.y), Vector2(at.call(_hover), plot.end.y), Color(1, 1, 1, 0.8))
	var near := 0
	for i in _places.size():
		if _places[i].distance_squared_to(here) < _places[near].distance_squared_to(here):
			near = i
	var x: float = at.call(near)
	draw_colored_polygon(PackedVector2Array([Vector2(x - 6, plot.position.y - 6), Vector2(x + 6, plot.position.y - 6),
			Vector2(x, plot.position.y + 4)]), HIGHEST)


func _draw_text(water: PackedFloat64Array, highest: PackedFloat64Array, other: PackedFloat64Array) -> void:
	var font := get_theme_default_font()
	var names := PackedStringArray()
	for r in _reaches:
		names.append("%s %s" % [_package.manifest["reaches"][r]["river"], _package.manifest["reaches"][r]["name"]])
	var title := "Long profile · " + " → ".join(names)
	if _hover >= 0:
		title = "RS %s   bed %s   water %s" % [_package.manifest["sections"][sections[_hover]]["rs"],
				_units.length(_bed[_hover]), _units.length(water[_hover])]
		if not highest.is_empty():
			title += "   highest %s" % _units.length(highest[_hover])
	var room := size.x - 24.0
	var key := 0.0
	var entries: Array = [["water", WATER]]
	if not highest.is_empty():
		entries.append(["highest (dashed)", HIGHEST])
	if not other.is_empty():
		entries.append([_package.comparison["name"], OTHER])
	for entry: Array in entries:
		key += font.get_string_size(entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, 12).x + 30.0
	draw_string(font, Vector2(12, 18), title, HORIZONTAL_ALIGNMENT_LEFT, maxf(room - key, 50.0), 13,
			Color(1.0, 0.85, 0.2))
	var x := size.x - key - 6.0
	for entry: Array in entries:
		draw_line(Vector2(x, 14), Vector2(x + 16, 14), entry[1], 2.0)
		draw_string(font, Vector2(x + 20, 18), entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.85, 0.88, 0.9))
		x += font.get_string_size(entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, 12).x + 30.0
