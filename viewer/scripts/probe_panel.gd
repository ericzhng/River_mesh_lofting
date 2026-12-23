class_name ProbePanel
extends Control
## One cross-section (profile with the water level, stage and flow hydrographs) or one 2D cell
## (its values, stage and velocity hydrographs).

var section := -1
var cell := -1
var time := 0.0

var _package: RiverPackage
var _units: Units
var _stage := PackedFloat32Array()
var _flow := PackedFloat32Array()
var _other := PackedFloat32Array()  # the second plan's stage, if the package has one


func setup(package: RiverPackage, units: Units) -> void:
	_package = package
	_units = units
	close()


func open(index: int) -> void:
	cell = -1
	section = index
	_stage = _package.series(index, 0)
	_flow = _package.series(index, 1)
	_other = PackedFloat32Array() if _package.comparison.is_empty() else _package.other_series(index)
	visible = true


func open_cell(index: int) -> void:
	if index < 0 or index >= _package.n_cells:
		return
	section = -1
	cell = index
	_stage = _package.cell_series(index, 0)
	_flow = _package.cell_series(index, 1)
	_other = PackedFloat32Array() if _package.comparison.is_empty() else _package.other_cell_series(index)
	visible = true


func close() -> void:
	section = -1
	cell = -1
	visible = false


func _text(at: Vector2, text: String, color := Color.WHITE, font_size := 14) -> void:
	draw_string(get_theme_default_font(), at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, color)


func _draw_cell() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.04, 0.06, 0.08, 0.88))
	var now := _package.probe_cell(cell, time)
	_text(Vector2(12, 22), _package.cell_label(cell), Color(1.0, 0.85, 0.2), 15)
	_text(Vector2(12, 42), "water surface %s    lowest ground %s" % [
			_units.length(now["stage"]) if now["depth"] > 0.001 else "dry", _units.length(now["ground"])])
	var moving: String = " toward %.0f°" % now["heading"] if now["velocity"] > 0.005 else ""
	var speed := "" if _package.maximum else "    velocity %s%s" % [_units.speed(now["velocity"]), moving]
	_text(Vector2(12, 60), "maximum depth %s%s" % [_units.length(now["depth"]), speed])
	if now.has("change"):
		var sign_ := "+" if now["change"] >= 0.0 else ""
		_text(Vector2(12, 78), "%s: %s%s" % [_package.comparison["name"], sign_, _units.length(now["change"])],
				Color(1.0, 0.65, 0.3), 12)
	var title := "water surface"
	if not _other.is_empty():
		title += " (orange: %s)" % _package.comparison["name"]
	_draw_series(Rect2(12, 92, size.x - 24, 130), _stage, title, _units.length, _other)
	_draw_series(Rect2(12, 232, size.x - 24, 130), _flow, "velocity", _units.speed)


func _draw() -> void:
	if cell >= 0:
		_draw_cell()
		return
	if section < 0:
		return
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.04, 0.06, 0.08, 0.88))
	var info: Dictionary = _package.manifest["sections"][section]
	var now := _package.probe(section, time)
	var mark := "  (interpolated by HEC-RAS)" if info["interpolated"] else ""
	_text(Vector2(12, 22), "%s · %s · RS %s%s" % [info["river"], info["reach"], info["rs"], mark],
			Color(1.0, 0.85, 0.2), 15)
	_text(Vector2(12, 42), "level %s    maximum depth %s    top width %s" % [
			_units.length(now["stage"]), _units.length(now["depth"]), _units.length(now["width"])])
	_text(Vector2(12, 60), "highest water level of the run" if _package.maximum
			else "flow %s    mean velocity %s    Froude %.2f" % [
					_units.flow(now["flow"]), _units.speed(now["velocity"]), now["froude"]])
	_draw_profile(Rect2(12, 72, size.x - 24, 170), info, now)
	var title := "water surface"
	if not _other.is_empty():
		title += " (orange: %s)" % _package.comparison["name"]
	_draw_series(Rect2(12, 258, size.x - 24, 70), _stage, title, _units.length, _other)
	_draw_series(Rect2(12, 338, size.x - 24, 70), _flow, "flow", _units.flow)


func _draw_profile(area: Rect2, info: Dictionary, now: Dictionary) -> void:
	var s: Array = info["station"]
	var z: Array = info["elevation"]
	var low: float = z.min()
	var high: float = maxf(z.max(), now["stage"])
	var first: float = s[0]
	var span := maxf(float(s[-1]) - first, 0.01)
	var rise := maxf(high - low, 0.01)
	var place := func(station: float, level: float) -> Vector2:
		return area.position + Vector2((station - first) / span * area.size.x,
				(1.0 - (level - low) / rise) * (area.size.y - 16.0))
	var stage: float = now["stage"]
	var ground := PackedVector2Array()
	for i in s.size():
		ground.append(place.call(float(s[i]), float(z[i])))
	# Water fills each segment below the stage, within the wet limits.
	for i in s.size() - 1:
		var a := Vector2(s[i], z[i])
		var b := Vector2(s[i + 1], z[i + 1])
		if b.x - a.x < 1e-6 or minf(a.y, b.y) >= stage:
			continue
		var left := a
		var right := b
		if a.y > stage:
			left = a.lerp(b, (a.y - stage) / (a.y - b.y))
		if b.y > stage:
			right = a.lerp(b, (stage - a.y) / (b.y - a.y))
		left.x = maxf(left.x, now["wet_left"])
		right.x = minf(right.x, now["wet_right"])
		if right.x - left.x < span * 0.002:
			continue
		draw_colored_polygon(PackedVector2Array([place.call(left.x, stage), place.call(right.x, stage),
				place.call(right.x, minf(right.y, stage - rise * 0.001)),
				place.call(left.x, minf(left.y, stage - rise * 0.001))]), Color(0.15, 0.45, 0.75, 0.65))
	draw_polyline(ground, Color(0.85, 0.75, 0.55), 2.0, true)
	if now.has("change"):
		var other: float = stage + now["change"]
		draw_dashed_line(place.call(first, other), place.call(first + span, other), Color(1.0, 0.55, 0.15), 1.5, 8.0)
		var sign_ := "+" if now["change"] >= 0.0 else ""
		_text(area.position + Vector2(4, 12), "%s: %s (%s%s)" % [_package.comparison["name"], _units.length(other),
				sign_, _units.length(now["change"])], Color(1.0, 0.65, 0.3), 12)
	for bank: float in [info["left_bank"], info["right_bank"]]:
		var i := 0
		while i < s.size() - 2 and float(s[i + 1]) < bank:
			i += 1
		var t := clampf((bank - float(s[i])) / maxf(float(s[i + 1]) - float(s[i]), 1e-6), 0.0, 1.0)
		draw_circle(place.call(bank, lerpf(z[i], z[i + 1], t)), 3.5, Color(1.0, 0.35, 0.3))
	_text(Vector2(area.position.x, area.end.y), "width %s,  bed %s (red dots: bank stations)" % [
			_units.length(span), _units.length(low)], Color(0.7, 0.75, 0.8), 12)


func _draw_series(area: Rect2, values: PackedFloat32Array, title: String, format: Callable,
		other := PackedFloat32Array()) -> void:
	var low := INF
	var high := -INF
	for v in values:
		low = minf(low, v)
		high = maxf(high, v)
	for v in other:
		if not is_nan(v):
			low = minf(low, v)
			high = maxf(high, v)
	var steady := not _package.profiles.is_empty()
	var span := maxf(_package.times[-1] - _package.times[0] + (1.0 if steady else 0.0), 1.0)
	draw_rect(area, Color(1, 1, 1, 0.05))
	_draw_line_of(area, other, low, high, span, Color(1.0, 0.55, 0.15))
	_draw_line_of(area, values, low, high, span, Color(0.45, 0.8, 1.0))
	if not _package.maximum:  # the maximum is no moment of the run
		var x := area.position.x + (time - _package.times[0]) / span * area.size.x
		draw_line(Vector2(x, area.position.y), Vector2(x, area.end.y), Color(1.0, 0.85, 0.2), 1.0)
	_text(area.position + Vector2(4, 12), "%s: %s to %s" % [title, format.call(low), format.call(high)],
			Color(0.7, 0.75, 0.8), 12)


func _draw_line_of(area: Rect2, values: PackedFloat32Array, low: float, high: float, span: float,
		color: Color) -> void:
	var steady := not _package.profiles.is_empty()
	var rise := maxf(high - low, 1e-6)
	var line := PackedVector2Array()
	for i in values.size():
		if is_nan(values[i]):
			continue
		var y := area.size.y - (values[i] - low) / rise * (area.size.y - 16.0)
		line.append(area.position + Vector2((_package.times[i] - _package.times[0]) / span * area.size.x, y))
		if steady:  # a step per profile
			line.append(area.position + Vector2((i + 1.0) / span * area.size.x, y))
	if line.size() > 1:
		draw_polyline(line, color, 1.5, true)
