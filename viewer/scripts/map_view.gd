class_name MapView
extends Control
## Overview map of the centerlines and 2D areas with the camera position. Click to jump.

signal picked(x: float, z: float)

var rig: CameraRig
var _lines: Array[PackedVector2Array] = []
var _areas: Array[PackedVector2Array] = []
var _origin := Vector2.ZERO
var _scale := 1.0
var _shown := Vector3(INF, INF, INF)  # camera x, z and heading in the picture as drawn


func setup(package: RiverPackage, camera_rig: CameraRig) -> void:
	rig = camera_rig
	_lines.clear()
	var low := Vector2(INF, INF)
	var high := -low
	for reach: Dictionary in package.manifest["reaches"]:
		var line := PackedVector2Array()
		for p: Array in reach["centerline"]:
			var point := Vector2(p[0], p[1])
			low = low.min(point)
			high = high.max(point)
			line.append(point)
		_lines.append(line)
	_areas.clear()
	for area: Dictionary in package.manifest["areas"]:
		var ring := PackedVector2Array()
		for p: Array in area["perimeter"]:
			var point := Vector2(p[0], p[1])
			low = low.min(point)
			high = high.max(point)
			ring.append(point)
		ring.append(ring[0])
		_areas.append(ring)
	var span := (high - low).max(Vector2.ONE)
	_scale = minf((size.x - 20.0) / span.x, (size.y - 20.0) / span.y)
	_origin = (low + high) / 2.0
	queue_redraw()


func _to_map(point: Vector2) -> Vector2:
	return (point - _origin) * _scale + size / 2.0


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(0, 0, 0, 0.55))
	for ring in _areas:
		var outline := PackedVector2Array()
		for p in ring:
			outline.append(_to_map(p))
		draw_polyline(outline, Color(0.3, 0.55, 0.75), 1.5, true)
	for line in _lines:
		var shown := PackedVector2Array()
		for p in line:
			shown.append(_to_map(p))
		draw_polyline(shown, Color(0.35, 0.7, 1.0), 2.5, true)
	if rig != null:
		var at := _to_map(rig.plan_position()).clamp(Vector2.ZERO, size)
		var ahead := Vector2(sin(rig.yaw), -cos(rig.yaw))
		draw_colored_polygon(PackedVector2Array([at + ahead * 10.0, at + ahead.rotated(2.5) * 7.0,
				at + ahead.rotated(-2.5) * 7.0]), Color(1.0, 0.85, 0.2))


## Redraw only when the camera has moved: a redraw makes Godot draw a frame even while the viewer rests.
func _process(_delta: float) -> void:
	if rig == null:
		return
	var at := rig.plan_position()
	var now := Vector3(at.x, at.y, rig.yaw)
	if now != _shown:
		_shown = now
		queue_redraw()


func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var point: Vector2 = ((event as InputEventMouseButton).position - size / 2.0) / _scale + _origin
		picked.emit(point.x, point.y)
		accept_event()
