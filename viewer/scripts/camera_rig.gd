class_name CameraRig
extends Node3D
## Bird (orbit), free flight, walking and map cameras. Yaw is a compass heading: 0 = north, 90° = east.
## Mouse, in every mode: left-drag rotates, right- or middle-drag pans, the wheel zooms at the cursor. The map
## view looks straight down with north up and without perspective, so there left-drag pans too.

signal clicked(at: Vector2)  # left button pressed and released without dragging

enum Mode { BIRD, FLY, WALK, MAP }
enum Drag { NONE, ROTATE, PAN }

const EYE_HEIGHT := 1.7  # [m]
const NAMES := ["bird view", "free flight", "walking", "map view"]
const KEYS: Array[String] = ["bird", "fly", "walk", "map"]  # in options and saved views
const CLICK_SLOP := 5.0  # [px] a press that moves less than this is a click
const TURN := 0.004  # [rad/px]
const ZOOM := 1.15  # per wheel notch
const MIN_DISTANCE := 5.0  # [m] closest bird view
const MIN_SPAN := 10.0  # [m] closest map view

var mode := Mode.BIRD
var camera := Camera3D.new()
var exaggeration := 1.0
var target := Vector3.ZERO  # bird view looks here
var distance := 500.0
var span := 1000.0  # map view: metres from the top of the picture to the bottom
var eye := Vector3.ZERO  # flight and walking position
var yaw := 0.0
var pitch := deg_to_rad(-45.0)
var fly_speed := 30.0

var _bounds := AABB()
var _far := 6000.0  # of the views with perspective
var _drag := Drag.NONE
var _drag_button := MOUSE_BUTTON_NONE
var _press := Vector2.ZERO
var _moved := false
var _grab := Vector3.ZERO  # scene point picked up by a pan


func _ready() -> void:
	camera.near = 0.2
	camera.fov = 60.0
	add_child(camera)


func frame_model(bounds: AABB) -> void:
	_bounds = bounds
	var size := maxf(bounds.size.x, bounds.size.z)
	target = bounds.get_center()
	target.y = bounds.position.y + 20.0
	distance = size * 0.75
	yaw = 0.0
	pitch = deg_to_rad(-50.0)
	mode = Mode.BIRD
	fly_speed = clampf(size / 40.0, 5.0, 200.0)
	_far = maxf(6000.0, size * 6.0)
	_apply()


## Show the whole model again, in the map view if that is in use.
func reset(bounds: AABB) -> void:
	if mode != Mode.MAP:
		frame_model(bounds)
		return
	var window := get_viewport().get_visible_rect().size
	target = bounds.get_center()
	span = maxf(bounds.size.z, bounds.size.x * window.y / window.x) * 1.15
	_apply()


func direction() -> Vector3:
	return Vector3(cos(pitch) * sin(yaw), sin(pitch), -cos(pitch) * cos(yaw))


func set_mode(next: Mode) -> void:
	if next == mode:
		return
	if next == Mode.MAP:
		if mode != Mode.BIRD:
			target = Vector3(eye.x, _bounds.position.y + 20.0, eye.z)
		span = clampf(viewing_distance() * _spread(), MIN_SPAN, _max_span())
		yaw = 0.0
		mode = next
		_apply()
		return
	if mode == Mode.MAP:  # go on from the bird view that shows about the same
		mode = Mode.BIRD
		distance = clampf(span / _spread(), MIN_DISTANCE, _max_distance())
		pitch = deg_to_rad(-50.0)
		_apply()
		if next == Mode.BIRD:
			return
	if mode == Mode.BIRD:
		eye = camera.position
		if next == Mode.WALK:
			eye = target * Vector3(1.0, exaggeration, 1.0)
			pitch = 0.0
	elif next == Mode.BIRD:
		target = Vector3(eye.x, _bounds.position.y + 20.0, eye.z)
		distance = clampf(distance, 50.0, _bounds.size.length())
		pitch = deg_to_rad(-50.0)
	elif next == Mode.WALK:
		pitch = 0.0
	mode = next
	_apply()


## Move to the plan position picked on the overview map: bird view centres on it, else stand there.
func jump_to(x: float, z: float) -> void:
	var ground: Variant = _ground_at(x, z)
	if mode == Mode.BIRD or mode == Mode.MAP:
		target.x = x
		target.z = z
		if ground != null:
			target.y = ground
		distance = minf(distance, maxf(_bounds.size.x, _bounds.size.z) / 4.0)
	else:
		eye.x = x
		eye.z = z
		if mode == Mode.FLY:
			var floor_: float = _bounds.position.y if ground == null else ground
			eye.y = maxf(eye.y, (floor_ + 30.0) * exaggeration)
	_apply()


func place(position_: Vector3, heading_deg: float, pitch_deg: float) -> void:
	mode = Mode.FLY
	eye = position_
	yaw = deg_to_rad(heading_deg)
	pitch = deg_to_rad(pitch_deg)
	_apply()


## Roughly how far away the things in view are [m].
func viewing_distance() -> float:
	if mode == Mode.BIRD:
		return distance
	if mode == Mode.MAP:
		return span
	return maxf(eye.y - _bounds.position.y * exaggeration, 40.0)


## Where the overview map puts the arrow: the middle of a bird view, else where the viewer is.
func plan_position() -> Vector2:
	var at := target if mode == Mode.BIRD or mode == Mode.MAP else eye
	return Vector2(at.x, at.z)


## Scene point under a screen position, or null where the ray misses the model.
func point_under(mouse: Vector2) -> Variant:
	var scale_ := Vector3(1.0, exaggeration, 1.0)
	var from := camera.project_ray_origin(mouse) / scale_
	var ray := (camera.project_ray_normal(mouse) / scale_).normalized()
	var query := PhysicsRayQueryParameters3D.create(from, from + ray * camera.far)
	var hit := get_world_3d().direct_space_state.intersect_ray(query)
	return null if hit.is_empty() else hit["position"] * scale_


func _unhandled_input(event: InputEvent) -> void:
	var button := event as InputEventMouseButton
	if button == null or not button.pressed:
		return
	var notches := button.factor if button.factor > 0.0 else 1.0
	match button.button_index:
		MOUSE_BUTTON_LEFT:
			var modified := button.shift_pressed or button.ctrl_pressed or mode == Mode.MAP
			_start_drag(Drag.PAN if modified else Drag.ROTATE, button)
		MOUSE_BUTTON_RIGHT, MOUSE_BUTTON_MIDDLE:
			_start_drag(Drag.PAN, button)
		MOUSE_BUTTON_WHEEL_UP:
			_wheel(button.position, notches)
		MOUSE_BUTTON_WHEEL_DOWN:
			_wheel(button.position, -notches)


## A drag in progress is followed here, so that it carries on over the on-screen panels.
func _input(event: InputEvent) -> void:
	if _drag == Drag.NONE:
		return
	var button := event as InputEventMouseButton
	if event is InputEventMouseMotion:
		var motion := event as InputEventMouseMotion
		if motion.button_mask & (1 << (_drag_button - 1)) == 0:  # the release was lost
			_drag = Drag.NONE
			return
		_dragged(motion)
	elif button != null and button.button_index == _drag_button and not button.pressed:
		var click := _drag_button == MOUSE_BUTTON_LEFT and not _moved
		_drag = Drag.NONE
		if click:
			clicked.emit(button.position)
	else:
		return
	get_viewport().set_input_as_handled()


func _start_drag(kind: Drag, button: InputEventMouseButton) -> void:
	if _drag != Drag.NONE:
		return
	_drag = kind
	_drag_button = button.button_index
	_press = button.position
	_moved = false
	if kind == Drag.PAN:
		var found: Variant = point_under(button.position)
		if found != null:
			_grab = found
		elif mode == Mode.BIRD or mode == Mode.MAP:
			_grab = target * Vector3(1.0, exaggeration, 1.0)
		else:
			_grab = camera.position + direction() * fly_speed * 5.0


func _dragged(motion: InputEventMouseMotion) -> void:
	var step := motion.relative
	if not _moved:
		if motion.position.distance_to(_press) < CLICK_SLOP:
			return
		_moved = true
		step = motion.position - _press
		if _drag == Drag.ROTATE and mode == Mode.BIRD:
			_pivot_at_centre()
	if _drag == Drag.ROTATE:
		_rotate(step)
	else:
		_pan(motion.position, step)
	_apply()


## Rotate about what is in the middle of the screen. This does not move the camera.
func _pivot_at_centre() -> void:
	var found: Variant = point_under(get_viewport().get_visible_rect().size / 2.0)
	if found == null:
		return
	var away := camera.position.distance_to(found)
	if away >= MIN_DISTANCE and away <= _max_distance():
		distance = away
		target = found / Vector3(1.0, exaggeration, 1.0)


func _rotate(step: Vector2) -> void:
	yaw += step.x * TURN
	var low := -1.5 if mode == Mode.BIRD else -1.55
	var high := -0.1 if mode == Mode.BIRD else 1.55
	pitch = clampf(pitch - step.y * TURN, low, high)


## Move the camera so that the scene follows the cursor.
func _pan(mouse: Vector2, step: Vector2) -> void:
	if mode == Mode.BIRD or mode == Mode.MAP:
		var from: Variant = _on_level(mouse - step, _grab.y)
		var to: Variant = _on_level(mouse, _grab.y)
		if from != null and to != null:
			var shift: Vector3 = (from - to) * Vector3(1.0, 0.0, 1.0)
			target += shift.limit_length(maxf(distance, span))
		return
	var furthest := 50.0 if mode == Mode.WALK else camera.far
	var depth := clampf((_grab - camera.position).dot(direction()), 2.0, furthest)
	var height := get_viewport().get_visible_rect().size.y
	var per_pixel := 2.0 * depth * tan(deg_to_rad(camera.fov) / 2.0) / height
	# Walking stays on the ground, so dragging down steps forward.
	var up := camera.basis.y if mode == Mode.FLY else Vector3(sin(yaw), 0.0, -cos(yaw))
	eye += (up * step.y - camera.basis.x * step.x) * per_pixel


## Where the ray through a screen position meets a level plane, or null if it never does.
func _on_level(mouse: Vector2, level: float) -> Variant:
	var from := camera.project_ray_origin(mouse)
	var ray := camera.project_ray_normal(mouse)
	if absf(ray.y) < 0.02:
		return null
	var along := (level - from.y) / ray.y
	return from + ray * along if along > 0.0 else null


## Zoom toward the cursor. In flight and walking, the wheel sets the speed while a button is held.
func _wheel(mouse: Vector2, notches: float) -> void:
	var remaining := pow(ZOOM, -notches)  # part of the way to the cursor that is left
	var found: Variant = point_under(mouse)
	if mode == Mode.MAP:
		var at: Variant = _on_level(mouse, target.y * exaggeration)
		var next := clampf(span * remaining, MIN_SPAN, _max_span())
		if at != null:  # what is under the cursor stays there
			target.x = at.x + (target.x - at.x) * next / span
			target.z = at.z + (target.z - at.z) * next / span
		span = next
	elif mode == Mode.BIRD:
		var scale_ := Vector3(1.0, exaggeration, 1.0)
		var centre := target * scale_
		if found == null:
			found = _on_level(mouse, centre.y)
		var anchor: Vector3 = centre if found == null else found
		anchor = centre + (anchor - centre).limit_length(distance * 3.0)
		var next := clampf(distance * remaining, MIN_DISTANCE, _max_distance())
		target = (anchor + (centre - anchor) * (next / distance)) / scale_
		distance = next
	elif _drag != Drag.NONE:
		fly_speed = clampf(fly_speed / remaining, 1.0, 1000.0)
	else:
		var longest := maxf(fly_speed * 10.0, 20.0)
		var room: float = longest if found == null else camera.position.distance_to(found)
		room = clampf(room, 2.0 if notches > 0.0 else 20.0, longest)
		var step := camera.project_ray_normal(mouse) * room * (1.0 - remaining)
		eye += step if mode == Mode.FLY else step * Vector3(1.0, 0.0, 1.0)
	_apply()


func _max_distance() -> float:
	return _bounds.size.length() * 3.0


func _max_span() -> float:
	return maxf(_bounds.size.length() * 3.0, MIN_SPAN)


## Metres of picture height that the views with perspective show for each metre of distance.
func _spread() -> float:
	return 2.0 * tan(deg_to_rad(camera.fov) / 2.0)


## Where the camera is and what it looks at, for a saved view. `target` is before the exaggeration.
func view() -> Dictionary:
	var looked := target
	var away := distance
	if mode == Mode.FLY or mode == Mode.WALK:
		var scale_ := Vector3(1.0, exaggeration, 1.0)
		var found: Variant = point_under(get_viewport().get_visible_rect().size / 2.0)
		away = 200.0 if found == null else clampf(camera.position.distance_to(found), MIN_DISTANCE, _max_distance())
		looked = (eye + direction() * away) / scale_
	return {
		"mode": KEYS[mode], "target": [looked.x, looked.y, looked.z], "distance": away, "span": span,
		"yaw": yaw, "pitch": pitch, "exaggeration": exaggeration,
	}


## Go to a view as view() gives it.
func set_view(saved: Dictionary) -> void:
	mode = maxi(KEYS.find(str(saved.get("mode"))), 0) as Mode
	exaggeration = float(saved.get("exaggeration", 1.0))
	var looked: Array = saved["target"]
	target = Vector3(looked[0], looked[1], looked[2])
	distance = float(saved.get("distance", distance))
	span = float(saved.get("span", span))
	yaw = float(saved.get("yaw", 0.0))
	pitch = float(saved.get("pitch", pitch))
	if mode == Mode.FLY or mode == Mode.WALK:
		eye = target * Vector3(1.0, exaggeration, 1.0) - direction() * distance
	_apply()


func _process(delta: float) -> void:
	var move := Vector2(
			float(Input.is_physical_key_pressed(KEY_D)) - float(Input.is_physical_key_pressed(KEY_A)),
			float(Input.is_physical_key_pressed(KEY_W)) - float(Input.is_physical_key_pressed(KEY_S)))
	var rise := float(Input.is_physical_key_pressed(KEY_E)) - float(Input.is_physical_key_pressed(KEY_Q))
	var fast := 4.0 if Input.is_physical_key_pressed(KEY_SHIFT) else 1.0
	var forward := Vector3(sin(yaw), 0.0, -cos(yaw))
	var right := Vector3(cos(yaw), 0.0, sin(yaw))
	match mode:
		Mode.BIRD:
			target += (right * move.x + forward * move.y) * distance * 0.6 * fast * delta
		Mode.MAP:
			target += (right * move.x + forward * move.y) * span * 0.6 * fast * delta
		Mode.FLY:
			eye += (right * move.x + direction() * move.y + Vector3.UP * rise) * fly_speed * fast * delta
		Mode.WALK:
			eye += (right * move.x + forward * move.y) * 1.5 * fast * fast * delta
	_apply()


func _physics_process(_delta: float) -> void:
	if mode != Mode.WALK:
		return
	var ground: Variant = _ground_at(eye.x, eye.z)
	if ground != null:
		eye.y = float(ground) * exaggeration + EYE_HEIGHT


## Elevation of the model at a plan position, before exaggeration, or null off the model.
func _ground_at(x: float, z: float) -> Variant:
	var query := PhysicsRayQueryParameters3D.create(
			Vector3(x, _bounds.end.y + 500.0, z), Vector3(x, _bounds.position.y - 500.0, z))
	var hit := get_world_3d().direct_space_state.intersect_ray(query)
	return null if hit.is_empty() else hit["position"].y


func _apply() -> void:
	if mode == Mode.MAP:
		var top := _bounds.end.y * exaggeration + maxf(span * 0.5, 50.0)  # well above all of the model
		camera.projection = Camera3D.PROJECTION_ORTHOGONAL
		camera.size = span
		camera.far = top - _bounds.position.y * exaggeration + 100.0
		camera.transform = Transform3D(Basis.looking_at(Vector3.DOWN, Vector3.FORWARD),  # north up
				Vector3(target.x, top, target.z))
		return
	camera.projection = Camera3D.PROJECTION_PERSPECTIVE
	camera.far = _far
	var position_ := eye
	if mode == Mode.BIRD:
		position_ = target * Vector3(1.0, exaggeration, 1.0) - direction() * distance
	var forward := direction()
	var up := Vector3.UP if absf(forward.y) < 0.999 else Vector3(sin(yaw), 0.0, -cos(yaw))
	camera.transform = Transform3D(Basis.looking_at(forward, up), position_)
