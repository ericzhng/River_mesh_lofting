class_name CameraRig
extends Node3D
## Bird (orbit), free flight and walking cameras. Yaw is a compass heading: 0 = north, 90° = east.

enum Mode { BIRD, FLY, WALK }

const EYE_HEIGHT := 1.7  # [m]
const NAMES := ["bird view", "free flight", "walking"]

var mode := Mode.BIRD
var camera := Camera3D.new()
var exaggeration := 1.0
var target := Vector3.ZERO  # bird view looks here
var distance := 500.0
var eye := Vector3.ZERO  # flight and walking position
var yaw := 0.0
var pitch := deg_to_rad(-45.0)
var fly_speed := 30.0

var _bounds := AABB()
var _looking := false
var _panning := false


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
	camera.far = maxf(6000.0, size * 6.0)
	_apply()


func direction() -> Vector3:
	return Vector3(cos(pitch) * sin(yaw), sin(pitch), -cos(pitch) * cos(yaw))


func set_mode(next: Mode) -> void:
	if next == mode:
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


## Move to the plan position picked on the overview map.
func jump_to(x: float, z: float) -> void:
	if mode == Mode.BIRD:
		target.x = x
		target.z = z
		distance = minf(distance, maxf(_bounds.size.x, _bounds.size.z) / 4.0)
	else:
		eye.x = x
		eye.z = z
		if mode == Mode.FLY:
			eye.y = maxf(eye.y, (_bounds.position.y + 30.0) * exaggeration)
	_apply()


func place(position_: Vector3, heading_deg: float, pitch_deg: float) -> void:
	mode = Mode.FLY
	eye = position_
	yaw = deg_to_rad(heading_deg)
	pitch = deg_to_rad(pitch_deg)
	_apply()


func plan_position() -> Vector2:
	return Vector2(camera.position.x, camera.position.z)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var button := (event as InputEventMouseButton)
		if button.button_index == MOUSE_BUTTON_RIGHT:
			_looking = button.pressed
		elif button.button_index == MOUSE_BUTTON_MIDDLE:
			_panning = button.pressed
		elif button.pressed and button.button_index == MOUSE_BUTTON_WHEEL_UP:
			_wheel(1.0 / 1.15)
		elif button.pressed and button.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_wheel(1.15)
	elif event is InputEventMouseMotion:
		var motion := (event as InputEventMouseMotion).relative
		if _looking:
			yaw += motion.x * 0.004
			var low := -1.5 if mode == Mode.BIRD else -1.55
			var high := -0.1 if mode == Mode.BIRD else 1.55
			pitch = clampf(pitch - motion.y * 0.004, low, high)
		elif _panning and mode == Mode.BIRD:
			var right := direction().cross(Vector3.UP).normalized()
			var forward := Vector3(sin(yaw), 0.0, -cos(yaw))
			target += (-right * motion.x + forward * motion.y) * distance * 0.0012


func _wheel(factor: float) -> void:
	if mode == Mode.BIRD:
		distance = clampf(distance * factor, 5.0, _bounds.size.length() * 3.0)
	else:
		fly_speed = clampf(fly_speed / factor, 1.0, 1000.0)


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
		Mode.FLY:
			eye += (right * move.x + direction() * move.y + Vector3.UP * rise) * fly_speed * fast * delta
		Mode.WALK:
			eye += (right * move.x + forward * move.y) * 1.5 * fast * fast * delta
	_apply()


func _physics_process(_delta: float) -> void:
	if mode != Mode.WALK:
		return
	var top := _bounds.end.y + 500.0
	var query := PhysicsRayQueryParameters3D.create(
			Vector3(eye.x, top, eye.z), Vector3(eye.x, _bounds.position.y - 500.0, eye.z))
	var hit := get_world_3d().direct_space_state.intersect_ray(query)
	if not hit.is_empty():
		eye.y = float(hit["position"].y) * exaggeration + EYE_HEIGHT


func _apply() -> void:
	var position_ := eye
	if mode == Mode.BIRD:
		position_ = target * Vector3(1.0, exaggeration, 1.0) - direction() * distance
	var forward := direction()
	var up := Vector3.UP if absf(forward.y) < 0.999 else Vector3(sin(yaw), 0.0, -cos(yaw))
	camera.transform = Transform3D(Basis.looking_at(forward, up), position_)
