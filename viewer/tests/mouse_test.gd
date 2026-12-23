extends SceneTree
## Drive the viewer with mouse events: godot --headless --script res://tests/mouse_test.gd -- file

const NEAR := 2.0  # [px]
const CHECKS := 49  # a script error skips checks without failing, so count them

var _main: Node
var _rig: CameraRig
var _clicks := 0
var _failures := 0
var _checks := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	root.size = Vector2i(1920, 1080)
	_main = load("res://scenes/main.tscn").instantiate()
	root.add_child(_main)
	for i in 5:
		await physics_frame
	while _main.package == null:  # read in the background
		await process_frame
	_rig = _main.rig
	_rig.clicked.connect(func(_at: Vector2) -> void: _clicks += 1)
	_bird_view()
	_main._set_exaggeration(3.0)
	_pan_keeps_hold("exaggerated pan")
	_main._set_exaggeration(1.0)
	_flight()
	_walking()
	_map_view()
	_overview_map()
	_reopen()
	_escape()
	var passed := _failures == 0 and _checks == CHECKS
	print("MOUSE ok" if passed else "MOUSE %d failures in %d of %d checks" % [_failures, _checks, CHECKS])
	quit(0 if passed else 1)


## Bird view of the middle cross-section, so that there is ground under the screen centre.
func _aim() -> void:
	var sections: Array = _main.package.manifest["sections"]
	var points: Array = sections[sections.size() / 2]["points"]
	var middle: Array = points[points.size() / 2]
	_rig.frame_model(_main.builder._bounds())
	_rig.target = Vector3(middle[0], middle[1], middle[2])
	_rig.distance = 80.0
	_rig._apply()


func _bird_view() -> void:
	var centre := Vector2(root.get_visible_rect().size) / 2.0
	_pan_keeps_hold("right-drag pan")
	_pan_keeps_hold("middle-drag pan", MOUSE_BUTTON_MIDDLE)
	_pan_keeps_hold("shift-drag pan", MOUSE_BUTTON_LEFT, true)

	_aim()
	var at := centre + Vector2(180, 60)
	var held: Vector3 = _rig.point_under(at)
	var before := _rig.distance
	_wheel(at, MOUSE_BUTTON_WHEEL_UP, 3)
	_check(_rig.distance < before * 0.7, "wheel up zooms in")
	_check(_on_screen(held).distance_to(at) < NEAR, "zoom in keeps the point under the cursor")
	_wheel(at, MOUSE_BUTTON_WHEEL_DOWN, 3)
	_check(absf(_rig.distance - before) < 0.01 * before, "wheel down zooms back out")
	_check(_on_screen(held).distance_to(at) < NEAR, "zoom out keeps the point under the cursor")

	_aim()
	var pivot: Vector3 = _rig.point_under(centre)
	var yaw := _rig.yaw
	var pitch := _rig.pitch
	_drag(centre + Vector2(-100, 50), Vector2(200, 60), MOUSE_BUTTON_LEFT)
	_check(is_equal_approx(_rig.yaw, yaw + 200 * CameraRig.TURN), "left-drag turns the view")
	_check(_rig.pitch < pitch, "dragging down looks from higher up")
	_check(_on_screen(pivot).distance_to(centre) < NEAR, "the view orbits the screen centre")

	var camera := _rig.camera.transform
	_clicks = 0
	_drag(centre, Vector2(2, 1), MOUSE_BUTTON_LEFT)
	_check(_clicks == 1 and _rig.camera.transform.is_equal_approx(camera), "a click does not move")
	_drag(centre, Vector2(40, 0), MOUSE_BUTTON_LEFT)
	_check(_clicks == 1, "a drag is not a click")

	_aim()
	_main.hud.probe.close()
	_drag(centre, Vector2.ZERO, MOUSE_BUTTON_LEFT)
	_check(_main.hud.probe.visible, "clicking a cross-section opens it")

	var over_map: Vector2 = _main.hud.map.get_global_rect().get_center()
	_pan_keeps_hold("a pan that ends on the map panel", MOUSE_BUTTON_RIGHT, false, over_map - centre)


func _flight() -> void:
	_aim()
	_rig.set_mode(CameraRig.Mode.FLY)
	var at := Vector2(root.get_visible_rect().size) / 2.0 + Vector2(120, 90)
	var held: Vector3 = _rig.point_under(at)
	var away := _rig.eye.distance_to(held)
	_wheel(at, MOUSE_BUTTON_WHEEL_UP, 2)
	_check(_rig.eye.distance_to(held) < away, "wheel moves toward the cursor in flight")
	_check(_on_screen(held).distance_to(at) < NEAR, "flight zoom keeps the point under the cursor")
	var eye := _rig.eye
	var yaw := _rig.yaw
	_drag(at, Vector2(-150, -30), MOUSE_BUTTON_LEFT)
	_check(_rig.eye.is_equal_approx(eye) and _rig.yaw < yaw, "left-drag looks around in flight")
	yaw = _rig.yaw
	_drag(at, Vector2(100, 40), MOUSE_BUTTON_RIGHT)
	_check(not _rig.eye.is_equal_approx(eye) and is_equal_approx(_rig.yaw, yaw), "right-drag pans in flight")
	var speed := _rig.fly_speed
	_button(at, MOUSE_BUTTON_LEFT, true)
	_wheel(at, MOUSE_BUTTON_WHEEL_UP, 1)
	_button(at, MOUSE_BUTTON_LEFT, false)
	_check(_rig.fly_speed > speed, "wheel with a button held sets the speed")


func _walking() -> void:
	_aim()
	_rig.set_mode(CameraRig.Mode.WALK)
	var at := Vector2(root.get_visible_rect().size) / 2.0 + Vector2(0, 200)
	var eye := _rig.eye
	_drag(at, Vector2(80, 80), MOUSE_BUTTON_RIGHT)
	_check(_rig.eye.distance_to(eye) > 0.01 and is_equal_approx(_rig.eye.y, eye.y), "walking pan is level")
	eye = _rig.eye
	_wheel(at, MOUSE_BUTTON_WHEEL_UP, 1)
	_check(_rig.eye.distance_to(eye) > 0.01 and is_equal_approx(_rig.eye.y, eye.y), "walking zoom is level")


## The map view: no perspective, so lengths are exact, and the mouse moves and zooms but never turns it.
func _map_view() -> void:
	_aim()
	_rig.set_mode(CameraRig.Mode.MAP)
	_check(_rig.camera.projection == Camera3D.PROJECTION_ORTHOGONAL, "the map view has no perspective")
	var window := Vector2(root.get_visible_rect().size)
	var centre := window / 2.0
	var per_pixel := _rig.span / window.y
	var low := _rig.target + Vector3(0, -3, 0)
	var high := _rig.target + Vector3(60, 40, -80)  # 100 m away in plan, and higher
	_check(absf(_on_screen(low).distance_to(_on_screen(high)) - 100.0 / per_pixel) < 0.01,
			"100 m in plan is 100 m on the scale, at any height")
	var at := centre + Vector2(150, -90)
	var held: Vector3 = _rig.point_under(at)
	_wheel(at, MOUSE_BUTTON_WHEEL_UP, 3)
	_check(_rig.span < per_pixel * window.y and _on_screen(held).distance_to(at) < NEAR,
			"zoom keeps the point under the cursor")
	held = _rig.point_under(centre)
	_drag(centre, Vector2(120, 60), MOUSE_BUTTON_LEFT)
	_check(_on_screen(held).distance_to(centre + Vector2(120, 60)) < NEAR, "left-drag pans the map")
	_check(_rig.yaw == 0.0 and absf(_rig.camera.basis.z.dot(Vector3.UP) - 1.0) < 1e-5, "and never turns it")
	var span := _rig.span
	_rig.set_mode(CameraRig.Mode.BIRD)
	_check(absf(_rig.distance * _rig._spread() - span) < 0.01 * span, "the bird view shows as much again")
	_rig.set_mode(CameraRig.Mode.MAP)
	_rig.reset(_main.builder._bounds())
	var bounds: AABB = _main.builder._bounds()
	_check(root.get_visible_rect().has_point(_on_screen(bounds.position))
			and root.get_visible_rect().has_point(_on_screen(bounds.end)), "reset shows all of the model")
	_check(ScaleBar.step(730.0, false) == [500.0, "500 m"] and ScaleBar.step(2600.0, false) == [2000.0, "2 km"]
			and ScaleBar.step(100.0, true)[1] == "200 ft", "the scale bar takes a round length")


## A click on the overview map takes the arrow, and the view, to that spot.
func _overview_map() -> void:
	var centre := Vector2(root.get_visible_rect().size) / 2.0
	var map: MapView = _main.hud.map
	var line: Array = _main.package.manifest["reaches"][0]["centerline"]
	for mode: CameraRig.Mode in [CameraRig.Mode.BIRD, CameraRig.Mode.FLY, CameraRig.Mode.WALK, CameraRig.Mode.MAP]:
		_aim()
		_rig.set_mode(mode)
		for part: int in [5, 1]:  # two places along the first reach
			var spot: Array = line[line.size() * part / 6]
			var pixel := map.global_position + map._to_map(Vector2(spot[0], spot[1]))
			_drag(pixel, Vector2.ZERO, MOUSE_BUTTON_LEFT)
			var arrow := map.global_position + map._to_map(_rig.plan_position())
			_check(arrow.distance_to(pixel) < NEAR, "%s: the arrow goes to the click" % CameraRig.NAMES[mode])
			if mode != CameraRig.Mode.BIRD and mode != CameraRig.Mode.MAP:
				continue
			var ground: Variant = _rig._ground_at(spot[0], spot[1])
			var at := Vector2.INF if ground == null else _on_screen(Vector3(spot[0], ground, spot[1]))
			_check(at.distance_to(centre) < NEAR, "the view is centred on the clicked spot")


## Opening another file keeps the colour mode that the legend shows.
func _reopen() -> void:
	_main._set_color_mode(2)
	_main.open_now(OS.get_cmdline_user_args()[0])
	var shown: int = _main.builder.water_material.get_shader_parameter("color_mode")
	_check(shown == 2, "the colour mode survives opening a file")


## Esc asks before closing.
func _escape() -> void:
	_main.hud.probe.close()
	var key := InputEventKey.new()
	key.physical_keycode = KEY_ESCAPE
	key.pressed = true
	root.push_input(key, true)
	_check(_main._quit.visible, "Esc asks before closing")
	_main._quit.hide()


func _pan_keeps_hold(
		what: String, button := MOUSE_BUTTON_RIGHT, shift := false, move := Vector2(150, 80)) -> void:
	_aim()
	var from := Vector2(root.get_visible_rect().size) / 2.0
	var held: Vector3 = _rig.point_under(from)
	var heading := Vector2(_rig.yaw, _rig.pitch)
	_drag(from, move, button, shift)
	_check(_on_screen(held).distance_to(from + move) < NEAR, what + " keeps hold of the point")
	_check(Vector2(_rig.yaw, _rig.pitch) == heading, what + " does not rotate")


func _on_screen(point: Vector3) -> Vector2:
	return _rig.camera.unproject_position(point)


func _drag(from: Vector2, move: Vector2, button: MouseButton, shift := false) -> void:
	_button(from, button, true, shift)
	var at := from
	for i in 5:
		var motion := InputEventMouseMotion.new()
		at += move / 5.0
		motion.position = at
		motion.global_position = at
		motion.relative = move / 5.0
		motion.button_mask = (1 << (button - 1)) as MouseButtonMask
		motion.shift_pressed = shift
		root.push_input(motion, true)
	_button(at, button, false, shift)


func _wheel(at: Vector2, button: MouseButton, notches: int) -> void:
	for i in notches:
		_button(at, button, true)
		_button(at, button, false)


func _button(at: Vector2, button: MouseButton, pressed: bool, shift := false) -> void:
	var event := InputEventMouseButton.new()
	event.position = at
	event.global_position = at
	event.button_index = button
	event.pressed = pressed
	event.shift_pressed = shift
	root.push_input(event, true)


func _check(passed: bool, what: String) -> void:
	_checks += 1
	print("  %s  %s" % ["pass" if passed else "FAIL", what])
	if not passed:
		_failures += 1
