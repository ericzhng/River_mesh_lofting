extends Node3D
## River Viewer. Usage: viewer -- [model.river] [--shot out.png] [--time s] [--mode bird|fly|walk|map]
## [--cam x,y,z,heading,pitch] [--look x,z,distance,heading,pitch] [--color 0..4] [--probe n]
## [--cell n] [--overlay] [--maximum] [--long-profile] [--exaggeration k] [--ground 0] [--tracers 0|arrows] [--frames n] [--bench n]
## [--size WxH] [--quality low|medium|high] [--sun heading,height] [--hud 0]
## [--water clear|natural|silty|muddy] [--limit top-of-colour-scale] [--view saved-view]
## [--figure out.png] [--tour out.mp4|avi] [--seconds view-to-view] [--title t] [--rays 0|1]

const WARM_UP := 60  # frames drawn before a timing starts
const REST_AFTER := 30  # frames without a change before drawing stops
const REST_FPS := 30  # how often input is looked for while nothing is drawn
const VIDEO_FPS := 30
const SETTLE := 12  # frames for shadows, reflections and streaks in a new view

var package: RiverPackage
var playback := Playback.new()
var builder: RiverBuilder
var rig := CameraRig.new()
var hud := Hud.new()
var scenery := Scenery.new()
var views := SavedViews.new()
var figures := FigureDialogs.new()

var _color_mode := 0
var _maximum_at := 0.0  # model time when the maximum view was opened
var _limits := {}  # colour mode -> fixed top of its scale, in display units
var _options := {}
var _frame := 0
var _bench_start := 0
var _render_ms := {"gpu": 0.0, "cpu": 0.0}  # summed over the timed frames
var _load_seconds := 0.0
var _reading: RiverPackage  # a package being read in the background
var _reader: Thread
var _read_since := 0  # [us]
var _still := 0  # frames since something changed
var _seen := Transform3D()  # where the camera was in the last frame
var _dialog := FileDialog.new()
var _quit := ConfirmationDialog.new()
var _limit := ConfirmationDialog.new()  # asks for the top of the colour scale
var _limit_box := SpinBox.new()
var _path := ""  # of the package shown
var _opening := ""  # of the one being read
var _export: Export  # while a picture or a video is made
var _stop_export := false
var _rays: RayReflections  # ray-traced reflections; null while off


func _ready() -> void:
	_options = _parse(OS.get_cmdline_user_args())
	# A package dropped on the .exe arrives as an ordinary argument, without the "--" separator.
	for argument in OS.get_cmdline_args():
		if argument.ends_with(".river") and not _options.has("file"):
			_options["file"] = argument
	add_child(scenery)
	add_child(rig)
	add_child(hud)
	_set_up_picture()
	rig.clicked.connect(_on_clicked)
	hud.toolbar.chosen.connect(_do)
	hud.toolbar.state = _state
	hud.map_picked.connect(func(x: float, z: float) -> void: rig.jump_to(x, z))
	_dialog.file_mode = FileDialog.FILE_MODE_OPEN_FILE
	_dialog.access = FileDialog.ACCESS_FILESYSTEM
	_dialog.filters = PackedStringArray(["*.river ; River packages"])
	_dialog.use_native_dialog = true
	_dialog.file_selected.connect(open)
	add_child(_dialog)
	_quit.dialog_text = "Close River Viewer?"
	_quit.ok_button_text = "Close"
	_quit.confirmed.connect(func() -> void: get_tree().quit())
	add_child(_quit)
	_limit.title = "Top of the colour scale"
	var column := VBoxContainer.new()
	var label := Label.new()
	label.text = "In the units of the project. 0 takes it from the results."
	column.add_child(label)
	_limit_box.max_value = 100000.0
	_limit_box.step = 0.01
	column.add_child(_limit_box)
	_limit.add_child(column)
	_limit.register_text_enter(_limit_box.get_line_edit())
	_limit.confirmed.connect(func() -> void:
		_limit_box.apply()
		_limits[_color_mode] = _limit_box.value
		_apply_scale()
		_wake())
	add_child(_limit)
	add_child(figures)
	figures.view_named.connect(_save_view)
	figures.picture_asked.connect(func(path: String, size: Vector2i, title: String, marked: bool) -> void:
		_report_export(await make_picture(path, size, title, marked), path))
	figures.video_asked.connect(
			func(path: String, size: Vector2i, seconds: float, title: String, marked: bool) -> void:
				_report_export(await record(path, size, seconds, title, marked), path))
	get_window().files_dropped.connect(func(files: PackedStringArray) -> void: open(files[0]))
	get_viewport().size_changed.connect(_wake)
	if _unattended():
		# For a picture or a video, --size is that of the file, not of the window.
		_set_window("1920x1080" if _exporting_from_command_line() else str(_options.get("size", "1920x1080")))
		DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
		RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(), true)
	if _options.has("file"):
		open(_options["file"])
	else:
		_dialog.popup_centered_ratio(0.6)


## Whether the command line asks for something and then to quit; the user's settings are left alone.
func _unattended() -> bool:
	return _options.has("shot") or _options.has("bench") or _exporting_from_command_line()


func _exporting_from_command_line() -> bool:
	return _options.has("figure") or _options.has("tour")


## A window of exactly the asked size, for scripted pictures and timing.
func _set_window(size: String) -> void:
	var parts := size.split("x")
	var wanted := Vector2i(int(parts[0]), int(parts[1]))
	DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
	var screen := DisplayServer.screen_get_size()
	if wanted.x >= screen.x or wanted.y >= screen.y:  # a frame would not fit on the screen
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, true)
		DisplayServer.window_set_position(DisplayServer.screen_get_position())
	DisplayServer.window_set_size(wanted)


func _parse(args: PackedStringArray) -> Dictionary:
	var options := {}
	var i := 0
	while i < args.size():
		var arg := args[i]
		if arg in ["--overlay", "--maximum", "--long-profile"]:
			options[arg.substr(2)] = true
		elif arg.begins_with("--") and i + 1 < args.size():
			options[arg.substr(2)] = args[i + 1]
			i += 1
		else:
			options["file"] = arg
		i += 1
	return options


## Open a package: read it in the background, with a progress bar, then show it.
func open(path: String) -> void:
	if _reading != null or _export != null:
		return  # one at a time
	_opening = path
	_read_since = Time.get_ticks_usec()
	_reading = RiverPackage.new()
	_reader = Thread.new()
	_reader.start(_reading.read.bind(path))
	hud.show_loading("Opening %s" % path.get_file(), 0.0)


## Open a package and show it before returning.
func open_now(path: String) -> void:
	_read_since = Time.get_ticks_usec()
	_opening = path
	_show(RiverPackage.load_file(path))


func _finish_reading() -> void:
	hud.show_loading(hud.loading_text(), _reading.progress)
	if _reader.is_alive():
		return
	_reader.wait_to_finish()
	var loaded := _reading
	_reading = null
	loaded.unpack()  # rendering resources are made on this thread
	hud.hide_loading()
	_show(loaded)


func _exit_tree() -> void:
	_drop_rays()
	if _reading != null:
		_reader.wait_to_finish()


func _show(loaded: RiverPackage) -> void:
	if not loaded.error.is_empty():
		push_error(loaded.error)
		if _exporting_from_command_line():
			get_tree().quit(1)
			return
		OS.alert(loaded.error, "River Viewer")
		return
	_drop_rays()  # they hold the meshes of the package before
	if builder != null:
		builder.bodies.queue_free()
		builder.queue_free()
	package = loaded
	_path = _opening
	views.load_beside(_path)
	figures.setup(_path, str(package.manifest["name"]))
	playback.setup(package)
	builder = RiverBuilder.new()
	add_child(builder.bodies)
	add_child(builder)
	builder.build(package)
	var bounds := builder._bounds()
	rig.exaggeration = 1.0
	rig.frame_model(bounds)
	scenery.fit(bounds)
	hud.setup(package, playback, rig)
	_set_color_mode(_color_mode)  # the new water material starts realistic
	builder.set_water(scenery.water)
	builder.set_reflections(Scenery.REFLECTIONS[scenery.quality])
	if scenery.rays:
		_start_rays()
	_load_seconds = (Time.get_ticks_usec() - _read_since) / 1e6
	# What could not be read is said on opening; not in scripted pictures.
	hud.notes.visible = not (package.manifest["notes"].is_empty() or _unattended())
	_apply_options()
	_wake()
	if _exporting_from_command_line():
		_export_and_quit.call_deferred()


func _numbers(text: String) -> PackedFloat64Array:
	return PackedFloat64Array(Array(text.split(",")).map(func(v: String) -> float: return v.to_float()))


## Go to the asked time and stop there.
func _apply_time() -> void:
	if _options.has("time"):
		playback.seek(float(_options["time"]))
		playback.playing = false


func _apply_options() -> void:
	if _options.has("view"):  # first, so that other options change it
		var saved := views.find(str(_options["view"]))
		if saved.is_empty():
			push_error("No saved view '%s'; there are: %s" % [_options["view"], ", ".join(views.names())])
		else:
			apply_view(saved)
	_apply_time()
	if _options.has("bench"):
		playback.playing = true  # timed while running; _scripted() stops it again for the picture
	if _options.has("maximum"):
		_set_maximum(true)
	if _options.has("color"):
		if _options.has("limit"):
			_limits[int(_options["color"])] = float(_options["limit"])
		_set_color_mode(int(_options["color"]))
	if _options.has("exaggeration"):
		_set_exaggeration(float(_options["exaggeration"]))
	if _options.has("mode"):
		rig.set_mode(maxi(CameraRig.KEYS.find(_options["mode"]), 0) as CameraRig.Mode)
		if rig.mode == CameraRig.Mode.MAP:
			rig.reset(builder._bounds())  # all of the model
	if _options.has("look"):
		var v := _numbers(_options["look"])
		rig.target.x = v[0]
		rig.target.z = v[1]
		rig.distance = v[2]
		rig.yaw = deg_to_rad(v[3])
		rig.pitch = deg_to_rad(v[4])
	if _options.has("cam"):
		var v := _numbers(_options["cam"])
		rig.place(Vector3(v[0], v[1], v[2]), v[3], v[4])
	if _options.has("probe"):
		hud.probe.open(int(_options["probe"]))
	if _options.has("cell"):
		hud.probe.open_cell(int(_options["cell"]))
	if _options.has("long-profile"):
		hud.show_profile(true)
	if _options.has("overlay"):
		builder.set_overlay(true)
	if _options.get("ground", "1") == "0" and builder.ground_node != null:
		builder.ground_node.visible = false
	match str(_options.get("tracers", "1")):
		"0": builder.tracer_kind = RiverBuilder.NO_TRACERS
		"arrows": builder.tracer_kind = RiverBuilder.ARROWS_SHOWN
	if _options.get("hud", "1") == "0":
		hud.visible = false


## Quality level, sun, water and reflections: as last chosen, unless a scripted run or the command line says
## otherwise.
func _set_up_picture() -> void:
	scenery.quality = Scenery.for_this_computer()
	if not _unattended():
		scenery.load_settings()
	if _options.has("quality"):
		scenery.quality = maxi(Scenery.NAMES.find(_options["quality"]), 0) as Scenery.Quality
	if _options.has("sun"):
		var v := _numbers(_options["sun"])
		scenery.turn_sun(v[0] - scenery.sun_heading, v[1] - scenery.sun_height)
	if _options.has("water"):
		scenery.water = maxi(WaterLook.NAMES.find(_options["water"]), 0)
	if _options.has("rays"):
		scenery.rays = _options["rays"] == "1"
	scenery.apply(get_viewport())
	hud.quality = Scenery.NAMES[scenery.quality]
	hud.water = WaterLook.NAMES[scenery.water]


func _set_water(kind: int) -> void:
	scenery.water = posmod(kind, WaterLook.NAMES.size())
	scenery.save_settings()
	hud.water = WaterLook.NAMES[scenery.water]
	if builder != null:
		builder.set_water(scenery.water)


func _set_quality(level: int) -> void:
	scenery.quality = posmod(level, Scenery.NAMES.size()) as Scenery.Quality
	scenery.apply(get_viewport())
	scenery.save_settings()
	hud.quality = Scenery.NAMES[scenery.quality]
	if builder != null:
		builder.set_reflections(Scenery.REFLECTIONS[scenery.quality])


## Ray-traced reflections on or off, where the card can trace rays.
func _set_rays(on: bool) -> void:
	scenery.rays = on
	scenery.save_settings()
	_drop_rays()
	if on:
		_start_rays()


func _start_rays() -> void:
	if not RayReflections.supported():
		push_warning("This graphics card or driver cannot trace rays; the water keeps its usual reflections.")
		return
	_rays = RayReflections.new()
	_rays.setup(builder.solids, package)
	scenery.light_rays(_rays)
	scenery.set_effect(_rays)
	builder.set_rays(_rays.texture)


func _drop_rays() -> void:
	if _rays == null:
		return
	scenery.set_effect(null)
	if builder != null:
		builder.set_rays(null)
	_rays.dispose()
	_rays = null


func _turn_sun(heading: float, height: float) -> void:
	scenery.turn_sun(heading, height)
	scenery.save_settings()


func _set_color_mode(mode: int) -> void:
	# The change mode needs a package baked with a second plan.
	var modes := Hud.COLOR_MODES.size() - (1 if package.comparison.is_empty() else 0)
	_color_mode = posmod(mode, modes)
	if _color_mode == 2 and package.maximum:
		_color_mode = 3  # nothing flows at the maximum
	builder.set_color_mode(_color_mode)
	scenery.set_map(_color_mode > 0)
	_apply_scale()


## Show the highest water of the run instead of a time. Playing, or moving the time, leaves it again.
func _set_maximum(on: bool) -> void:
	if on and not package.has_maximum:
		push_warning("This package holds no maxima; bake it again to see the maximum flood.")
		return
	package.maximum = on
	if on:
		playback.playing = false
		_maximum_at = playback.time
	_wake()
	_set_color_mode(_color_mode)  # the scale takes its title, and velocity gives way


func _apply_scale() -> void:
	if _color_mode == 0:
		return
	var bands := ColorMap.of(package, _color_mode, float(_limits.get(_color_mode, 0.0)))
	builder.set_scale_bands(bands)
	hud.legend.show_scale(bands)


func _set_exaggeration(value: float) -> void:
	rig.exaggeration = clampf(value, 1.0, 20.0)
	builder.scale = Vector3(1.0, rig.exaggeration, 1.0)


func _process(delta: float) -> void:
	if _reading != null:
		_finish_reading()
	if package == null or _export != null:  # an export moves the time itself
		return
	if not _unattended() and _resting():
		return
	var step := 1.0 / 60.0 if _options.has("shot") else delta
	if package.maximum and (playback.playing or playback.time != _maximum_at):
		_set_maximum(false)
	playback.advance(step)
	builder.update(playback, step)
	scenery.set_plan(rig.mode == CameraRig.Mode.MAP)
	scenery.focus(rig.viewing_distance())
	builder.set_view_distance(rig.viewing_distance())
	if _rays != null:
		scenery.light_rays(_rays)
	hud.update(rig, _color_mode)
	_frame += 1
	if _options.has("at") and _frame == 30:
		_report_pixels()
	_scripted()


## Something may have changed: draw again.
func _wake() -> void:
	_still = 0
	if not RenderingServer.render_loop_enabled:
		RenderingServer.render_loop_enabled = true
		Engine.max_fps = 0


## Whether the picture cannot change. Nothing is drawn then, which spares a laptop's battery and fan; the
## window keeps the last frame.
func _resting() -> bool:
	var view := rig.camera.global_transform
	if playback.playing or _reading != null or view != _seen:
		_seen = view
		_wake()
		return false
	_still += 1
	if _still == REST_AFTER:
		# Stop the render loop itself: tracers on screen would otherwise ask for one frame after another.
		RenderingServer.render_loop_enabled = false
		Engine.max_fps = REST_FPS
	return _still >= REST_AFTER


func _input(_event: InputEvent) -> void:
	_wake()


func _notification(what: int) -> void:
	if what in [NOTIFICATION_APPLICATION_FOCUS_IN, NOTIFICATION_WM_WINDOW_FOCUS_IN,
			NOTIFICATION_WM_WINDOW_FOCUS_OUT, NOTIFICATION_WM_MOUSE_EXIT]:
		_wake()


## The timing and then the picture asked for on the command line; quits when both are done.
func _scripted() -> void:
	var timed := int(_options.get("bench", "0"))
	if timed > 0:
		var viewport := get_viewport().get_viewport_rid()
		if _frame == WARM_UP:
			_bench_start = Time.get_ticks_usec()
		elif _frame > WARM_UP and _frame <= WARM_UP + timed:
			_render_ms["gpu"] += RenderingServer.viewport_get_measured_render_time_gpu(viewport)
			_render_ms["cpu"] += (RenderingServer.viewport_get_measured_render_time_cpu(viewport)
					+ RenderingServer.get_frame_setup_time_cpu())
		if _frame == WARM_UP + timed:
			_report(timed)
			_apply_time()
			if not _options.has("shot"):
				get_tree().quit()
	if _options.has("shot") and _frame == int(_options.get("frames", str(WARM_UP + timed + 30))):
		await RenderingServer.frame_post_draw
		var path: String = _options["shot"]
		get_viewport().get_texture().get_image().save_png(path)
		print("saved ", path)
		get_tree().quit()


## One line for scripts: speed, load time and memory.
func _report(frames: int) -> void:
	var seconds := (Time.get_ticks_usec() - _bench_start) / 1e6
	print("BENCH ", JSON.stringify({
		"fps": frames / seconds,
		"rays_ms": 0.0 if _rays == null else _rays.milliseconds,
		"gpu_ms": _render_ms["gpu"] / frames,
		"cpu_ms": _render_ms["cpu"] / frames,
		"load_s": _load_seconds,
		"video_mb": Performance.get_monitor(Performance.RENDER_VIDEO_MEM_USED) / 1e6,
		"memory_mb": Performance.get_monitor(Performance.MEMORY_STATIC) / 1e6,
		"draw_calls": Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME),
		"primitives": Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME),
		"adapter": RenderingServer.get_video_adapter_name(),
		"size": [get_window().size.x, get_window().size.y],
	}))


## Debug: print what lies under screen pixels given as "x,y,x,y,...".
func _report_pixels() -> void:
	var v := _numbers(_options["at"])
	var origin: Array = package.manifest["origin"]
	for i in range(0, v.size(), 2):
		var mouse := Vector2(v[i], v[i + 1])
		var from := rig.camera.project_ray_origin(mouse)
		var query := PhysicsRayQueryParameters3D.create(from, from + rig.camera.project_ray_normal(mouse) * rig.camera.far)
		var hit := get_world_3d().direct_space_state.intersect_ray(query)
		if not hit.is_empty():
			var at: Vector3 = hit["position"]
			print("pixel ", mouse, " east %.2f north %.2f level %.2f" % [
					at.x + origin[0], origin[1] - at.z, at.y + origin[2]], " section ", pick(mouse))


func _unhandled_input(event: InputEvent) -> void:
	if _export != null:
		if event is InputEventKey and event.pressed and (event as InputEventKey).physical_keycode == KEY_ESCAPE:
			_stop_export = true
		return
	if package == null:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		_key((event as InputEventKey).physical_keycode)


func _on_clicked(at: Vector2) -> void:
	if package == null:
		return
	# A cross-section line under the mouse wins, then a 2D cell, then the nearest cross-section.
	var found := _pick_line(at)
	var cell := -1 if found >= 0 else _pick_cell(at)
	if found < 0 and cell < 0:
		found = pick(at)
	if found >= 0:
		hud.probe.open(found)
	elif cell >= 0:
		hud.probe.open_cell(cell)
	else:
		hud.probe.close()


func _pick_cell(mouse: Vector2) -> int:
	var hit: Variant = rig.point_under(mouse)
	return -1 if hit == null else package.cell_at(hit.x, hit.z)


func _key(code: Key) -> void:
	match code:
		KEY_1: rig.set_mode(CameraRig.Mode.BIRD)
		KEY_2: rig.set_mode(CameraRig.Mode.FLY)
		KEY_3: rig.set_mode(CameraRig.Mode.WALK)
		KEY_4: rig.set_mode(CameraRig.Mode.MAP)
		KEY_SPACE: playback.playing = not playback.playing
		KEY_COMMA: playback.change_speed(0.5)
		KEY_PERIOD: playback.change_speed(2.0)
		KEY_BRACKETLEFT: playback.flow_speed = maxf(playback.flow_speed / 2.0, 0.125)
		KEY_BRACKETRIGHT: playback.flow_speed = minf(playback.flow_speed * 2.0, 32.0)
		KEY_MINUS: _set_exaggeration(rig.exaggeration / 1.5)
		KEY_EQUAL: _set_exaggeration(rig.exaggeration * 1.5)
		KEY_C: _set_color_mode(_color_mode + 1)
		KEY_L: _set_quality(scenery.quality + 1)
		KEY_M: _set_water(scenery.water + 1)
		KEY_SEMICOLON: _turn_sun(0.0 if Input.is_key_pressed(KEY_SHIFT) else -15.0,
				-5.0 if Input.is_key_pressed(KEY_SHIFT) else 0.0)
		KEY_APOSTROPHE: _turn_sun(0.0 if Input.is_key_pressed(KEY_SHIFT) else 15.0,
				5.0 if Input.is_key_pressed(KEY_SHIFT) else 0.0)
		KEY_X: builder.set_overlay(not builder.overlay.visible)
		KEY_T: builder.tracer_kind = (builder.tracer_kind + 1) % 3  # streaks, arrows, none
		KEY_P: _set_maximum(not package.maximum)
		KEY_F: hud.show_profile(not hud.profile.visible)
		KEY_G: _toggle_ground()
		KEY_R: rig.reset(builder._bounds())
		KEY_O: _dialog.popup_centered_ratio(0.6)
		KEY_H: hud.toggle_help()
		KEY_V: _do(&"save_view", 0)
		KEY_I: _do(&"picture", 0)
		KEY_ESCAPE:
			if hud.probe.visible:
				hud.probe.close()
			else:
				_quit.popup_centered()


func _toggle_ground() -> void:
	if builder.ground_node != null:
		builder.ground_node.visible = not builder.ground_node.visible


## What is in use, for the menus of the toolbar.
func _state() -> Dictionary:
	if package == null:
		return {}
	var ground := builder.ground_node
	return {
		"mode": rig.mode, "exaggeration": rig.exaggeration, "color": _color_mode,
		"colours": Hud.COLOR_MODES.size() - (1 if package.comparison.is_empty() else 0),
		"maximum": package.maximum, "has_maximum": package.has_maximum, "water": scenery.water,
		"overlay": builder.overlay.visible, "has_ground": ground != null,
		"ground": ground != null and ground.visible, "map": hud.map.visible, "profile": hud.profile.visible,
		"has_profile": package.n_sections > 0, "flow": builder.tracer_kind, "quality": scenery.quality,
		"views": views.names(), "rays": _rays != null, "can_trace": RayReflections.supported(),
	}


## A button or a menu item of the toolbar was pressed.
func _do(action: StringName, value: int) -> void:
	_wake()
	if action == &"open":
		_dialog.popup_centered_ratio(0.6)
	if package == null:
		return
	match action:
		&"mode": rig.set_mode(value as CameraRig.Mode)
		&"reset": rig.reset(builder._bounds())
		&"exaggeration": _set_exaggeration(value)
		&"color": _set_color_mode(value)
		&"maximum": _set_maximum(not package.maximum)
		&"limit":
			_limit_box.value = float(_limits.get(_color_mode, 0.0))
			_limit.popup_centered()
		&"water": _set_water(value)
		&"overlay": builder.set_overlay(not builder.overlay.visible)
		&"ground": _toggle_ground()
		&"map": hud.map.visible = not hud.map.visible
		&"profile": hud.show_profile(not hud.profile.visible)
		&"flow": builder.tracer_kind = value
		&"quality": _set_quality(value)
		&"rays": _set_rays(_rays == null)
		&"sun_turn": _turn_sun(value, 0.0)
		&"sun_raise": _turn_sun(0.0, value)
		&"notes": hud.notes.visible = not hud.notes.visible
		&"help": hud.toggle_help()
		&"save_view": figures.ask_view(views.free_name())
		&"go_view": apply_view(views.views[value])
		&"remove_view": _warn_if_not_saved(views.remove(views.views[value]["name"]))
		&"picture": figures.ask_picture(3840 if scenery.quality == Scenery.Quality.LOW else 7680)
		&"video": figures.ask_video(views.views.size())


## The view as it is now: camera, time, colours and layers.
func current_view(name_ := "") -> Dictionary:
	return {
		"name": name_, "camera": rig.view(), "time": playback.time, "maximum": package.maximum, "color": _color_mode,
		"limit": _limits.get(_color_mode, 0.0), "water": scenery.water, "overlay": builder.overlay.visible,
		"ground": builder.ground_node == null or builder.ground_node.visible, "flow": builder.tracer_kind,
		"sun": [scenery.sun_heading, scenery.sun_height],
	}


## Show a saved view, stopped at its time. Its sun and water are shown; what the user chose stays stored.
func apply_view(view: Dictionary) -> void:
	_wake()
	playback.playing = false
	if package.maximum:
		_set_maximum(false)
	playback.seek(float(view.get("time", playback.time)))
	var color := int(view.get("color", _color_mode))
	_limits[color] = float(view.get("limit", 0.0))
	_set_color_mode(color)
	if view.get("maximum", false):
		_set_maximum(true)
	scenery.water = clampi(int(view.get("water", scenery.water)), 0, WaterLook.NAMES.size() - 1)
	hud.water = WaterLook.NAMES[scenery.water]
	builder.set_water(scenery.water)
	var sun: Array = view.get("sun", [scenery.sun_heading, scenery.sun_height])
	scenery.turn_sun(sun[0] - scenery.sun_heading, sun[1] - scenery.sun_height)
	builder.set_overlay(view.get("overlay", false))
	if builder.ground_node != null:
		builder.ground_node.visible = view.get("ground", true)
	builder.tracer_kind = int(view.get("flow", builder.tracer_kind))
	rig.set_view(view["camera"])
	_set_exaggeration(rig.exaggeration)


func _save_view(name_: String) -> void:
	_warn_if_not_saved(views.put(current_view(name_)))


func _warn_if_not_saved(error: Error) -> void:
	if error != OK:
		OS.alert("Cannot write %s (%s)." % [views.path, error_string(error)], "River Viewer")


## Save a picture of this size (the window's if it is zero). Returns what went wrong, or nothing.
func make_picture(path: String, size: Vector2i, title: String, marked: bool) -> String:
	if size == Vector2i.ZERO:
		size = get_window().size
	var was_playing := playback.playing
	playback.playing = false
	_begin_export(size)
	hud.show_loading("Making the picture…", 0.0)
	for i in SETTLE:
		_export_frame(0.0, title, marked)
		await RenderingServer.frame_post_draw
	var image := await _export.grab()
	var error := "" if image.save_png(path) == OK else "Cannot write %s" % path
	_end_export()
	playback.playing = was_playing
	return error


## Save a video of a flight through the saved views, or of the run from this view. Each frame is drawn in its
## turn, so the video is smooth however long a frame takes. Esc stops it. Returns what went wrong, or nothing.
func record(path: String, size: Vector2i, seconds: float, title: String, marked: bool) -> String:
	var before := current_view()
	var was_playing := playback.playing
	var stops: Array[Dictionary] = []  # without saved views, the run plays from this one
	stops.assign(views.views if not views.views.is_empty() else [before])
	var run_seconds := clampf((playback.end - playback.start) / playback.speed, 4.0, 120.0)
	var tour := Tour.new(stops, seconds, Vector2(playback.start, playback.end), run_seconds)
	var video := VideoFile.new()
	var error := video.open(path, size, VIDEO_FPS)
	if not error.is_empty():
		return error
	_begin_export(size)
	var frames := maxi(roundi(tour.duration * VIDEO_FPS), 1)
	var shown := -1
	for i in range(-SETTLE, frames):  # the first frames only settle the picture
		var view := tour.at(maxi(i, 0) / float(VIDEO_FPS))
		if view["index"] != shown:
			shown = view["index"]
			apply_view(view)
		else:
			rig.set_view(view["camera"])
			_set_exaggeration(rig.exaggeration)
			playback.seek(float(view.get("time", playback.time)))
		playback.playing = true  # so that the water and the streaks move
		playback.flow_time = fmod(playback.flow_time + playback.flow_speed / VIDEO_FPS, 3600.0)
		_export_frame(1.0 / VIDEO_FPS, title, marked)
		hud.show_loading("Recording the video: %d of %d s   (Esc stops)"
				% [maxi(i, 0) / VIDEO_FPS, frames / VIDEO_FPS], maxf(i, 0.0) / frames)
		var image := await _export.grab()
		if i >= 0:
			error = video.add(image)
		if _stop_export or not error.is_empty():
			break
	var closing := video.close()
	if error.is_empty():
		error = closing
	if error.is_empty() and _stop_export:
		error = "Stopped. %s holds the %.1f s recorded so far." % [path, video.frames / float(VIDEO_FPS)]
	_end_export()
	apply_view(before)
	playback.playing = was_playing
	return error


func _begin_export(size: Vector2i) -> void:
	_wake()
	_stop_export = false
	_export = Export.new(size, Scenery.MSAA[scenery.quality])
	add_child(_export)
	builder.set_pixel_scale(size.y / get_viewport().get_visible_rect().size.y)
	get_viewport().disable_3d = true  # the window shows the export instead
	rig.process_mode = Node.PROCESS_MODE_DISABLED  # keys and mouse must not move the camera
	hud.set_busy(true)


func _end_export() -> void:
	builder.set_pixel_scale(1.0)
	get_viewport().disable_3d = false
	rig.process_mode = Node.PROCESS_MODE_INHERIT
	_export.queue_free()
	_export = null
	hud.set_busy(false)
	_wake()


## Make ready the next frame of an export: the scene `step` seconds on, seen by its camera, with its marks.
func _export_frame(step: float, title: String, marked: bool) -> void:
	_export.follow(rig.camera)
	scenery.set_plan(rig.mode == CameraRig.Mode.MAP)
	scenery.focus(rig.viewing_distance())
	builder.set_view_distance(rig.viewing_distance())
	builder.update(playback, step)
	if _rays != null:
		scenery.light_rays(_rays)
	var figure := _export.figure
	figure.visible = marked
	var bands := ColorMap.of(package, _color_mode, float(_limits.get(_color_mode, 0.0))) if _color_mode > 0 else null
	var lines := PackedStringArray([Hud.moment(package, playback)])
	if package.maximum:
		lines = PackedStringArray(["Maximum flood: the highest water of the run at every place"])
	if _color_mode == 4:
		lines.append("compared with %s" % package.comparison["name"])
	if rig.exaggeration != 1.0:
		lines.append("Vertical exaggeration ×%.1f" % rig.exaggeration)
	var exact := rig.span / figure.size.y if rig.mode == CameraRig.Mode.MAP else 0.0
	figure.show_marks(title, lines, bands, _export.north(rig.viewing_distance()), exact, hud.units)


func _report_export(error: String, path: String) -> void:
	if not error.is_empty():
		OS.alert(error, "River Viewer")
	else:
		print("saved ", path)


## --figure and --tour: make them once the view has settled, then quit.
func _export_and_quit() -> void:
	for i in SETTLE:
		await RenderingServer.frame_post_draw
	var title := str(_options.get("title", package.manifest["name"]))
	var size := Vector2i(1920, 1080)
	if _options.has("size"):
		var parts := str(_options["size"]).split("x")
		size = Vector2i(int(parts[0]), int(parts[1]))
	var widest := 3840 if scenery.quality == Scenery.Quality.LOW else 7680
	if size.x > widest:
		push_warning("At %s quality the widest picture is %d; made that size." % [Scenery.NAMES[scenery.quality], widest])
		size = size * widest / size.x
	var marked: bool = _options.get("hud", "1") != "0"
	var failed := false
	if _options.has("figure"):
		var error := await make_picture(str(_options["figure"]), size, title, marked)
		failed = not error.is_empty()
		if failed:
			printerr(error)
		elif rig.mode == CameraRig.Mode.MAP:  # for who puts it in a report at another size
			print("saved %s (map: %.4f m per pixel)" % [_options["figure"], rig.span / size.y])
		else:
			print("saved ", _options["figure"])
	if _options.has("tour"):
		var error := await record(str(_options["tour"]), size - Vector2i(size.x % 2, size.y % 2),
				float(_options.get("seconds", "4")), title, marked)
		failed = failed or not error.is_empty()
		if not error.is_empty():
			printerr(error)
		else:
			print("saved ", _options["tour"])
	get_tree().quit(1 if failed else 0)


## The cross-section whose line passes under the mouse, or -1.
func _pick_line(mouse: Vector2) -> int:
	var camera := rig.camera
	var scale_ := Vector3(1.0, rig.exaggeration, 1.0)
	var best := -1
	var best_distance := 14.0
	var sections: Array = package.manifest["sections"]
	for i in sections.size():
		var points: Array = sections[i]["points"]
		for k in points.size() - 1:
			var a := Vector3(points[k][0], points[k][1], points[k][2]) * scale_
			var b := Vector3(points[k + 1][0], points[k + 1][1], points[k + 1][2]) * scale_
			if camera.is_position_behind(a) or camera.is_position_behind(b):
				continue
			var on_line := Geometry2D.get_closest_point_to_segment(
					mouse, camera.unproject_position(a), camera.unproject_position(b))
			if on_line.distance_to(mouse) < best_distance:
				best_distance = on_line.distance_to(mouse)
				best = i
	return best


## Section under the mouse: the nearest section line on screen, else nearest to the ground hit.
func pick(mouse: Vector2) -> int:
	var best := _pick_line(mouse)
	if best >= 0:
		return best
	var sections: Array = package.manifest["sections"]
	var hit: Variant = rig.point_under(mouse)
	if hit == null or sections.is_empty():
		return -1
	var at := Vector2(hit.x, hit.z)
	var best_distance := INF
	for i in sections.size():
		var points: Array = sections[i]["points"]
		var from := Vector2(points[0][0], points[0][2])
		var to := Vector2(points[-1][0], points[-1][2])
		var distance := Geometry2D.get_closest_point_to_segment(at, from, to).distance_to(at)
		if distance < best_distance:
			best_distance = distance
			best = i
	var found: Array = sections[best]["station"]
	return best if best_distance < 2.0 * (float(found[-1]) - float(found[0])) + 20.0 else -1
