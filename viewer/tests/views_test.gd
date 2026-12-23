# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## Saved views, the flight through them, the AVI writer and their menus:
## godot --headless --script res://tests/views_test.gd -- out.avi file
## The package is the demo confluence; its saved views are written beside it.

const CHECKS := 18  # a script error skips checks without failing, so count them

var _main: Node
var _failures := 0
var _checks := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	root.size = Vector2i(1920, 1080)
	_main = load("res://scenes/main.tscn").instantiate()
	root.add_child(_main)
	for i in 3000:  # read in the background
		if _main.package != null:
			break
		await process_frame
	if _main.package == null:
		printerr("failed: nothing opened")
		quit(1)
		return
	for i in 3:
		await physics_frame
	_saving_and_going_back()
	_flight()
	_video(OS.get_cmdline_user_args()[0])
	_menus_and_dialogs()

	var passed := _failures == 0 and _checks == CHECKS
	print("VIEWS %s: %d checks, %d failures" % ["ok" if passed else "FAILED", _checks, _failures])
	quit(0 if passed else 1)


func _saving_and_going_back() -> void:
	var rig: CameraRig = _main.rig
	rig.target += Vector3(120, 0, -40)
	rig.distance = 300.0
	rig.yaw = 0.8
	_main._set_exaggeration(3.0)
	_main._set_color_mode(1)
	_main.playback.seek(7200.0)
	_main.builder.set_overlay(true)
	_main.builder.tracer_kind = RiverBuilder.ARROWS_SHOWN
	rig._apply()
	var seen := rig.camera.transform
	_main._save_view("Close")
	_check(FileAccess.file_exists(_main.views.path) and _main.views.path.ends_with(".views.json"),
			"views are kept in a file beside the package")

	rig.set_mode(CameraRig.Mode.MAP)
	rig.span = 700.0
	rig._apply()
	_main._set_color_mode(0)
	_main.playback.seek(3600.0)
	_main.builder.set_overlay(false)
	_main._save_view("Plan")
	var loaded := SavedViews.new()
	loaded.load_beside(_main._path)
	_check(loaded.names() == PackedStringArray(["Close", "Plan"]), "and are read again")

	_main.apply_view(loaded.find("Close"))
	_check(rig.mode == CameraRig.Mode.BIRD and rig.camera.projection == Camera3D.PROJECTION_PERSPECTIVE
			and rig.camera.transform.is_equal_approx(seen), "going to a view restores the camera")
	_check(rig.exaggeration == 3.0 and _main._color_mode == 1 and _main.playback.time == 7200.0
			and not _main.playback.playing, "its exaggeration, colours and time")
	_check(_main.builder.overlay.visible and _main.builder.tracer_kind == RiverBuilder.ARROWS_SHOWN,
			"and its layers")
	_main.apply_view(loaded.find("Plan"))
	_check(rig.mode == CameraRig.Mode.MAP and is_equal_approx(rig.camera.size, 700.0), "a map view comes back")

	rig.set_mode(CameraRig.Mode.FLY)
	rig.place(Vector3(-200, 60, 100), 70.0, -20.0)
	seen = rig.camera.transform
	var flying: Dictionary = _main.current_view("Flying")
	rig.set_mode(CameraRig.Mode.BIRD)
	_main.apply_view(JSON.parse_string(JSON.stringify(flying)))  # as it comes from the file
	_check(rig.mode == CameraRig.Mode.FLY and rig.camera.transform.is_equal_approx(seen), "so does a flying one")


func _flight() -> void:
	var views: Array[Dictionary] = _main.views.views
	var run := Vector2(_main.playback.start, _main.playback.end)
	var tour := Tour.new(views, 4.0, run, 60.0)
	_check(is_equal_approx(tour.duration, 2 * Tour.HOLD + 4.0), "a flight rests at each view and moves between")
	var first := tour.at(0.0)
	var last := tour.at(tour.duration)
	_check(first["camera"] == views[0]["camera"] and last["camera"] == views[1]["camera"],
			"from the first view to the last")
	var middle := tour.at(Tour.HOLD + 2.0)
	var near := float(views[0]["camera"]["distance"])
	var far: float = tour._looking(views[1]["camera"])["distance"]
	var away := float(middle["camera"]["distance"])
	_check(away > minf(near, far) and away < maxf(near, far)
			and is_equal_approx(float(middle["time"]), (7200.0 + 3600.0) / 2.0),
			"halfway, the camera and the time are between")
	var alone := Tour.new([views[0]] as Array[Dictionary], 4.0, run, 20.0)
	_check(float(alone.at(0.0)["time"]) == run.x and float(alone.at(alone.duration)["time"]) == run.y
			and is_equal_approx(alone.duration, 2 * Tour.HOLD + 20.0), "with one view the whole run plays")


func _video(path: String) -> void:
	var video := VideoFile.new()
	var error := video.open(path, Vector2i(64, 48), 30)
	var image := Image.create_empty(64, 48, false, Image.FORMAT_RGB8)
	for i in 5:
		image.fill(Color(i / 5.0, 0.5, 0.2))
		error += video.add(image)
	error += video.close()
	_check(error.is_empty() and video.frames == 5, "an AVI file is written: " + error)
	_check(not VideoFile.new().open(path.get_base_dir().path_join("none/x.avi"), Vector2i(64, 48), 30).is_empty(),
			"and says when it cannot be")


func _menus_and_dialogs() -> void:
	var toolbar: Toolbar = _main.hud.toolbar
	toolbar.fill("Views")
	var menu: PopupMenu = toolbar.menus["Views"]
	var items: Array[String] = []
	for i in menu.item_count:
		items.append(menu.get_item_text(i))
	_check(items.has("Close") and items.has("Remove Plan"), "the menu lists the saved views")
	toolbar.press("Views", items.find("Close"))
	_check(_main._color_mode == 1, "goes to one")
	toolbar.press("Views", items.find("Remove Plan"))
	_check(_main.views.names() == PackedStringArray(["Close"]), "and removes one")
	var figures: FigureDialogs = _main.figures
	figures.ask_view(_main.views.free_name())
	figures._name.confirmed.emit()
	figures._name.hide()
	_check(_main.views.names() == PackedStringArray(["Close", "View 2"]), "a view is saved under the name given")
	figures.ask_picture(3840)
	_check(figures._picture_size.is_item_disabled(4) and not figures._picture_size.is_item_disabled(3),
			"Low quality offers no 8K pictures")
	figures._picture.hide()


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
