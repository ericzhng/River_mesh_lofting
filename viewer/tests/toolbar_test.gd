# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## The toolbar's menus and the controls around them: godot --headless --script res://tests/toolbar_test.gd -- file
## The package is the demo confluence.

const CHECKS := 16  # a script error skips checks without failing, so count them

var _main: Node
var _failures := 0
var _checks := 0
var _saved := PackedByteArray()  # the user's settings, which choosing from the menus writes over


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	root.size = Vector2i(1920, 1080)
	if FileAccess.file_exists(Scenery.SETTINGS):
		_saved = FileAccess.get_file_as_bytes(Scenery.SETTINGS)
	_main = load("res://scenes/main.tscn").instantiate()
	root.add_child(_main)
	for i in 3000:  # read in the background
		if _main.package != null:
			break
		await process_frame
	if _main.package == null:
		printerr("failed: nothing opened")
		_restore()
		quit(1)
		return
	var hud: Hud = _main.hud
	var toolbar: Toolbar = hud.toolbar
	_check(not hud.help.visible, "the keys are shown only on request")
	toolbar.chosen.emit(&"help", 0)
	_check(hud.help.visible, "and are when asked for")

	_pick("View", "Walk   3")
	_check(_main.rig.mode == CameraRig.Mode.WALK, "walk from the menu")
	_pick("View", "×5")
	_check(is_equal_approx(_main.rig.exaggeration, 5.0), "exaggeration from the menu")
	_pick("Colours", "Velocity")
	_check(_main._color_mode == 2 and hud.legend._scale.title == "velocity", "colour mode from the menu")
	_pick("Colours", "Maximum flood   P")
	_check(_main.package.maximum, "maximum flood from the menu")
	toolbar.fill("Colours")
	_check(toolbar.menus["Colours"].is_item_disabled(_index("Colours", "Velocity")),
			"with velocity out of reach there")
	_pick("Colours", "Muddy")
	_check(_main.scenery.water == 3 and hud.water == "muddy", "water from the menu")
	_pick("Layers", "Ground   G")
	_check(not _main.builder.ground_node.visible, "a layer off from the menu")
	_pick("Layers", "Arrows")
	_check(_main.builder.tracer_kind == RiverBuilder.ARROWS_SHOWN, "arrows from the menu")
	_pick("Settings", "High")
	_check(_main.scenery.quality == Scenery.Quality.HIGH, "quality from the menu")
	toolbar.fill("Settings")
	_check(toolbar.menus["Settings"].is_item_disabled(_index("Settings", "Ray-traced reflections")),
			"ray tracing is out of reach without a card that can")
	_main._set_rays(true)
	var again := Scenery.new()
	again.load_settings()
	_check(again.rays, "and the choice of it is kept")
	again.free()
	_main.scenery.fit(AABB(Vector3.ZERO, Vector3(27000, 500, 17000)))
	_check(_main.scenery._environment.fog_density * 32000.0 < 0.11, "haze thins as a model grows")
	var narrow := UiTheme.scale_for(Vector2(1280, 720), 144)
	_check(narrow == 1.0 and UiTheme.scale_for(Vector2(2560, 1440), 96) > 1.3
			and UiTheme.scale_for(Vector2(1920, 1080), 144) == 1.5, "controls grow with the screen, and still fit")
	var shown: bool = hud.notes.visible
	toolbar.chosen.emit(&"notes", 0)
	_check(hud.notes.visible != shown, "notes open and close from their button")
	_restore()

	print("TOOLBAR %s: %d checks, %d failures" % ["ok" if _failures == 0 and _checks == CHECKS else "FAILED",
			_checks, _failures])
	quit(0 if _failures == 0 and _checks == CHECKS else 1)


func _restore() -> void:
	if _saved.is_empty():
		DirAccess.remove_absolute(ProjectSettings.globalize_path(Scenery.SETTINGS))
	else:
		FileAccess.open(Scenery.SETTINGS, FileAccess.WRITE).store_buffer(_saved)


func _index(title: String, text: String) -> int:
	var menu: PopupMenu = _main.hud.toolbar.menus[title]
	for i in menu.item_count:
		if menu.get_item_text(i) == text:
			return i
	printerr("no item %s in %s" % [text, title])
	return -1


func _pick(title: String, text: String) -> void:
	_main.hud.toolbar.fill(title)
	_main.hud.toolbar.press(title, _index(title, text))


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
