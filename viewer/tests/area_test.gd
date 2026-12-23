extends SceneTree
## Click on 2D cells: godot --headless --script res://tests/area_test.gd -- file

const CHECKS := 8  # a script error skips checks without failing, so count them

var _main: Node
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
	var package: RiverPackage = _main.package
	var rig: CameraRig = _main.rig
	var area: Dictionary = package.areas[0]
	var centre := Vector2(root.get_visible_rect().size) / 2.0
	for part: int in [1, 2, 3]:
		var cell: int = int(area["first"]) + int(area["count"]) * part / 4
		var x := package.cells_centre[cell * 4]
		var z := package.cells_centre[cell * 4 + 2]
		_check(package.cell_at(x, z) == cell, "cell %d is found at its centre" % cell)
		rig.frame_model(_main.builder._bounds())
		rig.target = Vector3(x, package.cells_centre[cell * 4 + 1], z)
		rig.distance = 60.0
		rig.pitch = deg_to_rad(-89.0)
		rig._apply()
		_main._on_clicked(centre)
		_check(_main.hud.probe.cell == cell, "clicking it opens it (got %d)" % _main.hud.probe.cell)
	_main._set_color_mode(2)
	_check(_main.builder.area_material.get_shader_parameter("color_mode") == 2, "cells take the colour mode")
	_check(_main.builder.tracers.get_child_count() == (2 if package.lane_count > 0 else 1), "tracers are set up")
	var passed := _failures == 0 and _checks == CHECKS
	print("AREA ok" if passed else "AREA %d failures in %d of %d checks" % [_failures, _checks, CHECKS])
	quit(0 if passed else 1)


func _check(passed: bool, what: String) -> void:
	_checks += 1
	print("  %s  %s" % ["pass" if passed else "FAIL", what])
	if not passed:
		_failures += 1
