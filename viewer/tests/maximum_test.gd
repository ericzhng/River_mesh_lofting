# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## The maximum flood view: godot --headless --script res://tests/maximum_test.gd -- level gate-model.river
## `level` is the highest water surface [m] of the run at section 5.

const CHECKS := 9  # a script error skips checks without failing, so count them

var _main: Node
var _failures := 0
var _checks := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	var arguments := OS.get_cmdline_user_args()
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
	var package: RiverPackage = _main.package
	var builder: Node = _main.builder
	_check(package.has_maximum, "the package holds maxima")
	_main._set_color_mode(2)
	_main._set_maximum(true)
	await _frames(3)
	_check(package.maximum and not _main.playback.playing, "the view stands still")
	var stage: float = package.probe(5, _main.playback.time)["stage"]
	_check(absf(stage - float(arguments[0])) < 1e-3, "section 5 is at its highest: %f" % stage)
	_check(builder.water_material.get_shader_parameter("frame") == float(package.n_times), "and is drawn there")
	_check(not builder.tracers.visible, "without tracers")
	_check(_main._color_mode == 3 and _main.hud.legend._scale.title == "max. water level",
			"water level takes the place of velocity")
	var gate: Dictionary = builder._gates[0]
	_check(is_equal_approx(gate["node"].position.y, gate["sign"] * gate["opening"].max()), "gates are at their widest")
	_main.playback.seek(_main.playback.time + 600.0)
	await _frames(3)
	_check(not package.maximum and builder.tracers.visible, "moving the time leaves the view")
	_check(_main.hud.legend._scale.title == "water level", "and the legend is that of a moment again")

	print("MAXIMUM %s: %d checks, %d failures" % ["ok" if _failures == 0 and _checks == CHECKS else "FAILED",
			_checks, _failures])
	quit(0 if _failures == 0 and _checks == CHECKS else 1)


func _frames(count: int) -> void:
	for i in count:
		await process_frame


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
