# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## What the viewer writes to read values by, colour scales and the clock:
## godot --headless --script res://tests/reading_test.gd -- us-model.river

const CHECKS := 15  # a script error skips checks without failing, so count them

var _failures := 0
var _checks := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	_check(is_equal_approx(ColorMap.rounded(0.31), 0.5), "0.31 rounds up to 0.5")
	_check(is_equal_approx(ColorMap.rounded(0.21), 0.25), "0.21 rounds up to 0.25")
	_check(is_equal_approx(ColorMap.rounded(13.0), 20.0), "13 rounds up to 20")

	var depth := ColorMap.sequential(0.0, 3.7)
	_check(depth.colours.size() == 8 and is_equal_approx(depth.edges[8], 4.0) and depth.label(1) == "0.5"
			and not depth.open_top, "0 to 3.7 makes eight bands of 0.5: %s" % depth.edges)
	var fixed := ColorMap.sequential(0.0, 3.7, 2.0)
	_check(is_equal_approx(fixed.edges[-1], 2.0) and fixed.open_top, "a fixed top stays, and says more is above")
	var level := ColorMap.sequential(10.6, 14.9)
	_check(level.edges[0] <= 10.6 and level.edges[-1] >= 14.9 and level.colours.size() <= ColorMap.MOST,
			"levels far from zero are covered: %s" % level.edges)
	var falling := true
	for i in depth.colours.size() - 1:
		falling = falling and depth.colours[i + 1].get_luminance() < depth.colours[i].get_luminance()
	_check(falling, "each band is darker than the one below, for grey print")
	var change := ColorMap.diverging(0.8)
	var middle := change.colours.size() / 2
	_check(change.colours.size() % 2 == 1 and change.colours[middle] == ColorMap.UNCHANGED
			and is_equal_approx(change.edges[middle], -change.edges[middle + 1]) and change.edges[-1] >= 0.8,
			"a change scale is even about no change: %s" % change.edges)

	_check(Units.date_time("01JUN2026 00:00:00", 14400.0) == "01 Jun 2026  04:00", "the clock shows the date")
	_check(Units.date_time("31DEC2026 24:00:00", 3660.0) == "01 Jan 2027  01:01", "and crosses years")
	_check(Units.date_time("", 60.0) == "", "a model without a start has no date")

	var package := RiverPackage.new()
	package.read(OS.get_cmdline_user_args()[0])
	_check(package.error.is_empty(), "the package opens")
	var limits: Dictionary = package.manifest["max"]
	var datum := float(package.manifest["origin"][2])
	var feet := ColorMap.of(package, 1)
	_check(feet.unit == "ft" and feet.edges[-1] >= float(limits["depth"]) / ColorMap.FOOT,
			"a US model has its depth in feet")
	var stage := ColorMap.of(package, 3)
	_check(stage.edges[0] <= (float(limits["stage_low"]) + datum) / ColorMap.FOOT, "and its levels as elevations")
	var material := ShaderMaterial.new()
	material.shader = preload("res://shaders/water.gdshader")
	stage.apply(material)
	var edges: PackedFloat32Array = material.get_shader_parameter("band_edge")
	_check(absf(edges[0] - (stage.edges[0] * ColorMap.FOOT - datum)) < 1e-3, "the shader gets them in metres")

	print("READING %s: %d checks, %d failures" % ["ok" if _failures == 0 and _checks == CHECKS else "FAILED",
			_checks, _failures])
	quit(0 if _failures == 0 and _checks == CHECKS else 1)


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
