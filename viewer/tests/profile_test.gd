# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## The long profile and other things that follow the river through junctions: godot --headless --script res://tests/profile_test.gd -- demo-confluence.river

const CHECKS := 9  # a script error skips checks without failing, so count them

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
	var package: RiverPackage = _main.package
	var profile: LongProfile = _main.hud.profile
	var reaches := {}
	for i in package.manifest["reaches"].size():
		reaches[package.manifest["reaches"][i]["name"]] = i
	_main.hud.show_profile(true)
	await _frames(3)
	_check(profile.visible and not _main.hud.help.visible, "it takes the place of the key help")

	profile.show_reach(reaches["Upper"])
	var upper: int = package.manifest["reaches"][reaches["Upper"]]["sections"].size()
	var lower: int = package.manifest["reaches"][reaches["Lower"]]["sections"].size()
	var tributary: int = package.manifest["reaches"][reaches["Tributary"]]["sections"].size()
	_check(profile.sections.size() == upper + lower, "it runs on through the junction: %d" % profile.sections.size())
	var rising := true
	for i in profile.distance.size() - 1:
		rising = rising and profile.distance[i + 1] > profile.distance[i]
	_check(rising and profile.distance[0] == 0.0, "distances run downstream from 0")
	profile.show_reach(reaches["Tributary"])
	_check(profile.sections.size() == tributary + lower, "the tributary joins the same lower reach")
	profile.show_reach(reaches["Lower"])
	_check(profile.sections.size() == upper + lower, "upstream of a junction the same river is followed")

	var frame := package.frame_of(3600.0)
	_check(is_equal_approx(package.stage_at(5, frame), package.probe(5, 3600.0)["stage"]), "levels are those shown")

	var click := InputEventMouseButton.new()
	click.button_index = MOUSE_BUTTON_LEFT
	click.pressed = true
	click.position = Vector2(profile.size.x - 14.0, profile.size.y / 2.0)  # the downstream end
	profile._gui_input(click)
	var last: Dictionary = package.manifest["sections"][profile.sections[-1]]
	var lowest: Array = last["points"][last["elevation"].find(last["elevation"].min())]
	var rig: CameraRig = _main.rig
	_check(Vector2(rig.target.x, rig.target.z).distance_to(Vector2(lowest[0], lowest[2])) < 1.0,
			"a click goes there")

	_main.hud.probe.open(package.manifest["reaches"][reaches["Tributary"]]["sections"][3])
	await _frames(3)
	_check(profile.reach == reaches["Tributary"], "opening a section off the profile turns it there")

	_arrows_once(package)

	print("PROFILE %s: %d checks, %d failures" % ["ok" if _failures == 0 and _checks == CHECKS else "FAILED",
			_checks, _failures])
	quit(0 if _failures == 0 and _checks == CHECKS else 1)


## Both routes run down the lower reach; only the first puts arrows there.
func _arrows_once(package: RiverPackage) -> void:
	var across := int(package.manifest["lanes"]["across"])
	var samples := package.lane_samples
	var routes := package.lane_count / across
	var flags := RiverBuilder.repeated_samples(
			package.lanes_values, package.manifest["sections"], samples, across, routes)
	var counts := []
	for route in routes:
		counts.append(flags.slice(route * samples, (route + 1) * samples).count(255))
	# The second route is the longer part of the way on the lower reach, and hidden just there, at its end.
	_check(routes == 2 and counts[0] == 0 and counts[1] > 0.3 * samples and counts[1] < 0.9 * samples
			and flags[2 * samples - 1] == 255 and flags[samples] == 0,
			"arrows below a junction are drawn once: %s of %d" % [counts, samples])


func _frames(count: int) -> void:
	for i in count:
		_main._wake()
		await process_frame


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
