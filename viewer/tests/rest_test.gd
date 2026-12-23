# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## Drawing stops while paused and still. Needs a window: godot --script res://tests/rest_test.gd -- file

const CHECKS := 4  # a script error skips checks without failing, so count them

var _main: Node
var _failures := 0
var _checks := 0
var _draws := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	RenderingServer.frame_post_draw.connect(func() -> void: _draws += 1)
	_main = load("res://scenes/main.tscn").instantiate()
	root.add_child(_main)
	while _main.package == null:
		await process_frame
	_check(await _drawn(60) > 30, "frames are drawn while playing")
	_main.playback.playing = false
	await _drawn(60)
	_check(await _comes_to_rest(), "none while paused and still")
	var event := InputEventMouseMotion.new()
	event.position = Vector2(200, 200)
	root.push_input(event)
	_check(await _drawn(5) > 0, "input brings drawing back")
	await _drawn(60)
	_main.rig.yaw += 0.5
	_main.rig._apply()
	_check(await _drawn(5) > 0, "so does a camera that moved")
	var passed := _failures == 0 and _checks == CHECKS
	print("REST ok" if passed else "REST %d failures in %d of %d checks" % [_failures, _checks, CHECKS])
	quit(0 if passed else 1)


## How many frames are drawn over the next turns of the main loop.
func _drawn(turns: int) -> int:
	var before := _draws
	for i in turns:
		await process_frame
	return _draws - before


## Whether a stretch passes without a frame. The window system may wake the viewer now and then.
func _comes_to_rest() -> bool:
	for attempt in 10:
		if await _drawn(20) == 0:
			return true
	return false


func _check(passed: bool, what: String) -> void:
	_checks += 1
	print("  %s  %s" % ["pass" if passed else "FAIL", what])
	if not passed:
		_failures += 1
