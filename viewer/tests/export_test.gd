# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
extends SceneTree
## A picture and a video made from the running app, and Esc stopping the video. Needs a window:
## godot --script res://tests/export_test.gd -- picture.png video.avi window.png file

const CHECKS := 8  # a script error skips checks without failing, so count them

var _main: Node
var _failures := 0
var _checks := 0


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	var paths := OS.get_cmdline_user_args()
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
	for i in 10:
		await process_frame
	var rig: CameraRig = _main.rig
	var seen := rig.camera.transform

	var error: String = await _main.make_picture(paths[0], Vector2i(2400, 1350), "Test", true)
	var picture := Image.load_from_file(paths[0])
	_check(error.is_empty() and picture != null and picture.get_size() == Vector2i(2400, 1350),
			"a picture larger than the window: " + error)
	_check(_as_before(), "the window is as before after it")

	var result := []
	var recording := func() -> void:
		result.append(await _main.record(paths[1], Vector2i(320, 180), 1.0, "Test", true))
	recording.call()
	for i in 40:
		await process_frame
	await RenderingServer.frame_post_draw
	root.get_texture().get_image().save_png(paths[2])
	_check(not _main.hud.toolbar.visible and _main.hud.loading_text().begins_with("Recording"),
			"progress is shown while recording")
	var key := InputEventKey.new()
	key.physical_keycode = KEY_ESCAPE
	key.pressed = true
	root.push_input(key)
	for i in 100:
		if not result.is_empty():
			break
		await process_frame
	_check(result.size() == 1 and str(result[0]).begins_with("Stopped"), "Esc stops the video")
	_check(FileAccess.file_exists(paths[1]), "what was recorded is kept")
	_check(not _main._quit.visible, "and Esc did not also ask to close the app")
	_check(_as_before() and _main.playback.playing, "the window is as before after that too")
	_check(rig.camera.transform.is_equal_approx(seen), "with the camera where it was")

	var passed := _failures == 0 and _checks == CHECKS
	print("EXPORT %s: %d checks, %d failures" % ["ok" if passed else "FAILED", _checks, _failures])
	quit(0 if passed else 1)


func _as_before() -> bool:
	return (_main.hud.toolbar.visible and not root.disable_3d and _main._export == null
			and _main.rig.process_mode == Node.PROCESS_MODE_INHERIT)


func _check(passed: bool, what: String) -> void:
	_checks += 1
	if not passed:
		_failures += 1
		printerr("failed: " + what)
