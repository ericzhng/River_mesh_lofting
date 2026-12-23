# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name Tour
extends RefCounted
## A flight through saved views: where the camera is and what is shown at each moment. It rests at each view
## and eases to the next, while the flood runs from the time of the one to the time of the other. With a
## single view, the whole run plays from there.

const HOLD := 1.5  # [s] at each view
const FOV := 60.0  # [deg] of the camera, to fly to and from a map view

var duration := 0.0  # [s]

var _views: Array[Dictionary] = []
var _move := 4.0  # [s] from one view to the next
var _run := Vector2.ZERO  # first and last time of the results


func _init(views: Array[Dictionary], move_seconds: float, run: Vector2, run_seconds: float) -> void:
	_views = views
	_move = maxf(move_seconds, 0.1)
	_run = run
	if views.size() == 1:
		duration = 2.0 * HOLD + (0.0 if views[0].get("maximum", false) else run_seconds)
	else:
		duration = views.size() * HOLD + (views.size() - 1) * _move


## The view at `seconds` into the flight, as a saved view, with "index" naming the saved view whose colours
## and layers are shown.
func at(seconds: float) -> Dictionary:
	if _views.size() == 1:
		var only := _views[0].duplicate()
		if not only.get("maximum", false):
			only["time"] = lerpf(_run.x, _run.y, clampf((seconds - HOLD) / (duration - 2.0 * HOLD), 0.0, 1.0))
		only["index"] = 0
		return only
	var leg := HOLD + _move
	var from := clampi(floori(seconds / leg), 0, _views.size() - 1)
	var share := clampf((seconds - from * leg - HOLD) / _move, 0.0, 1.0)
	if from == _views.size() - 1 or share <= 0.0:
		var resting := _views[from].duplicate()
		resting["index"] = from
		return resting
	var eased := smoothstep(0.0, 1.0, share)
	var shown := from if share < 0.5 else from + 1
	var view := _views[shown].duplicate()
	view["index"] = shown
	view["time"] = lerpf(float(_views[from].get("time", _run.x)), float(_views[from + 1].get("time", _run.x)), eased)
	view["camera"] = _between(_views[from]["camera"], _views[from + 1]["camera"], eased)
	return view


## A camera part way between two, as a bird view. The target moves as the distance does, so that zooming
## from the whole model to a detail keeps the detail where it is in the picture.
func _between(a: Dictionary, b: Dictionary, share: float) -> Dictionary:
	var from := _looking(a)
	var to := _looking(b)
	var near: float = from["distance"]
	var far: float = to["distance"]
	var away := near * pow(far / near, share)
	var moved := share if absf(far - near) < 1e-3 * near else (away - near) / (far - near)
	var target: Vector3 = (from["target"] as Vector3).lerp(to["target"], moved)
	return {
		"mode": "bird", "target": [target.x, target.y, target.z], "distance": away, "span": away,
		"yaw": lerp_angle(from["yaw"], to["yaw"], share), "pitch": lerpf(from["pitch"], to["pitch"], share),
		"exaggeration": lerpf(from["exaggeration"], to["exaggeration"], share),
	}


## Target, distance and direction of a saved camera; a map view becomes a bird view straight down that shows
## as much.
func _looking(camera: Dictionary) -> Dictionary:
	var target: Array = camera["target"]
	var map: bool = camera.get("mode") == "map"
	var away := float(camera.get("distance", 100.0))
	if map:
		away = float(camera.get("span", 100.0)) / (2.0 * tan(deg_to_rad(FOV) / 2.0))
	return {
		"target": Vector3(target[0], target[1], target[2]), "distance": maxf(away, 1.0),
		"yaw": 0.0 if map else float(camera.get("yaw", 0.0)),
		"pitch": -PI / 2.0 if map else float(camera.get("pitch", -0.8)),
		"exaggeration": float(camera.get("exaggeration", 1.0)),
	}
