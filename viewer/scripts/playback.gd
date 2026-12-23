class_name Playback
extends RefCounted
## Two clocks: the hydrograph runs fast, ripples and tracers run at their true speed.

var start := 0.0
var end := 1.0
var time := 0.0  # model time of the hydrograph [s]
var speed := 600.0  # hydrograph seconds per real second
var flow_speed := 1.0  # ripple and tracer seconds per real second
var playing := true
var flow_time := 0.0


func setup(package: RiverPackage) -> void:
	start = package.times[0]
	end = package.times[package.n_times - 1]
	time = start
	speed = clampf((end - start) / 60.0, 1.0, 3600.0)  # whole run in about a minute


func advance(delta: float) -> void:
	if not playing:
		return
	flow_time = fmod(flow_time + delta * flow_speed, 3600.0)
	time += delta * speed
	if time > end:
		time = start


func seek(to: float) -> void:
	time = clampf(to, start, end)
