class_name Playback
extends RefCounted
## Two clocks: the hydrograph runs fast, ripples and tracers run at their true speed.

var start := 0.0
var end := 1.0
var time := 0.0  # model time of the hydrograph [s]
var speed := 600.0  # hydrograph seconds per real second
var flow_speed := 1.0  # ripple and tracer seconds per real second
var playing := true
var steady := false  # time then counts profiles, each shown for one unit
var flow_time := 0.0


func setup(package: RiverPackage) -> void:
	start = package.times[0]
	end = package.times[package.n_times - 1]
	time = start
	steady = not package.profiles.is_empty()
	if steady:
		end = float(package.n_times)
		speed = 0.5  # profiles per second
	else:
		speed = clampf((end - start) / 60.0, 1.0, 3600.0)  # whole run in about a minute


func advance(delta: float) -> void:
	if not playing:
		return
	flow_time = fmod(flow_time + delta * flow_speed, 3600.0)
	time += delta * speed
	if time > end or (steady and time >= end):
		time = start


## Halve or double the playing speed.
func change_speed(factor: float) -> void:
	var limits := Vector2(0.125, 8.0) if steady else Vector2(1.0, 57600.0)
	speed = clampf(speed * factor, limits.x, limits.y)


func seek(to: float) -> void:
	time = clampf(to, start, end)
