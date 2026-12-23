# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name ColorMap
extends RefCounted
## The colour scale of a data view: bands with rounded edges, for the water shader and the legend alike.

# ColorBrewer scales. Depth, velocity and water surface run from light to dark, so they also read in grey
# print and by colour-blind people; a level change is blue where lower and red where higher.
const SEQUENTIAL: Array[Color] = [Color("edf8b1"), Color("c7e9b4"), Color("7fcdbb"), Color("41b6c4"),
		Color("1d91c0"), Color("225ea8"), Color("253494"), Color("081d58")]
const LOWER: Array[Color] = [Color("92c5de"), Color("4393c3"), Color("2166ac"), Color("053061")]
const HIGHER: Array[Color] = [Color("f4a582"), Color("d6604d"), Color("b2182b"), Color("67001f")]
const UNCHANGED := Color("f0f0f0")
const MOST := 10  # bands, at most 12 (the shader's arrays)
const FOOT := 0.3048

var colours := PackedColorArray()  # of each band, lowest first
var edges := PackedFloat64Array()  # one more than the colours, in display units
var title := ""
var unit := ""
var open_top := false  # values above the last edge are drawn like the last band

var _per_metre := 1.0  # display units in a metre
var _datum := 0.0  # [m] to take from a value before the shader compares it


## The scale of a colour mode (1 depth, 2 velocity, 3 water surface, 4 level change) for a package.
## `limit` fixes the top of the scale, in display units, to compare models; 0 takes it from the results.
static func of(package: RiverPackage, mode: int, limit := 0.0) -> ColorMap:
	var us: bool = package.manifest["units"] == "US"
	var per_metre := 1.0 / FOOT if us else 1.0
	var limits: Dictionary = package.manifest["max"]
	var datum := float(package.manifest["origin"][2])
	var scale: ColorMap
	match mode:
		2:
			scale = sequential(0.0, float(limits["velocity"]) * per_metre, limit)
			scale.title = "velocity"
			scale.unit = "ft/s" if us else "m/s"
		3:
			scale = sequential((float(limits["stage_low"]) + datum) * per_metre,
					(float(limits["stage_high"]) + datum) * per_metre, limit)
			scale.title = "water level"
			scale.unit = "ft" if us else "m"
			scale._datum = datum
		4:
			var largest := float(package.comparison["max_change"]) * per_metre
			scale = diverging(limit if limit > 0.0 else largest)
			scale.open_top = scale.edges[-1] < largest
			scale.title = "level change"
			scale.unit = "%s, %s − this" % ["ft" if us else "m", package.comparison["name"]]
		_:
			scale = sequential(0.0, float(limits["depth"]) * per_metre, limit)
			scale.title = "depth"
			scale.unit = "ft" if us else "m"
	scale._per_metre = per_metre
	if package.maximum:
		scale.title = "max. " + scale.title
	return scale


## Bands of one rounded width from about `low` to `high`, or to `limit` where one is given.
static func sequential(low: float, high: float, limit := 0.0) -> ColorMap:
	var scale := ColorMap.new()
	var top := limit if limit > low else high
	var step := rounded(maxf(top - low, 1e-3) / MOST)
	var first := floorf(low / step) * step
	while ceili((top - first) / step - 1e-6) > MOST:
		step = rounded(step * 1.01)
		first = floorf(low / step) * step
	var count := maxi(ceili((top - first) / step - 1e-6), 2)
	for i in count + 1:
		scale.edges.append(first + i * step)
	for i in count:
		scale.colours.append(_along(SEQUENTIAL, i / float(count - 1)))
	scale.open_top = high > scale.edges[-1] + 1e-6
	return scale


## Bands of one rounded width on both sides of no change, up to about `largest`.
static func diverging(largest: float) -> ColorMap:
	var scale := ColorMap.new()
	var step := rounded(maxf(largest, 1e-3) / 4.0)
	var side := clampi(ceili(largest / step - 1e-6), 2, 5)  # bands each way, counting the middle one
	for k in range(-side, 0):
		scale.edges.append(k * step)
	for k in range(1, side + 1):
		scale.edges.append(k * step)
	for k in range(side - 1, 0, -1):
		scale.colours.append(_along(LOWER, (k - 1.0) / maxf(side - 2.0, 1.0)))
	scale.colours.append(UNCHANGED)
	for k in range(1, side):
		scale.colours.append(_along(HIGHER, (k - 1.0) / maxf(side - 2.0, 1.0)))
	return scale


## The next of 1, 2, 2.5, 5 times a power of ten that is not below `step`.
static func rounded(step: float) -> float:
	var magnitude := pow(10.0, floorf(log(step) / log(10.0)))
	for factor: float in [1.0, 2.0, 2.5, 5.0]:
		if factor * magnitude >= step * (1.0 - 1e-6):
			return factor * magnitude
	return 10.0 * magnitude


static func _along(table: Array[Color], t: float) -> Color:
	var at := clampf(t, 0.0, 1.0) * (table.size() - 1)
	var i := mini(int(at), table.size() - 2)
	return table[i].lerp(table[i + 1], at - i)


## An edge as written beside the legend, with as many decimals as the band width needs.
func label(edge: int) -> String:
	var step := edges[-1] - edges[-2]
	var decimals := 0
	while decimals < 4 and absf(step * pow(10.0, decimals) - roundf(step * pow(10.0, decimals))) > 1e-6:
		decimals += 1
	return "%.*f" % [decimals, edges[edge] + 0.0]


## Hand the bands to a material whose shader includes ramp.gdshaderinc.
func apply(material: ShaderMaterial) -> void:
	var colour := PackedVector3Array()
	var lower := PackedFloat32Array()
	for i in colours.size():
		colour.append(Vector3(colours[i].r, colours[i].g, colours[i].b))
		lower.append(edges[i] / _per_metre - _datum)
	material.set_shader_parameter("band_colour", colour)
	material.set_shader_parameter("band_edge", lower)
	material.set_shader_parameter("band_count", colours.size())
