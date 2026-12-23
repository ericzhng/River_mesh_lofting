class_name WaterLook
extends RefCounted
## How water looks: the ripple and foam texture, made once at start-up, and settings from clear to muddy.
## Author: Hui Zhang <buaa.zhanghui@gmail.com>
## Date: 2026-12-23
## Copyright: (c) 2026 Hui Zhang. All rights reserved.

const SIZE := 256  # pixels a side of the texture, which repeats
const NAMES: Array[String] = ["clear", "natural", "silty", "muddy"]
## Per setting: how much of each colour a metre of water takes, the colour of deep water, and the colours at
## the top and bottom of a face of water where the land is cut.
const ABSORB: Array[Vector3] = [Vector3(0.45, 0.12, 0.09), Vector3(0.85, 0.42, 0.34), Vector3(1.5, 1.2, 1.3),
		Vector3(2.6, 2.9, 3.7)]
const BODY: Array[Vector3] = [Vector3(0.004, 0.05, 0.08), Vector3(0.008, 0.055, 0.065),
		Vector3(0.07, 0.08, 0.045), Vector3(0.17, 0.11, 0.045)]
const FACE_TOP: Array[Color] = [Color(0.08, 0.3, 0.4), Color(0.09, 0.27, 0.31), Color(0.28, 0.31, 0.2),
		Color(0.42, 0.31, 0.17)]
const FACE_BOTTOM: Array[Color] = [Color(0.01, 0.08, 0.14), Color(0.012, 0.075, 0.095), Color(0.1, 0.12, 0.07),
		Color(0.2, 0.14, 0.07)]

static var _texture: ImageTexture


## Red and green: the slope of the ripples; blue: the foam pattern. The same on every run.
static func texture() -> ImageTexture:
	if _texture != null:
		return _texture
	var height := _noise(FastNoiseLite.TYPE_SIMPLEX_SMOOTH, 9.0, 3)
	var foam := _noise(FastNoiseLite.TYPE_CELLULAR, 22.0, 2)
	var slopes := PackedVector2Array()
	slopes.resize(SIZE * SIZE)
	var square := 0.0
	for y in SIZE:
		for x in SIZE:
			var slope := Vector2(
					height[y * SIZE + (x + 1) % SIZE] - height[y * SIZE + (x + SIZE - 1) % SIZE],
					height[(y + 1) % SIZE * SIZE + x] - height[(y + SIZE - 1) % SIZE * SIZE + x])
			slopes[y * SIZE + x] = slope
			square += slope.length_squared()
	var scale := 0.25 / maxf(sqrt(square / (SIZE * SIZE)), 1e-6)  # a quarter of the range is typical
	var data := PackedByteArray()
	data.resize(SIZE * SIZE * 3)
	for i in SIZE * SIZE:
		data[3 * i] = clampi(roundi(127.5 + 127.5 * slopes[i].x * scale), 0, 255)
		data[3 * i + 1] = clampi(roundi(127.5 + 127.5 * slopes[i].y * scale), 0, 255)
		data[3 * i + 2] = foam[i]
	var image := Image.create_from_data(SIZE, SIZE, false, Image.FORMAT_RGB8, data)
	image.generate_mipmaps()  # far away the ripples average out to calm water
	_texture = ImageTexture.create_from_image(image)
	return _texture


## A repeating noise of SIZE x SIZE values from 0 to 255 with about `features` bumps across.
static func _noise(type: FastNoiseLite.NoiseType, features: float, octaves: int) -> PackedByteArray:
	var noise := FastNoiseLite.new()
	noise.seed = 7
	noise.noise_type = type
	noise.frequency = features / SIZE
	noise.fractal_octaves = octaves
	var image := noise.get_seamless_image(SIZE, SIZE)
	image.convert(Image.FORMAT_L8)
	return image.get_data()
