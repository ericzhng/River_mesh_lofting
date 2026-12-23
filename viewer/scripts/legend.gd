class_name Legend
extends Control
## Colour bar for the data colour modes; same stops as shaders/ramp.gdshaderinc.

const STOPS: Array[Color] = [Color(0.10, 0.13, 0.55), Color(0.05, 0.50, 0.80), Color(0.15, 0.75, 0.35),
		Color(0.97, 0.85, 0.10), Color(0.85, 0.12, 0.08)]

var title := ""
var low := ""
var high := ""


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(0, 0, 0, 0.55))
	var font := get_theme_default_font()
	draw_string(font, Vector2(10, 18), title, HORIZONTAL_ALIGNMENT_LEFT, -1, 14)
	var bar := Rect2(10, 26, size.x - 20, 14)
	for i in 100:
		var t := i / 99.0 * 4.0
		var k := mini(int(t), 3)
		draw_rect(Rect2(bar.position.x + bar.size.x * i / 100.0, bar.position.y, bar.size.x / 100.0 + 1.0,
				bar.size.y), STOPS[k].lerp(STOPS[k + 1], t - k))
	draw_string(font, Vector2(10, 58), low, HORIZONTAL_ALIGNMENT_LEFT, -1, 13)
	draw_string(font, Vector2(10, 58), high, HORIZONTAL_ALIGNMENT_RIGHT, size.x - 20, 13)
