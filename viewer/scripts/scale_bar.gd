# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name ScaleBar
extends Control
## A scale bar, exact where the view has no perspective.

const WIDEST := 220.0  # [px]

var metres_per_pixel := 0.0  # 0 draws nothing
var units := Units.new()


## Set the scale and redraw, but only if it changed: a redraw makes Godot draw a frame while the viewer rests.
func show_scale(metres: float) -> void:
	if not is_equal_approx(metres, metres_per_pixel):
		metres_per_pixel = metres
		queue_redraw()


## The longest round length of at most `metres` as [length in metres, its label].
static func step(metres: float, us: bool) -> Array:
	var unit := 0.3048 if us else 1.0
	var most := metres / unit
	var power := pow(10.0, floorf(log(most) / log(10.0)))
	var round_ := power
	for factor: float in [2.0, 5.0]:
		if factor * power <= most:
			round_ = factor * power
	var name_ := "ft" if us else "m"
	var shown := round_
	if not us and round_ >= 1000.0:
		shown = round_ / 1000.0
		name_ = "km"
	elif us and round_ >= 5280.0:
		shown = snappedf(round_ / 5280.0, 0.01)
		name_ = "mi"
	var figure := str(int(shown)) if is_equal_approx(shown, roundf(shown)) else String.num(shown, 2)
	return [round_ * unit, "%s %s" % [figure, name_]]


func _draw() -> void:
	if metres_per_pixel <= 0.0:
		return
	var found := step(WIDEST * metres_per_pixel, units.us)
	var length: float = found[0] / metres_per_pixel
	var font := get_theme_default_font()
	draw_rect(Rect2(0, 0, WIDEST + 24.0, 40), UiTheme.PANEL)
	draw_string(font, Vector2(12, 17), found[1], HORIZONTAL_ALIGNMENT_LEFT, -1, 14, UiTheme.INK)
	for i in 4:  # light and dark quarters
		draw_rect(Rect2(12 + length * i / 4.0, 24, length / 4.0, 7), Color.WHITE if i % 2 == 0 else Color.BLACK)
	draw_rect(Rect2(12, 24, length, 7), UiTheme.INK, false, 1.0)
