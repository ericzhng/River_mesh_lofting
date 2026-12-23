class_name Legend
extends Control
## Colour bar of the data views: the highest band on top, and the values at the edges of the bands.

const ROW := 18.0
const BAR := 24.0  # width of the colour bar
const TOP := 46.0  # of the bar, under title and unit

var _scale: ColorMap


func show_scale(scale: ColorMap) -> void:
	_scale = scale
	size.y = TOP + ROW * scale.colours.size() + 12.0
	queue_redraw()


func _draw() -> void:
	if _scale == null:
		return
	draw_rect(Rect2(Vector2.ZERO, size), Color(0, 0, 0, 0.55))
	var font := get_theme_default_font()
	draw_string(font, Vector2(10, 18), _scale.title, HORIZONTAL_ALIGNMENT_LEFT, size.x - 16, 14)
	draw_string(font, Vector2(10, 35), _scale.unit, HORIZONTAL_ALIGNMENT_LEFT, size.x - 16, 13)  # clips long names
	var count := _scale.colours.size()
	for i in count:
		draw_rect(Rect2(10, TOP + ROW * (count - 1 - i), BAR, ROW), _scale.colours[i])
	for i in count + 1:
		var text := _scale.label(i)
		if i == count and _scale.open_top:
			text += " +"
		draw_string(font, Vector2(16 + BAR, TOP + ROW * (count - i) + 5.0), text, HORIZONTAL_ALIGNMENT_LEFT, -1, 13)
