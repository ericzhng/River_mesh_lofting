# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name Figure
extends Control
## What a saved picture or video frame says around the model: title, date and time, legend, north arrow and,
## in the map view, a scale bar. Its unit is a pixel of a picture 1080 high.

const MARGIN := 24.0

var legend := Legend.new()
var scale_bar := ScaleBar.new()

var _title := ""
var _lines := PackedStringArray()
var _north := Vector2.UP  # where north is in the picture


func _init() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	theme = UiTheme.make()
	add_child(legend)
	add_child(scale_bar)


## `bands` is the colour scale in use or null; `metres_per_unit` the scale where it is exact, else 0.
func show_marks(title: String, lines: PackedStringArray, bands: ColorMap, north: Vector2,
		metres_per_unit: float, units: Units) -> void:
	_title = title
	_lines = lines
	_north = north
	legend.visible = bands != null
	if bands != null:
		legend.size.x = 138.0
		legend.show_scale(bands)
		legend.position = Vector2(size.x - MARGIN - legend.size.x, MARGIN)
	scale_bar.units = units
	scale_bar.position = Vector2(MARGIN, size.y - MARGIN - 40.0)
	scale_bar.metres_per_pixel = metres_per_unit
	scale_bar.queue_redraw()
	queue_redraw()


func _draw() -> void:
	var font := get_theme_default_font()
	var wide := font.get_string_size(_title, HORIZONTAL_ALIGNMENT_LEFT, -1, 28).x
	for line in _lines:
		wide = maxf(wide, font.get_string_size(line, HORIZONTAL_ALIGNMENT_LEFT, -1, 18).x)
	draw_rect(Rect2(MARGIN, MARGIN, wide + 28.0, 48.0 + 26.0 * _lines.size()), UiTheme.PANEL)
	draw_string(font, Vector2(MARGIN + 14.0, MARGIN + 34.0), _title, HORIZONTAL_ALIGNMENT_LEFT, -1, 28, UiTheme.INK)
	for i in _lines.size():
		draw_string(font, Vector2(MARGIN + 14.0, MARGIN + 62.0 + 26.0 * i), _lines[i], HORIZONTAL_ALIGNMENT_LEFT, -1,
				18, UiTheme.INK)
	# The north arrow, bottom right: its far half white, its near half grey, and an N at its point.
	var centre := size - Vector2(MARGIN + 36.0, MARGIN + 36.0)
	var side := _north.orthogonal()
	draw_circle(centre, 36.0, UiTheme.PANEL, true, -1.0, true)
	var tip := centre + _north * 14.0
	var tail := centre - _north * 24.0
	var notch := centre - _north * 12.0
	draw_colored_polygon(PackedVector2Array([tip, tail + side * 11.0, notch]), Color.WHITE)
	draw_colored_polygon(PackedVector2Array([tip, notch, tail - side * 11.0]), Color(0.6, 0.63, 0.66))
	var letter := centre + _north * 24.0
	draw_string(font, letter + Vector2(-6.0, 5.5), "N", HORIZONTAL_ALIGNMENT_CENTER, 12.0, 15, UiTheme.INK)
