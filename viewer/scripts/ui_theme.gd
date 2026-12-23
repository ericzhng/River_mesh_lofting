# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name UiTheme
extends RefCounted
## The one look of the on-screen controls, and how large they are on a given screen.

const PANEL := Color(0.05, 0.07, 0.1, 0.88)  # behind every panel
const RAISED := Color(0.17, 0.22, 0.3, 0.96)  # under the mouse
const CHOSEN := Color(0.2, 0.38, 0.62)  # pressed
const INK := Color(0.93, 0.95, 0.97)


static func make() -> Theme:
	var theme := Theme.new()
	theme.default_font_size = 14
	theme.set_stylebox("panel", "PanelContainer", _box(PANEL, 10.0))
	theme.set_stylebox("panel", "PopupMenu", _box(PANEL, 6.0))
	theme.set_stylebox("hover", "PopupMenu", _box(CHOSEN, 2.0))
	theme.set_constant("v_separation", "PopupMenu", 6)
	for type: String in ["Button", "MenuButton"]:
		theme.set_stylebox("normal", type, _box(PANEL, 5.0, 12.0))
		theme.set_stylebox("hover", type, _box(RAISED, 5.0, 12.0))
		theme.set_stylebox("pressed", type, _box(CHOSEN, 5.0, 12.0))
		theme.set_stylebox("focus", type, StyleBoxEmpty.new())
		for colour: String in ["font_color", "font_hover_color", "font_pressed_color"]:
			theme.set_color(colour, type, INK)
	return theme


static func _box(colour: Color, margin: float, sides := -1.0) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = colour
	box.set_corner_radius_all(5)
	box.set_content_margin_all(margin)
	if sides >= 0.0:
		box.content_margin_left = sides
		box.content_margin_right = sides
	return box


## How much to enlarge the controls in a window of this size on a screen of this density: as Windows is set,
## or with the height of the window, but never so much that they no longer fit.
static func scale_for(window: Vector2, dpi: int) -> float:
	var wanted := maxf(dpi / 96.0, window.y / 1080.0)
	return clampf(wanted, 1.0, maxf(window.y / 720.0, 1.0))
