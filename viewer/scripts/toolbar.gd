# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name Toolbar
extends HBoxContainer
## The buttons along the top. Menus are filled when they open, from what `state` says is in use.

signal chosen(action: StringName, value: int)

const MENUS: Array[String] = ["View", "Colours", "Layers", "Settings", "Views"]

var state: Callable  # returns a Dictionary of what is in use; see main.gd
var menus := {}  # title -> PopupMenu
var notes: Button


func _init() -> void:
	add_theme_constant_override("separation", 6)
	_button("Open…", &"open")
	for title in MENUS:
		var menu := MenuButton.new()
		menu.text = title + " ▾"
		menu.flat = false
		add_child(menu)
		var popup := menu.get_popup()
		popup.about_to_popup.connect(fill.bind(title))
		popup.index_pressed.connect(func(index: int) -> void: press(title, index))
		menus[title] = popup
	_button("Picture…", &"picture")
	_button("Video…", &"video")
	notes = _button("Notes", &"notes")
	_button("Keys", &"help")


func _button(text: String, action: StringName) -> Button:
	var button := Button.new()
	button.text = text
	button.focus_mode = Control.FOCUS_NONE
	button.pressed.connect(func() -> void: chosen.emit(action, 0))
	add_child(button)
	return button


## Do what an item of a menu says.
func press(title: String, index: int) -> void:
	var meant: Array = (menus[title] as PopupMenu).get_item_metadata(index)
	chosen.emit(meant[0], meant[1])


func fill(title: String) -> void:
	var menu: PopupMenu = menus[title]
	menu.clear()
	var now: Dictionary = state.call()
	match title:
		"View":
			for i in CameraRig.NAMES.size():
				_radio(menu, ["Bird view   1", "Fly   2", "Walk   3", "Map (north up)   4"][i], &"mode", i, now["mode"] == i)
			_item(menu, "Reset view   R", &"reset")
			menu.add_separator("Vertical exaggeration   - =")
			for factor: int in [1, 2, 5, 10]:
				_radio(menu, "True scale" if factor == 1 else "×%d" % factor, &"exaggeration", factor,
						is_equal_approx(now["exaggeration"], factor))
		"Colours":
			var names := ["Realistic", "Depth", "Velocity", "Water level", "Level change"]
			for i: int in now["colours"]:
				_radio(menu, names[i], &"color", i, now["color"] == i, not (i == 2 and now["maximum"]))
			_check(menu, "Maximum flood   P", &"maximum", now["maximum"], now["has_maximum"])
			_item(menu, "Top of the colour scale…", &"limit", now["color"] > 0)
			menu.add_separator("Water   M")
			for i in WaterLook.NAMES.size():
				_radio(menu, WaterLook.NAMES[i].capitalize(), &"water", i, now["water"] == i)
		"Layers":
			_check(menu, "Cross-sections and cells   X", &"overlay", now["overlay"])
			_check(menu, "Ground   G", &"ground", now["ground"], now["has_ground"])
			_check(menu, "Overview map", &"map", now["map"])
			_check(menu, "Long profile   F", &"profile", now["profile"], now["has_profile"])
			menu.add_separator("Flow   T")
			for entry: Array in [["Streaks", RiverBuilder.STREAKS], ["Arrows", RiverBuilder.ARROWS_SHOWN],
					["Not shown", RiverBuilder.NO_TRACERS]]:
				_radio(menu, entry[0], &"flow", entry[1], now["flow"] == entry[1])
		"Views":
			_item(menu, "Save this view…   V", &"save_view")
			var saved: PackedStringArray = now["views"]
			if not saved.is_empty():
				menu.add_separator("Go to")
				for i in saved.size():
					_item(menu, saved[i], &"go_view", true, i)
				menu.add_separator("Remove")
				for i in saved.size():
					_item(menu, "Remove %s" % saved[i], &"remove_view", true, i)
		"Settings":
			menu.add_separator("Quality   L")
			for i in Scenery.NAMES.size():
				_radio(menu, Scenery.NAMES[i].capitalize(), &"quality", i, now["quality"] == i)
			_check(menu, "Ray-traced reflections (trial)", &"rays", now["rays"], now["can_trace"])
			menu.add_separator("Sun   ; '")
			_item(menu, "Turn left", &"sun_turn", true, -15)
			_item(menu, "Turn right", &"sun_turn", true, 15)
			_item(menu, "Lower", &"sun_raise", true, -5)
			_item(menu, "Higher", &"sun_raise", true, 5)


func _item(menu: PopupMenu, text: String, action: StringName, enabled := true, value := 0) -> void:
	menu.add_item(text)
	_mean(menu, action, value, enabled)


func _radio(menu: PopupMenu, text: String, action: StringName, value: int, on: bool, enabled := true) -> void:
	menu.add_radio_check_item(text)
	menu.set_item_checked(menu.item_count - 1, on)
	_mean(menu, action, value, enabled)


func _check(menu: PopupMenu, text: String, action: StringName, on: bool, enabled := true) -> void:
	menu.add_check_item(text)
	menu.set_item_checked(menu.item_count - 1, on)
	_mean(menu, action, 0, enabled)


func _mean(menu: PopupMenu, action: StringName, value: int, enabled: bool) -> void:
	menu.set_item_metadata(menu.item_count - 1, [action, value])
	menu.set_item_disabled(menu.item_count - 1, not enabled)
