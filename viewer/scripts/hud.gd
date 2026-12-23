class_name Hud
extends CanvasLayer
## On-screen controls and read-outs.

signal map_picked(x: float, z: float)

const COLOR_MODES := ["realistic", "depth", "velocity", "water surface", "water level change"]
const HELP := """left-drag rotate    right-drag or Shift-drag pan    wheel zoom    click a cross-section or 2D cell for details
1 bird   2 fly   3 walk   4 map    W A S D move    Q E down/up    Shift faster    wheel while dragging: fly speed
Space play/pause    , . hydrograph speed    [ ] ripple speed    - = vertical exaggeration
C colour mode    X cross-sections and cells    T streaks, arrows    G ground    R reset view    O open    H help
V save view    I picture    F long profile    P maximum flood    L quality    M water clear to muddy    ; ' turn the sun (with Shift: lower, higher)"""

var units := Units.new()
var toolbar := Toolbar.new()
var notes := PanelContainer.new()  # what the converter could not read or show
var quality := ""  # name of the quality level in use
var water := ""  # name of the water setting in use
var info := Label.new()
var help := Label.new()
var map := MapView.new()
var probe := ProbePanel.new()
var legend := Legend.new()
var profile := LongProfile.new()  # along the river
var scale_bar := ScaleBar.new()  # in the map view

var _root := Control.new()
var _notes_text := Label.new()
var _help_wanted := false
var _hidden: Array[Control] = []  # while a picture or video is made
var _loading := PanelContainer.new()
var _loading_label := Label.new()
var _loading_bar := ProgressBar.new()
var _play := Button.new()
var _slider := HSlider.new()
var _clock := Label.new()
var _playback: Playback
var _package: RiverPackage


func _ready() -> void:
	var root := _root
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.theme = UiTheme.make()
	add_child(root)
	get_viewport().size_changed.connect(_fit)
	_fit()
	for label: Label in [info, help]:
		label.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
		label.add_theme_constant_override("outline_size", 5)
		label.add_theme_font_size_override("font_size", 14)
		label.mouse_filter = Control.MOUSE_FILTER_IGNORE
		root.add_child(label)
	toolbar.position = Vector2(14, 8)
	root.add_child(toolbar)
	info.position = Vector2(14, 48)
	help.text = HELP
	help.visible = false
	_notes_text.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_notes_text.custom_minimum_size.x = 440
	var close := Button.new()
	close.text = "Close"
	close.focus_mode = Control.FOCUS_NONE
	close.size_flags_horizontal = Control.SIZE_SHRINK_END
	close.pressed.connect(func() -> void: notes.visible = false)
	var listed := VBoxContainer.new()
	listed.add_child(_notes_text)
	listed.add_child(close)
	notes.add_child(listed)
	notes.position = Vector2(14, 112)
	notes.visible = false
	_anchor(help, Vector2(0, 1), Rect2(14, -164, 800, 108))
	_anchor(map, Vector2(1, 0), Rect2(-314, 14, 300, 220))
	_anchor(probe, Vector2(1, 1), Rect2(-474, -482, 460, 420))
	_anchor(legend, Vector2(1, 0), Rect2(-460, 14, 138, 66))  # left of the map, clear of the panel below
	_anchor(scale_bar, Vector2(0, 1), Rect2(14, -96, 244, 40))
	scale_bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	scale_bar.visible = false
	map.picked.connect(func(x: float, z: float) -> void: map_picked.emit(x, z))
	for control: Control in [map, probe, legend, scale_bar, profile, notes]:
		root.add_child(control)
	probe.visible = false
	profile.visible = false
	profile.anchor_top = 1.0
	profile.anchor_bottom = 1.0
	profile.anchor_right = 1.0
	profile.offset_left = 14
	profile.offset_top = -292
	profile.offset_bottom = -52
	profile.picked.connect(func(x: float, z: float) -> void: map_picked.emit(x, z))

	var bar := HBoxContainer.new()
	bar.anchor_top = 1.0
	bar.anchor_right = 1.0
	bar.anchor_bottom = 1.0
	bar.offset_left = 14
	bar.offset_right = -14
	bar.offset_top = -44
	bar.offset_bottom = -10
	bar.add_theme_constant_override("separation", 12)
	root.add_child(bar)
	_play.custom_minimum_size.x = 70
	_play.focus_mode = Control.FOCUS_NONE
	_play.pressed.connect(func() -> void: _playback.playing = not _playback.playing)
	bar.add_child(_play)
	_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_slider.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_slider.focus_mode = Control.FOCUS_NONE
	_slider.value_changed.connect(func(value: float) -> void: _playback.seek(value))
	bar.add_child(_slider)
	_clock.custom_minimum_size.x = 300
	_clock.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))  # the paper of the map is light
	_clock.add_theme_constant_override("outline_size", 5)
	bar.add_child(_clock)

	var column := VBoxContainer.new()
	column.add_child(_loading_label)
	_loading_bar.custom_minimum_size.x = 360
	_loading_bar.max_value = 1.0
	_loading_bar.step = 0.0
	column.add_child(_loading_bar)
	var padding := MarginContainer.new()
	for side: String in ["left", "top", "right", "bottom"]:
		padding.add_theme_constant_override("margin_" + side, 16)
	padding.add_child(column)
	_loading.add_child(padding)
	_loading.set_anchors_preset(Control.PRESET_CENTER)
	_loading.grow_horizontal = Control.GROW_DIRECTION_BOTH
	_loading.grow_vertical = Control.GROW_DIRECTION_BOTH
	_loading.visible = false
	root.add_child(_loading)


## Controls grow with the screen; the 3D view is not touched.
func _fit() -> void:
	var window := get_viewport().get_visible_rect().size
	var factor := UiTheme.scale_for(window, DisplayServer.screen_get_dpi())
	scale = Vector2(factor, factor)
	_root.size = window / factor


## Show or hide the long profile. Models without cross-sections have none.
func show_profile(on: bool) -> void:
	profile.visible = on and _package.n_sections > 0
	help.visible = _help_wanted and not profile.visible


## Show or hide the key help, which takes the place of the long profile.
func toggle_help() -> void:
	_help_wanted = not help.visible
	if _help_wanted:
		profile.visible = false
	help.visible = _help_wanted


## The profile runs through the reach of the open section, and stays clear of its panel.
func _update_profile(rig: CameraRig) -> void:
	var open := probe.section if probe.visible else -1
	var wanted := profile.reach
	if open >= 0 and not profile.sections.has(open):
		wanted = int(_package.manifest["sections"][open]["reach_index"])
	if wanted < 0:
		wanted = 0
	if wanted != profile.reach:
		profile.show_reach(wanted)
	profile.offset_right = -488.0 if probe.visible else -14.0
	profile.selected = open
	profile.time = _playback.time
	profile.here = Vector2(rig.target.x, rig.target.z)
	profile.queue_redraw()


## Show what is being opened and how far it has got (0 to 1).
func show_loading(text: String, share: float) -> void:
	_loading_label.text = text
	_loading_bar.value = share
	_loading.visible = true


## Put all but the progress bar away while a picture or a video is made, and back.
func set_busy(on: bool) -> void:
	if on:
		_hidden.clear()
		for child: Control in _root.get_children():
			if child != _loading and child.visible:
				child.visible = false
				_hidden.append(child)
		return
	for child in _hidden:
		child.visible = true
	_hidden.clear()
	_loading.visible = false


## The moment shown: date and time, the profile, or the maximum.
static func moment(package: RiverPackage, playback: Playback) -> String:
	if package.maximum:
		return "maximum of the run"
	if not package.profiles.is_empty():
		var shown := int(package.frame_of(playback.time))
		return "profile %s  (%d of %d)" % [package.profiles[shown], shown + 1, package.n_times]
	var since := playback.time - playback.start
	var date := Units.date_time(package.manifest["start"], since)
	return "%s   +%.2f h" % [date, since / 3600.0] if date else "+%.2f h" % (since / 3600.0)


func loading_text() -> String:
	return _loading_label.text


func hide_loading() -> void:
	_loading.visible = false


func _anchor(control: Control, corner: Vector2, rect: Rect2) -> void:
	control.anchor_left = corner.x
	control.anchor_right = corner.x
	control.anchor_top = corner.y
	control.anchor_bottom = corner.y
	control.offset_left = rect.position.x
	control.offset_top = rect.position.y
	control.offset_right = rect.end.x
	control.offset_bottom = rect.end.y
	control.size = rect.size


func setup(package: RiverPackage, playback: Playback, rig: CameraRig) -> void:
	_package = package
	_playback = playback
	units.us = package.manifest["units"] == "US"
	scale_bar.units = units
	_slider.min_value = playback.start
	_slider.max_value = playback.end
	_slider.step = 0.0
	map.setup(package, rig)
	profile.setup(package, units)
	profile.visible = false
	help.visible = _help_wanted
	var listed: Array = package.manifest["notes"]
	_notes_text.text = "Notes on this model\n\n• " + "\n• ".join(PackedStringArray(listed))
	toolbar.notes.text = "Notes (%d)" % listed.size()
	toolbar.notes.visible = not listed.is_empty()
	notes.visible = false
	probe.setup(package, units)


func update(rig: CameraRig, color_mode: int) -> void:
	_play.text = "Pause" if _playback.playing else "Play"
	_slider.set_value_no_signal(_playback.time)
	var speed_text := "hydrograph ×%.0f" % _playback.speed
	_clock.text = moment(_package, _playback)
	if not _package.maximum and not _package.profiles.is_empty():
		speed_text = "%s profiles per second" % _playback.speed
	var lines := [
		"%s   ·   %s" % [_package.manifest["name"], CameraRig.NAMES[rig.mode]],
		"%s   ripples and tracers ×%.2f   %s%s quality%s" % [speed_text, _playback.flow_speed,
				"%d fps   " % Engine.get_frames_per_second() if _playback.playing else "", quality,
				"" if water == "natural" else "   %s water" % water],
	]
	if _package.maximum:
		lines.append("MAXIMUM FLOOD: the highest water of the run at every place, not one moment")
	if rig.exaggeration != 1.0:
		lines.append("VERTICAL EXAGGERATION ×%.1f" % rig.exaggeration)
	info.text = "\n".join(lines)
	legend.visible = color_mode > 0
	# The long profile and the key help take its corner.
	scale_bar.visible = rig.mode == CameraRig.Mode.MAP and not profile.visible and not help.visible
	if scale_bar.visible:  # this screen's pixels are `scale` times those of the controls
		scale_bar.show_scale(rig.span / get_viewport().get_visible_rect().size.y * scale.y)
	probe.time = _playback.time
	probe.queue_redraw()
	if profile.visible:
		_update_profile(rig)
