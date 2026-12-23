# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name FigureDialogs
extends Node
## Asks for what a saved view, a picture or a video needs.

signal view_named(name_: String)
signal picture_asked(path: String, size: Vector2i, title: String, marked: bool)
signal video_asked(path: String, size: Vector2i, seconds: float, title: String, marked: bool)

const AS_SHOWN := Vector2i.ZERO  # the size of the window
const PICTURES: Array[Vector2i] = [AS_SHOWN, Vector2i(1920, 1080), Vector2i(2560, 1440), Vector2i(3840, 2160),
		Vector2i(7680, 4320)]
const VIDEOS: Array[Vector2i] = [Vector2i(1280, 720), Vector2i(1920, 1080), Vector2i(2560, 1440),
		Vector2i(3840, 2160)]

var _name := ConfirmationDialog.new()
var _name_box := LineEdit.new()
var _picture := ConfirmationDialog.new()
var _picture_size := OptionButton.new()
var _picture_title := LineEdit.new()
var _picture_marked := CheckBox.new()
var _video := ConfirmationDialog.new()
var _video_size := OptionButton.new()
var _video_seconds := SpinBox.new()
var _video_title := LineEdit.new()
var _video_marked := CheckBox.new()
var _video_says := Label.new()
var _save := FileDialog.new()
var _saving: Callable  # what to do with the file chosen
var _stem := ""  # path of the package without its extension


func _ready() -> void:
	_name.title = "Save this view"
	_name_box.custom_minimum_size.x = 320
	_name.add_child(_column(["Name", _name_box]))
	_name.register_text_enter(_name_box)
	_name.confirmed.connect(func() -> void:
		if not _name_box.text.strip_edges().is_empty():
			view_named.emit(_name_box.text.strip_edges()))
	add_child(_name)

	_picture.title = "Picture"
	for size in PICTURES:
		_picture_size.add_item("As the window" if size == AS_SHOWN else "%d × %d" % [size.x, size.y])
	_picture_size.select(3)
	_picture_marked.text = "Title, legend and north arrow"
	_picture_marked.button_pressed = true
	_picture.add_child(_column(["Size", _picture_size, "Title", _picture_title, _picture_marked]))
	_picture.confirmed.connect(func() -> void:
		var size := PICTURES[_picture_size.selected]
		var title := _picture_title.text
		var marked := _picture_marked.button_pressed
		_ask_file("png ; PNG picture", _stem + ".png",
				func(path: String) -> void: picture_asked.emit(path, size, title, marked)))
	add_child(_picture)

	_video.title = "Video"
	for size in VIDEOS:
		_video_size.add_item("%d × %d" % [size.x, size.y])
	_video_size.select(1)
	_video_seconds.min_value = 1.0
	_video_seconds.max_value = 60.0
	_video_seconds.value = 4.0
	_video_marked.text = "Title, legend and north arrow"
	_video_marked.button_pressed = true
	_video.add_child(_column([_video_says, "Size", _video_size, "Seconds from one view to the next", _video_seconds,
			"Title", _video_title, _video_marked]))
	_video.confirmed.connect(func() -> void:
		_video_seconds.apply()
		var size := VIDEOS[_video_size.selected]
		var seconds := _video_seconds.value
		var title := _video_title.text
		var marked := _video_marked.button_pressed
		var mp4 := VideoFile.has_ffmpeg()
		_ask_file("mp4 ; MP4 video" if mp4 else "avi ; AVI video", _stem + (".mp4" if mp4 else ".avi"),
				func(path: String) -> void: video_asked.emit(path, size, seconds, title, marked)))
	add_child(_video)

	_save.file_mode = FileDialog.FILE_MODE_SAVE_FILE
	_save.access = FileDialog.ACCESS_FILESYSTEM
	_save.use_native_dialog = true
	_save.file_selected.connect(func(path: String) -> void: _saving.call(path))
	add_child(_save)


## The package that is open: its files are saved beside it, and `title` names it.
func setup(package_path: String, title: String) -> void:
	_stem = package_path.get_basename()
	_picture_title.text = title
	_video_title.text = title


func ask_view(suggested: String) -> void:
	_name_box.text = suggested
	_name.popup_centered()
	_name_box.grab_focus()
	_name_box.select_all()


## `largest` is the widest picture the quality level allows.
func ask_picture(largest: int) -> void:
	for i in PICTURES.size():
		_picture_size.set_item_disabled(i, PICTURES[i].x > largest)
	if PICTURES[_picture_size.selected].x > largest:
		_picture_size.select(1)
	_picture.popup_centered()


func ask_video(n_views: int) -> void:
	_video_says.text = ("The flight goes through the %d saved views in order." % n_views if n_views > 1
			else "The whole run plays from %s.\nSave two or more views to fly between them."
					% ("the saved view" if n_views == 1 else "this view"))
	_video_seconds.editable = n_views > 1
	_video.popup_centered()


func _column(parts: Array) -> VBoxContainer:
	var column := VBoxContainer.new()
	for part: Variant in parts:
		if part is String:
			var label := Label.new()
			label.text = part
			column.add_child(label)
		else:
			column.add_child(part)
	return column


func _ask_file(filter: String, suggested: String, then: Callable) -> void:
	_saving = then
	_save.filters = PackedStringArray(["*." + filter])
	_save.current_dir = suggested.get_base_dir()
	_save.current_file = suggested.get_file()
	_save.popup_centered_ratio(0.6)
