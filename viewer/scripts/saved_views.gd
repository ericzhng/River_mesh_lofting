# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name SavedViews
extends RefCounted
## Views the user saved, in a small file beside the package (<name>.views.json). A view is a dictionary with a
## "name", a "camera" as CameraRig.view() gives it, and what was shown; see main.gd.

var path := ""  # of the file; empty before a package is open
var views: Array[Dictionary] = []


## Read the views saved beside a package; there may be none.
func load_beside(package_path: String) -> void:
	path = package_path.get_basename() + ".views.json"
	views.clear()
	if not FileAccess.file_exists(path):
		return
	var parsed: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not (parsed is Dictionary and parsed.get("views") is Array):
		push_warning("Cannot read the saved views in %s" % path)
		return
	for view: Variant in parsed["views"]:
		if view is Dictionary and view.has("name") and view.get("camera") is Dictionary \
				and view["camera"].get("target") is Array:
			views.append(view)


func names() -> PackedStringArray:
	return PackedStringArray(views.map(func(view: Dictionary) -> String: return str(view["name"])))


## The view of this name, or an empty dictionary.
func find(name_: String) -> Dictionary:
	var at := names().find(name_)
	return {} if at < 0 else views[at]


## A name that no view has yet.
func free_name() -> String:
	var number := views.size() + 1
	while not find("View %d" % number).is_empty():
		number += 1
	return "View %d" % number


## Keep a view, in place of an earlier one of the same name, and write the file.
func put(view: Dictionary) -> Error:
	var at := names().find(str(view["name"]))
	if at < 0:
		views.append(view)
	else:
		views[at] = view
	return _save()


func remove(name_: String) -> Error:
	var at := names().find(name_)
	if at >= 0:
		views.remove_at(at)
	return _save()


func _save() -> Error:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return FileAccess.get_open_error()
	file.store_string(JSON.stringify({"views": views}, "\t"))
	return file.get_error()
