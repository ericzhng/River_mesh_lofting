extends SceneTree
## Print probe values of a package: godot --headless --script res://tests/probe_dump.gd -- file "section,time;..."


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var package := RiverPackage.load_file(args[0])
	if not package.error.is_empty():
		printerr(package.error)
		quit(1)
		return
	for pair in args[1].split(";"):
		var parts := pair.split(",")
		print("PROBE ", JSON.stringify(package.probe(int(parts[0]), float(parts[1])), "", true, true))
	quit()
