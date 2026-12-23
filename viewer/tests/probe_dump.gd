extends SceneTree
## Print probe values of a package: godot --headless --script res://tests/probe_dump.gd -- file "section,time;c<cell>,time;..."


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var package := RiverPackage.load_file(args[0])
	if not package.error.is_empty():
		printerr(package.error)
		quit(1)
		return
	for pair in args[1].split(";"):
		var parts := pair.split(",")
		var time := float(parts[1])
		var values := (package.probe_cell(int(parts[0].substr(1)), time) if parts[0].begins_with("c")
				else package.probe(int(parts[0]), time))
		print("PROBE ", JSON.stringify(values, "", true, true))
	quit()
