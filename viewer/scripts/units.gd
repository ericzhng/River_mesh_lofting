class_name Units
extends RefCounted
## Display units: values are stored in metres and shown in the units of the HEC-RAS project.

var us := false


func length(metres: float) -> String:
	return "%.2f ft" % (metres / 0.3048) if us else "%.2f m" % metres


func speed(metres_per_second: float) -> String:
	return "%.2f ft/s" % (metres_per_second / 0.3048) if us else "%.2f m/s" % metres_per_second


func flow(cubic_metres: float) -> String:
	return "%.0f cfs" % (cubic_metres / pow(0.3048, 3.0)) if us else "%.2f m³/s" % cubic_metres
