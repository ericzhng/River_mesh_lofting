class_name Units
extends RefCounted
## Display units: values are stored in metres and shown in the units of the HEC-RAS project.

const MONTHS: Array[String] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
		"DEC"]

var us := false


## The date and time `seconds` after a HEC-RAS time stamp such as "01JUN2026 00:00:00"; empty if `stamp` is
## not one.
static func date_time(stamp: String, seconds: float) -> String:
	var parts := stamp.split(" ", false)
	if parts.size() != 2 or parts[0].length() != 9:
		return ""
	var month := MONTHS.find(parts[0].substr(2, 3).to_upper()) + 1
	var clock := parts[1].split(":")
	if month == 0 or clock.size() < 2:
		return ""
	var at := Time.get_unix_time_from_datetime_dict(
			{"year": int(parts[0].substr(5)), "month": month, "day": int(parts[0].substr(0, 2))})
	at += int(clock[0]) * 3600 + int(clock[1]) * 60 + int(roundf(seconds))  # an hour of 24 is the next day
	var date := Time.get_datetime_dict_from_unix_time(at)
	return "%02d %s %d  %02d:%02d" % [date["day"], MONTHS[date["month"] - 1].capitalize(), date["year"],
			date["hour"], date["minute"]]


func length(metres: float) -> String:
	return "%.2f ft" % (metres / 0.3048) if us else "%.2f m" % metres


func speed(metres_per_second: float) -> String:
	return "%.2f ft/s" % (metres_per_second / 0.3048) if us else "%.2f m/s" % metres_per_second


func flow(cubic_metres: float) -> String:
	return "%.0f cfs" % (cubic_metres / pow(0.3048, 3.0)) if us else "%.2f m³/s" % cubic_metres
