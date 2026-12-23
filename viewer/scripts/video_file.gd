# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name VideoFile
extends RefCounted
## Writes a video frame by frame. MP4 goes through ffmpeg, which must be on the PATH; AVI (motion JPEG, at
## most 4 GB) is written here and needs nothing.

const AVI_LIMIT := 4_000_000_000  # [bytes]
const MOVI := 220  # where the list of frames is named in the AVI file

var frames := 0

var _size := Vector2i.ZERO
var _fps := 30
var _pipe: FileAccess  # to ffmpeg
var _complaints: FileAccess  # from ffmpeg
var _ffmpeg := -1  # its process
var _file: FileAccess  # the AVI file
var _chunks: Array[Vector2i] = []  # offset and length of each frame in it


static func has_ffmpeg() -> bool:
	return OS.execute("ffmpeg", ["-version"]) == 0


## Start a video of frames of this size. Returns what went wrong, or nothing.
func open(path: String, size: Vector2i, fps: int) -> String:
	_size = size
	_fps = fps
	frames = 0
	_chunks.clear()
	if path.get_extension().to_lower() == "mp4":
		if not has_ffmpeg():
			return "MP4 needs ffmpeg on the PATH; save as .avi instead."
		var started := OS.execute_with_pipe("ffmpeg", [
				"-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % [size.x, size.y],
				"-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
				"-pix_fmt", "yuv420p", "-movflags", "+faststart", path])
		if started.is_empty():
			return "ffmpeg did not start."
		_pipe = started["stdio"]
		_complaints = started["stderr"]
		_ffmpeg = started["pid"]
		return ""
	_file = FileAccess.open(path, FileAccess.WRITE)
	if _file == null:
		return "Cannot write %s" % path
	_header()
	return ""


## Add one frame, of the size given to open().
func add(image: Image) -> String:
	if image.get_size() != _size:
		return "A frame of %s in a video of %s" % [image.get_size(), _size]
	image.convert(Image.FORMAT_RGB8)
	if _pipe != null:
		if not _pipe.store_buffer(image.get_data()):
			return "ffmpeg stopped: %s" % _said()
	else:
		var picture := image.save_jpg_to_buffer(0.92)
		if _file.get_position() + picture.size() + 16 * (frames + 1) > AVI_LIMIT:
			return "An AVI file holds 4 GB; the video is cut there. Save as .mp4, or smaller."
		_chunks.append(Vector2i(_file.get_position() - MOVI, picture.size()))
		_tag("00dc")
		_file.store_32(picture.size())
		if picture.size() % 2 == 1:
			picture.append(0)
		if not _file.store_buffer(picture):
			return "Writing the video failed; is the disk full?"
	frames += 1
	return ""


## Finish the file. Returns what went wrong, or nothing.
func close() -> String:
	if _pipe != null:
		_pipe.close()
		_pipe = null
		while OS.is_process_running(_ffmpeg):
			OS.delay_msec(50)
		return "" if OS.get_process_exit_code(_ffmpeg) == 0 else "ffmpeg failed: %s" % _said()
	if _file == null:
		return ""
	var end := _file.get_position()
	_tag("idx1")
	_file.store_32(16 * _chunks.size())
	var longest := 0
	for chunk in _chunks:
		_tag("00dc")
		_file.store_32(0x10)  # every frame stands by itself
		_file.store_32(chunk.x)
		_file.store_32(chunk.y)
		longest = maxi(longest, chunk.y)
	var total := _file.get_position()
	# Now that the sizes are known, fill them in.
	for at: Array in [[4, total - 8], [36, longest * _fps], [48, frames], [60, longest], [140, frames],
			[144, longest], [MOVI - 4, end - MOVI]]:
		_file.seek(at[0])
		_file.store_32(at[1])
	var failed := _file.get_error() != OK
	_file.close()
	_file = null
	return "Writing the video failed; is the disk full?" if failed else ""


func _said() -> String:
	return _complaints.get_buffer(2000).get_string_from_utf8().strip_edges()


func _tag(name_: String) -> void:
	_file.store_buffer(name_.to_ascii_buffer())


func _words(values: Array) -> void:
	for value: int in values:
		_file.store_32(value)


## The headers of an AVI file with one stream of pictures; sizes and counts are filled in by close().
func _header() -> void:
	_tag("RIFF")
	_words([0])
	_tag("AVI ")
	_tag("LIST")
	_words([192])
	_tag("hdrl")
	_tag("avih")
	_words([56, 1_000_000 / _fps, 0, 0, 0x10, 0, 0, 1, 0, _size.x, _size.y, 0, 0, 0, 0])
	_tag("LIST")
	_words([116])
	_tag("strl")
	_tag("strh")
	_words([56])
	_tag("vids")
	_tag("MJPG")
	_words([0, 0, 0, 1, _fps, 0, 0, 0, -1, 0, 0, _size.x | (_size.y << 16)])
	_tag("strf")
	_words([40, 40, _size.x, _size.y, 1 | (24 << 16)])
	_tag("MJPG")
	_words([_size.x * _size.y * 3, 0, 0, 0, 0])
	_tag("LIST")
	_words([0])
	_tag("movi")
