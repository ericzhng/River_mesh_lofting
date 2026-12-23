# Author: Hui Zhang (buaa.zhanghui@gmail.com)
# Copyright: (c) 2026 Hui Zhang. All rights reserved.
# Date: 2026-12-23
class_name Export
extends Node
## A view of its own, of any size, for pictures and video frames. It shows the same scene as the window,
## through its own camera, with the marks of a Figure on top; the window shows it while it is made.

var viewport := SubViewport.new()
var camera := Camera3D.new()
var figure := Figure.new()


func _init(size: Vector2i, msaa: Viewport.MSAA) -> void:
	var factor := size.y / 1080.0
	viewport.size = size
	viewport.msaa_3d = msaa
	viewport.use_debanding = true
	viewport.oversampling_override = factor  # sharp text at every size
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(viewport)
	viewport.add_child(camera)
	var layer := CanvasLayer.new()
	layer.scale = Vector2(factor, factor)
	viewport.add_child(layer)
	figure.size = Vector2(size) / factor
	layer.add_child(figure)
	var preview := CanvasLayer.new()
	preview.layer = 0  # under the controls
	var shown := TextureRect.new()
	shown.texture = viewport.get_texture()
	shown.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	shown.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	shown.set_anchors_preset(Control.PRESET_FULL_RECT)
	shown.mouse_filter = Control.MOUSE_FILTER_IGNORE
	preview.add_child(shown)
	add_child(preview)


## Look as this camera does.
func follow(source: Camera3D) -> void:
	camera.transform = source.global_transform
	camera.projection = source.projection
	camera.fov = source.fov
	camera.size = source.size
	camera.near = source.near
	camera.far = source.far
	camera.current = true


## Where north points in the picture, seen at `away` metres in front of the camera.
func north(away: float) -> Vector2:
	var at := camera.position - camera.basis.z * away
	var step := camera.unproject_position(at + Vector3(0.0, 0.0, -0.01 * away)) - camera.unproject_position(at)
	return step.normalized() if step.length() > 1e-4 else Vector2.UP


## The picture, after the next frame has been drawn.
func grab() -> Image:
	await RenderingServer.frame_post_draw
	var image := viewport.get_texture().get_image()
	image.convert(Image.FORMAT_RGB8)
	return image
