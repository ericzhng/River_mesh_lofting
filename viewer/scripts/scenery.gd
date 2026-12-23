class_name Scenery
extends Node3D
## Sky, sun and haze around the model, and the quality level of the picture.
## Author: Hui Zhang <buaa.zhanghui@gmail.com>
## Date: 2026-12-23
## Copyright: (c) 2026 Hui Zhang. All rights reserved.

enum Quality { LOW, MEDIUM, HIGH }

const NAMES: Array[String] = ["low", "medium", "high"]
const SETTINGS := "user://settings.cfg"
const SCALE: Array[float] = [0.67, 1.0, 1.0]  # 3D resolution, per quality level
const MSAA: Array[Viewport.MSAA] = [Viewport.MSAA_2X, Viewport.MSAA_4X, Viewport.MSAA_4X]
const SHADOW_SIZE: Array[int] = [2048, 4096, 8192]
const REFLECTIONS: Array[int] = [0, 24, 48]  # steps the water searches the picture for what it mirrors
const PAPER := Color(0.92, 0.92, 0.9)  # around the model in the map view

var quality := Quality.MEDIUM
var sun_heading := 145.0  # compass direction of the sun [deg]
var sun_height := 42.0  # above the horizon [deg]
var water := 1  # from clear to muddy: an index into WaterLook.NAMES
var rays := false  # ray-traced reflections, where the card can trace rays

var _environment := Environment.new()
var _world := WorldEnvironment.new()
var _sun := DirectionalLight3D.new()
var _reach := 2000.0  # farthest shadow the model needs [m]
var _map := false  # the water shows data colours
var _plan := false  # the camera looks straight down, for a map


func _init() -> void:
	var sky := Sky.new()
	var sky_material := ShaderMaterial.new()
	sky_material.shader = preload("res://shaders/sky.gdshader")
	sky.sky_material = sky_material
	_environment.background_mode = Environment.BG_SKY
	_environment.sky = sky
	# Mostly a neutral fill: sky light alone turns shaded walls blue, which reads as water.
	_environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	_environment.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	_environment.background_color = PAPER
	_environment.ambient_light_sky_contribution = 0.25
	_environment.ambient_light_color = Color(0.75, 0.73, 0.69)
	_environment.ambient_light_energy = 0.8
	_environment.tonemap_agx_contrast = 1.35
	_environment.adjustment_saturation = 1.15  # AgX alone greys the grass and the water
	# Small and gentle: a wider or stronger one darkens flat ground seen at a low angle.
	_environment.ssao_radius = 1.2
	_environment.ssao_intensity = 1.2
	_environment.ssao_horizon = 0.25
	_environment.fog_light_color = Color(0.70, 0.77, 0.84)
	_environment.fog_aerial_perspective = 0.3
	_environment.fog_sky_affect = 0.0
	_world.environment = _environment
	add_child(_world)
	_sun.light_color = Color(1.0, 0.95, 0.87)
	_sun.light_energy = 1.4
	_sun.shadow_enabled = true
	_sun.directional_shadow_blend_splits = true
	add_child(_sun)
	turn_sun(0.0, 0.0)


## Run this effect on every view of the scene, or none.
func set_effect(effect: CompositorEffect) -> void:
	var compositor: Compositor = null
	if effect != null:
		compositor = Compositor.new()
		compositor.compositor_effects = [effect]
	_world.compositor = compositor


## Tell the ray tracer where the sun stands and how bright it is.
func light_rays(rays: RayReflections) -> void:
	rays.update(_sun, _environment)


## The level for this computer's graphics card: low for integrated graphics, high for ray tracing cards.
static func for_this_computer() -> Quality:
	if RenderingServer.get_video_adapter_type() != RenderingDevice.DEVICE_TYPE_DISCRETE_GPU:
		return Quality.LOW
	var device := RenderingServer.get_rendering_device()
	if device != null and device.has_feature(RenderingDevice.SUPPORTS_RAYTRACING_PIPELINE):
		return Quality.HIGH
	return Quality.MEDIUM


## The quality, sun, water and reflections chosen last time.
func load_settings() -> void:
	var file := ConfigFile.new()
	if file.load(SETTINGS) != OK:
		return
	quality = clampi(file.get_value("view", "quality", quality), 0, Quality.HIGH) as Quality
	sun_heading = file.get_value("view", "sun_heading", sun_heading)
	sun_height = file.get_value("view", "sun_height", sun_height)
	water = clampi(file.get_value("view", "water", water), 0, WaterLook.NAMES.size() - 1)
	rays = bool(file.get_value("view", "rays", rays))
	turn_sun(0.0, 0.0)


func save_settings() -> void:
	var file := ConfigFile.new()
	file.load(SETTINGS)  # keeps what others stored there
	file.set_value("view", "quality", quality)
	file.set_value("view", "sun_heading", sun_heading)
	file.set_value("view", "sun_height", sun_height)
	file.set_value("view", "water", water)
	file.set_value("view", "rays", rays)
	if file.save(SETTINGS) != OK:
		push_warning("Cannot save %s" % SETTINGS)


## Set up a viewport for the current quality level.
func apply(viewport: Viewport) -> void:
	viewport.scaling_3d_mode = (Viewport.SCALING_3D_MODE_FSR if SCALE[quality] < 1.0
			else Viewport.SCALING_3D_MODE_BILINEAR)
	viewport.scaling_3d_scale = SCALE[quality]
	viewport.msaa_3d = MSAA[quality]
	RenderingServer.directional_shadow_atlas_set_size(SHADOW_SIZE[quality], true)
	_sun.shadow_contact_shadows_allow = quality == Quality.HIGH
	var half := quality != Quality.HIGH
	RenderingServer.environment_set_ssao_quality(
			RenderingServer.ENV_SSAO_QUALITY_MEDIUM if half else RenderingServer.ENV_SSAO_QUALITY_HIGH,
			half, 0.5, 2, 200.0, 800.0)
	_apply_map()


## Data colours must show exactly as in the legend: no tone curve, haze or corner shading.
func set_map(on: bool) -> void:
	_map = on
	_apply_map()


## The map view has a plain background and no haze.
func set_plan(on: bool) -> void:
	if on != _plan:
		_plan = on
		_apply_map()


func _apply_map() -> void:
	_environment.background_mode = Environment.BG_COLOR if _plan else Environment.BG_SKY
	_environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR if _map else Environment.TONE_MAPPER_AGX
	_environment.tonemap_exposure = 1.0 if _map else 1.45
	_environment.adjustment_enabled = not _map
	_environment.fog_enabled = not _map and not _plan
	_environment.ssao_enabled = quality != Quality.LOW and not _map


## Haze and shadow range for a model of this size.
func fit(bounds: AABB) -> void:
	var across := bounds.size.length()
	_reach = clampf(across * 1.5, 200.0, 6000.0)
	_environment.fog_density = clampf(0.1 / across, 0.000012, 0.00006)


## Shadows reach only as far as the view needs, so that they are sharp close up.
func focus(distance: float) -> void:
	var wanted := clampf(distance * 2.5, 150.0, _reach)
	var stepped := pow(1.25, ceilf(log(wanted) / log(1.25)))  # in steps, or the edges would crawl
	if not is_equal_approx(stepped, _sun.directional_shadow_max_distance):
		_sun.directional_shadow_max_distance = stepped


## Move the sun by these many degrees.
func turn_sun(heading: float, height: float) -> void:
	sun_heading = fposmod(sun_heading + heading, 360.0)
	sun_height = clampf(sun_height + height, 8.0, 85.0)
	_sun.rotation_degrees = Vector3(-sun_height, 180.0 - sun_heading, 0.0)
