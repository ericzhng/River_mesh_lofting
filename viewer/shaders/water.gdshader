shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled;

#include "res://shaders/results.gdshaderinc"
#include "res://shaders/cells.gdshaderinc"
#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/ramp.gdshaderinc"
#include "res://shaders/reflections.gdshaderinc"

uniform int color_mode = 0; // 0 realistic, 1 depth, 2 velocity, 3 water surface, 4 change from a second plan
uniform sampler2D results_c : filter_nearest, repeat_disable; // change, valid, other stage
uniform bool cells = false; // a 2D flow area: values come from cells, not cross-sections
uniform sampler2D heights : filter_linear, repeat_disable; // ground under areas that lie on a terrain
uniform vec4 heights_map; // its north-west corner x, z and its size in x, z
uniform float heights_low;
uniform float heights_span;
uniform float flow_time;
uniform sampler2D screen : hint_screen_texture, filter_linear, repeat_disable;
uniform sampler2D depth_map : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D ripple_map : filter_linear_mipmap_anisotropic, repeat_enable; // slope x, y, foam
uniform vec3 absorption = vec3(0.85, 0.42, 0.34); // what a metre of water takes of each colour
uniform vec3 body_colour : source_color = vec3(0.008, 0.055, 0.065); // of deep water
uniform int reflect_steps = 0; // to find banks and structures in the water; 0 mirrors the sky alone
uniform sampler2D rays : filter_linear, repeat_disable, hint_default_black; // ray-traced mirror image
uniform bool rays_on = false; // mirror that instead
uniform bool depth_only = false; // the second pass, which only lays down the surface's depth for the rays
uniform int foam_count = 0; // weirs and gates with foam below them
uniform vec4 foam_line[8]; // the downstream face: x, z of one end and of the other
uniform vec4 foam_shape[8]; // direction of flow x, z, length [m] and strength of the foam

varying float v_depth;
varying float v_stage;
varying float v_phi;
varying float v_n;
varying float v_froude;
varying vec2 v_change; // change in water level, and the share of it that has data
varying float v_outside; // > 0 outside the extent HEC-RAS allows to be wet
varying flat float v_dry; // 1 on the triangles of a dry 2D cell
varying flat float v_draped; // 1 where the depth comes from the height texture
varying vec2 v_flow;
varying vec3 v_world;
varying flat float v_scale; // vertical exaggeration

// For a 2D cell mesh CUSTOM0 and CUSTOM1 name four cells and their weights, CUSTOM2.x a cell of the
// vertex and CUSTOM2.z says whether the ground is the terrain. Every triangle starts at its cell's centre,
// whose flat values the whole triangle takes.
void vertex() {
	if (cells) {
		vec4 total = vec4(0.0);
		vec3 change = vec3(0.0); // change, valid, weight
		float share = 0.0;
		for (int i = 0; i < 4; i++) {
			if (CUSTOM1[i] <= 0.0) {
				continue;
			}
			int cell = int(CUSTOM0[i] + 0.5);
			vec4 a = cell_values(cell);
			if (a.w > FILM) { // dry neighbours would drag the level onto their ground
				total += CUSTOM1[i] * a;
				if (color_mode == 4) {
					change += CUSTOM1[i] * vec3(cell_change(cell).xy, 0.0);
				}
				share += CUSTOM1[i];
			}
		}
		float stage = share > 0.0 ? total.x / share : VERTEX.y;
		v_depth = stage - VERTEX.y;
		v_stage = stage;
		v_flow = share > 0.0 ? total.yz / share : vec2(0.0);
		v_change = share > 0.0 ? change.xy / share : vec2(0.0);
		v_phi = 0.0;
		v_n = CUSTOM2.y;
		v_froude = 0.0;
		// HEC-RAS decides cell by cell what is wet, so water cannot show behind a bank.
		v_dry = cell_values(int(CUSTOM2.x + 0.5)).w > FILM ? 0.0 : 1.0;
		v_draped = CUSTOM2.z;
		v_outside = -1.0;
		VERTEX.y = stage;
	} else {
		vec4 a = blend_sections(results_a, CUSTOM0, CUSTOM1);
		vec4 b = blend_sections(results_b, CUSTOM0, CUSTOM1);
		v_depth = a.x - VERTEX.y; // the mesh stores bed elevation
		v_stage = a.x;
		v_phi = a.w;
		v_n = CUSTOM2.y;
		v_froude = b.z;
		v_change = color_mode == 4 ? blend_sections(results_c, CUSTOM0, CUSTOM1).xy : vec2(0.0);
		v_outside = max(b.x - CUSTOM2.x, CUSTOM2.x - b.y);
		v_dry = 0.0;
		v_draped = 0.0;
		v_flow = CUSTOM2.zw * sign(a.y);
		VERTEX.y = a.x;
	}
	NORMAL = vec3(0.0, 1.0, 0.0);
	v_world = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_scale = MODEL_MATRIX[1][1];
}

// Everything that moves repeats in a whole fraction of the hour at which flow_time wraps.
const float PERIOD = 3.0; // [s] advection
const float SWIRL = 30.0; // [s] drift of the fine ripples
const float WIDE = 7.0; // [m] one repeat of the ripples, and of the fine ones turned against them
const float FINE = 2.3;
const mat2 TURN = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8));

// Slope of the ripples, carried with the flow; two phases hide the reset, and their sum is scaled to
// keep its strength while they cross-fade.
vec2 ripples(vec2 p, vec2 velocity, vec2 dx, vec2 dy) {
	vec2 swirl = 1.2 * vec2(cos(flow_time * TAU / SWIRL), sin(flow_time * TAU / SWIRL));
	vec2 sum = vec2(0.0);
	float square = 0.0;
	for (int i = 0; i < 2; i++) {
		float phase = fract(flow_time / PERIOD + 0.5 * float(i));
		float weight = 1.0 - abs(2.0 * phase - 1.0);
		vec2 q = p - velocity * phase * PERIOD + float(i) * vec2(2.9, 4.3);
		vec2 wide = textureGrad(ripple_map, q / WIDE, dx / WIDE, dy / WIDE).rg * 2.0 - 1.0;
		vec2 fine = textureGrad(ripple_map, TURN * (q + swirl) / FINE, TURN * dx / FINE, TURN * dy / FINE).rg * 2.0 - 1.0;
		sum += weight * (wide + 0.6 * (fine * TURN));
		square += weight * weight;
	}
	return 1.6 * sum / sqrt(square);
}

// Foam texture, carried the same way; 0.5 on average.
float foam_pattern(vec2 p, vec2 velocity, vec2 dx, vec2 dy) {
	float sum = 0.0;
	float square = 0.0;
	for (int i = 0; i < 2; i++) {
		float phase = fract(flow_time / PERIOD + 0.5 * float(i));
		float weight = 1.0 - abs(2.0 * phase - 1.0);
		vec2 q = p - velocity * phase * PERIOD + float(i) * vec2(3.7, 1.9);
		sum += (textureGrad(ripple_map, q / 4.0, dx / 4.0, dy / 4.0).b - 0.45) * weight;
		square += weight * weight;
	}
	return 0.5 + sum / sqrt(square);
}

// How much foam lies at `p` below a weir or gate: most at its face, none after its length.
float foam_below(vec2 p) {
	float most = 0.0;
	for (int i = 0; i < foam_count; i++) {
		vec2 a = foam_line[i].xy;
		vec2 along = foam_line[i].zw - a;
		float s = dot(p - a, along) / max(dot(along, along), 1e-6);
		float down = dot(p - a - along * s, foam_shape[i].xy);
		if (s >= 0.0 && s <= 1.0 && down >= -0.3) {
			most = max(most, foam_shape[i].w * (1.0 - smoothstep(0.2, 1.0, down / max(foam_shape[i].z, 0.1))));
		}
	}
	return most;
}

void fragment() {
	float depth = v_depth;
	if (v_draped > 0.5) {
		vec2 at = (v_world.xz - heights_map.xy) / heights_map.zw;
		depth = v_stage - (heights_low + heights_span * textureLod(heights, at, 0.0).r);
	}
	if (depth <= 0.001 || v_outside > 0.02 || v_dry > 0.5) {
		discard;
	}
	float speed = cells ? length(v_flow) : abs(v_phi) * pow(depth, 2.0 / 3.0) / max(v_n, 0.005);
	float froude = cells ? speed / sqrt(9.81 * max(depth, 0.05)) : v_froude;
	vec2 velocity = cells ? v_flow : normalize(v_flow + vec2(1e-6)) * speed;

	vec2 dx = dFdx(v_world.xz);
	vec2 dy = dFdy(v_world.xz);
	vec2 slope = ripples(v_world.xz, velocity, dx, dy);
	float fade = 1.0 / (1.0 + length(VERTEX) / 600.0); // no glitter far away
	float strength = (0.015 + 0.04 * clamp(speed, 0.0, 2.0)) * fade * smoothstep(0.0, 0.2, depth);
	vec3 normal = normalize(vec3(-slope.x * strength, 1.0, -slope.y * strength));
	NORMAL = normalize((VIEW_MATRIX * vec4(normal, 0.0)).xyz);

	if (color_mode == 0) {
		// Look a little aside, as the ripples bend the light, but never at something in front of the water.
		vec2 uv = SCREEN_UV + slope * strength * 0.25 * clamp(depth, 0.0, 1.0) * fade;
		vec3 seen = view_position(depth_map, uv, INV_PROJECTION_MATRIX);
		if (seen.z > VERTEX.z) {
			uv = SCREEN_UV;
			seen = view_position(depth_map, uv, INV_PROJECTION_MATRIX);
		}
		// The light's way under water: down to what is seen there, along the bent ray.
		float below = clamp((v_world.y - (INV_VIEW_MATRIX * vec4(seen, 1.0)).y) / v_scale, 0.0, depth);
		float cosine = clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0);
		float path = below / sqrt(1.0 - (1.0 - cosine * cosine) / 1.77);
		vec3 transmit = exp(-path * absorption);
		vec3 behind = textureLod(screen, uv, 0.0).rgb;
		float pattern = foam_pattern(v_world.xz, velocity, dx, dy);
		float rough = smoothstep(0.75, 1.3, froude) * smoothstep(0.5, 0.75, pattern);
		float patch = foam_below(v_world.xz);
		float foam = max(rough, patch * smoothstep(0.75 - 0.6 * patch, 1.0 - 0.6 * patch, pattern));
		ALBEDO = mix(body_colour * (1.0 - transmit), vec3(0.8), foam);
		EMISSION = behind * transmit * (1.0 - foam);
		ROUGHNESS = mix(0.06, 0.5, foam);
		SPECULAR = 0.5 * smoothstep(0.0, 0.12, depth); // no hard line of reflection along the shore
		METALLIC = 0.0;
		ALPHA = smoothstep(0.0, 0.06, depth);
		if (rays_on) {
			if (foam < 0.5) {
				// Ripples bend the image less in the shallows, so that a bank meets its own reflection.
				float bend = strength * 0.7 * fade * smoothstep(0.0, 1.0, depth);
				RADIANCE = textureLod(rays, SCREEN_UV + slope * bend, 0.0);
			}
		} else if (reflect_steps > 0 && foam < 0.5) {
			RADIANCE = scene_reflection(screen, depth_map, VERTEX, reflect(-VIEW, NORMAL), PROJECTION_MATRIX,
					INV_PROJECTION_MATRIX, reflect_steps);
		}
	} else {
		float value = depth;
		if (color_mode == 2) {
			value = speed;
		} else if (color_mode == 3) {
			value = v_stage;
		} else if (color_mode == 4) {
			value = v_change.x;
		}
		// Grey where the second plan has no water to compare with.
		vec3 color = color_mode == 4 && v_change.y <= 0.999 ? vec3(0.2) : ramp(value);
		// Opaque and unshaded, so that the screen shows the very colour of the legend.
		ALBEDO = vec3(0.0);
		EMISSION = color;
		ROUGHNESS = 1.0;
		SPECULAR = 0.0;
		ALPHA = smoothstep(0.0, 0.03, depth);
	}
	if (depth_only) {
		ALPHA = 0.0;
	}
}
