shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled;

#include "res://shaders/results.gdshaderinc"
#include "res://shaders/cells.gdshaderinc"
#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/ramp.gdshaderinc"

uniform int color_mode = 0; // 0 realistic, 1 depth, 2 velocity, 3 water surface, 4 change from a second plan
uniform sampler2D results_c : filter_nearest, repeat_disable; // change, valid, other stage
uniform float max_change = 1.0;
uniform bool cells = false; // a 2D flow area: values come from cells, not cross-sections
uniform sampler2D heights : filter_linear, repeat_disable; // ground under areas that lie on a terrain
uniform vec4 heights_map; // its north-west corner x, z and its size in x, z
uniform float heights_low;
uniform float heights_span;
uniform float flow_time;
uniform float max_depth = 3.0;
uniform float max_velocity = 2.0;
uniform float stage_low = 0.0;
uniform float stage_high = 1.0;
uniform sampler2D screen : hint_screen_texture, filter_linear, repeat_disable;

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
			vec4 a = fetch_cell(cells_a, cell);
			if (a.w > FILM) { // dry neighbours would drag the level onto their ground
				total += CUSTOM1[i] * a;
				if (color_mode == 4) {
					change += CUSTOM1[i] * vec3(fetch_cell(cells_c, cell).xy, 0.0);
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
		v_dry = fetch_cell(cells_a, int(CUSTOM2.x + 0.5)).w > FILM ? 0.0 : 1.0;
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
}

// Everything that moves repeats in a whole fraction of the hour at which flow_time wraps.
const float PERIOD = 3.0; // [s] advection
const float SWIRL = 30.0; // [s] drift of the fine ripples

// Ripple height advected with the flow; two phases hide the reset.
float ripples(vec2 p, vec2 velocity) {
	vec2 swirl = 1.2 * vec2(cos(flow_time * TAU / SWIRL), sin(flow_time * TAU / SWIRL));
	float sum = 0.0;
	for (int i = 0; i < 2; i++) {
		float phase = fract(flow_time / PERIOD + 0.5 * float(i));
		vec2 q = p - velocity * phase * PERIOD + vec2(float(i) * 17.3);
		float h = value_noise(q * 0.9) + 0.5 * value_noise(q * 2.3 + swirl);
		sum += h * (1.0 - abs(2.0 * phase - 1.0));
	}
	return sum;
}

// Foam texture, advected the same way; the division keeps its contrast while the two phases cross-fade.
float foam_pattern(vec2 p, vec2 velocity) {
	float sum = 0.0;
	float square = 0.0;
	for (int i = 0; i < 2; i++) {
		float phase = fract(flow_time / PERIOD + 0.5 * float(i));
		float weight = 1.0 - abs(2.0 * phase - 1.0);
		sum += (value_noise((p - velocity * phase * PERIOD) * 1.7 + vec2(float(i) * 31.1)) - 0.5) * weight;
		square += weight * weight;
	}
	return 0.5 + sum / sqrt(square);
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

	float e = 0.15;
	float h = ripples(v_world.xz, velocity);
	vec2 slope = vec2(ripples(v_world.xz + vec2(e, 0.0), velocity) - h,
			ripples(v_world.xz + vec2(0.0, e), velocity) - h) / e;
	float fade = 1.0 / (1.0 + length(VERTEX) / 250.0); // no aliasing far away
	float strength = (0.015 + 0.04 * clamp(speed, 0.0, 2.0)) * fade * smoothstep(0.0, 0.2, depth);
	vec3 normal = normalize(vec3(-slope.x * strength, 1.0, -slope.y * strength));
	NORMAL = normalize((VIEW_MATRIX * vec4(normal, 0.0)).xyz);

	if (color_mode == 0) {
		vec3 transmit = exp(-depth * vec3(0.85, 0.42, 0.34));
		vec2 offset = slope * strength * 0.25 * clamp(depth, 0.0, 1.0);
		vec3 behind = textureLod(screen, SCREEN_UV + offset, 0.0).rgb;
		vec3 deep = vec3(0.008, 0.055, 0.065);
		float foam = smoothstep(0.75, 1.3, froude) * smoothstep(0.55, 0.8, foam_pattern(v_world.xz, velocity));
		ALBEDO = mix(deep * (1.0 - transmit), vec3(0.8), foam);
		EMISSION = behind * transmit * (1.0 - foam);
		ROUGHNESS = mix(0.06, 0.5, foam);
		SPECULAR = 0.5;
		METALLIC = 0.0;
		ALPHA = smoothstep(0.0, 0.06, depth);
	} else {
		float value = depth / max_depth;
		if (color_mode == 2) {
			value = speed / max_velocity;
		} else if (color_mode == 3) {
			value = (v_stage - stage_low) / max(stage_high - stage_low, 0.01);
		}
		vec3 color = ramp(value);
		if (color_mode == 4) {
			color = v_change.y > 0.999 ? change_ramp(v_change.x / max_change) : vec3(0.2);
		}
		// Opaque and unshaded, so that the screen shows the very colour of the legend.
		ALBEDO = vec3(0.0);
		EMISSION = color;
		ROUGHNESS = 1.0;
		SPECULAR = 0.0;
		ALPHA = smoothstep(0.0, 0.03, depth);
	}
}
