shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/materials.gdshaderinc"
#include "res://shaders/photo.gdshaderinc"
#include "res://shaders/results.gdshaderinc"
#include "res://shaders/cells.gdshaderinc"

uniform float estimate_tint = 0.0; // marks junction patches, which have no survey data
uniform bool map_mode = false; // plain grey under data colours
uniform bool cells = false; // a 2D flow area: the water level comes from cells, not cross-sections

varying vec3 v_local;
varying vec3 v_normal;
varying float v_n;
varying float v_above; // height above the water next to it [m]; large where there is none

void vertex() {
	v_local = VERTEX;
	v_normal = NORMAL;
	v_n = CUSTOM2.y;
	if (cells) {
		v_above = VERTEX.y - cells_level(CUSTOM0, CUSTOM1, VERTEX.y - 1000.0);
	} else {
		vec4 a = blend_sections(results_a, CUSTOM0, CUSTOM1);
		vec4 b = blend_sections(results_b, CUSTOM0, CUSTOM1);
		bool beside = max(b.x - CUSTOM2.x, CUSTOM2.x - b.y) > 0.02;
		v_above = beside ? 1000.0 : VERTEX.y - a.x;
	}
}

void fragment() {
	float steep = smoothstep(0.35, 0.7, 1.0 - abs(v_normal.y));
	// On steep faces a plan-view pattern smears into stripes, so they take it from the side.
	vec2 p = mix(v_local.xz, vec2((v_local.x + v_local.z) * 0.7, v_local.y), step(0.5, steep));
	float weight[5];
	bed_weights(v_n, weight);
	// Steep banks are rock; upright walls, and those of a lined channel, are concrete.
	float built = smoothstep(VERTICAL - 0.03, VERTICAL, 1.0 - abs(v_normal.y));
	float wall = built * (1.0 - weight[CONCRETE]);
	float rock = max(steep * (1.0 - weight[CONCRETE]) - wall, 0.0);
	for (int i = 0; i < LAYERS; i++) {
		weight[i] *= 1.0 - rock - wall;
	}
	weight[ROCK] += rock;
	weight[CONCRETE] += wall;
	vec2 bumps;
	vec3 color = ground_materials(weight, p, dFdx(p), dFdy(p), bumps) * land_tint(v_local.xz);
	// Banks above the lowest water carry the photo, like the ground beside them.
	vec4 aerial = aerial_photo(v_local.xz);
	float shown = aerial.a * (1.0 - rock - wall);
	color = mix(color, aerial.rgb, shown);
	bumps *= 1.0 - shown;
	float wet = 1.0 - smoothstep(0.03, 0.3, v_above); // the bed, and the bank just above the water
	color *= mix(1.0, 0.65, wet);
	if (!map_mode) {
		NORMAL = normalize(NORMAL + (bumps.x * (VIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz
				- bumps.y * (VIEW_MATRIX * vec4(0.0, 0.0, 1.0, 0.0)).xyz) * (1.0 - steep) * 0.6);
	}
	ALBEDO = mix(map_mode ? vec3(0.28) : color, vec3(0.75, 0.35, 0.05), estimate_tint * 0.45);
	ROUGHNESS = map_mode ? 0.95 : mix(0.95, 0.45, wet);
}
