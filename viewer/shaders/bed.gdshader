shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/materials.gdshaderinc"

uniform float estimate_tint = 0.0; // marks junction patches, which have no survey data
uniform bool map_mode = false; // plain grey under data colours

varying vec3 v_local;
varying vec3 v_normal;
varying float v_n;

void vertex() {
	v_local = VERTEX;
	v_normal = NORMAL;
	v_n = CUSTOM2.y;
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
	vec3 color = ground_materials(weight, p, dFdx(p), dFdy(p), bumps);
	color *= mix(0.85, 1.15, value_noise(v_local.xz * 0.006));
	if (!map_mode) {
		NORMAL = normalize(NORMAL + (bumps.x * (VIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz
				- bumps.y * (VIEW_MATRIX * vec4(0.0, 0.0, 1.0, 0.0)).xyz) * (1.0 - steep) * 0.6);
	}
	ALBEDO = mix(map_mode ? vec3(0.28) : color, vec3(0.75, 0.35, 0.05), estimate_tint * 0.45);
	ROUGHNESS = 0.95;
}
