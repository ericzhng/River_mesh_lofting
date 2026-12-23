shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"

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
	// On steep faces a plan-view pattern smears into stripes, so band them by height instead.
	vec2 p = mix(v_local.xz, vec2((v_local.x + v_local.z) * 0.15, v_local.y * 2.0), step(0.5, steep));
	float grain = value_noise(p * 1.9) * 0.6 + value_noise(p * 0.23) * 0.4;
	vec3 gravel = mix(vec3(0.20, 0.17, 0.12), vec3(0.40, 0.34, 0.25), grain);
	vec3 grass = mix(vec3(0.07, 0.13, 0.03), vec3(0.19, 0.24, 0.07), grain);
	vec3 rock = mix(vec3(0.24, 0.19, 0.13), vec3(0.46, 0.38, 0.27), grain);
	vec3 color = mix(gravel, grass, smoothstep(0.038, 0.055, v_n));
	color = mix(color, rock, steep);
	ALBEDO = mix(map_mode ? vec3(0.28) : color, vec3(0.75, 0.35, 0.05), estimate_tint * 0.45);
	ROUGHNESS = 0.95;
}
