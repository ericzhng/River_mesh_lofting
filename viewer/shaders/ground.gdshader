shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"

uniform bool map_mode = false; // plain grey under data colours

varying vec3 v_local;
varying vec3 v_normal;

void vertex() {
	v_local = VERTEX;
	v_normal = NORMAL;
}

void fragment() {
	float grain = value_noise(v_local.xz * 0.11) * 0.6 + value_noise(v_local.xz * 0.9) * 0.4;
	float patches = value_noise(v_local.xz * 0.012);
	vec3 grass = mix(vec3(0.17, 0.23, 0.09), vec3(0.34, 0.35, 0.17), grain);
	vec3 meadow = mix(vec3(0.24, 0.27, 0.11), vec3(0.42, 0.37, 0.20), grain);
	vec3 rock = mix(vec3(0.24, 0.19, 0.13), vec3(0.45, 0.39, 0.29), grain);
	vec3 color = mix(grass, meadow, smoothstep(0.45, 0.7, patches));
	color = mix(color, rock, smoothstep(0.12, 0.35, 1.0 - abs(v_normal.y))); // bare slopes
	ALBEDO = map_mode ? vec3(0.28) : color;
	ROUGHNESS = 1.0;
}
