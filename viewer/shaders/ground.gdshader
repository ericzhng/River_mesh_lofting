shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"

varying vec3 v_local;

void vertex() {
	v_local = VERTEX;
}

void fragment() {
	float grain = value_noise(v_local.xz * 0.11) * 0.6 + value_noise(v_local.xz * 0.9) * 0.4;
	ALBEDO = mix(vec3(0.17, 0.23, 0.09), vec3(0.34, 0.35, 0.17), grain);
	ROUGHNESS = 1.0;
}
