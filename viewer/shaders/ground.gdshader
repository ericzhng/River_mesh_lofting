shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/materials.gdshaderinc"

uniform bool map_mode = false; // plain grey under data colours

varying vec3 v_local;
varying vec3 v_normal;

void vertex() {
	v_local = VERTEX;
	v_normal = NORMAL;
}

void fragment() {
	float steep = smoothstep(0.12, 0.35, 1.0 - abs(v_normal.y)); // bare slopes
	// On steep faces a plan-view pattern smears into stripes, so they take it from the side.
	vec2 p = mix(v_local.xz, vec2((v_local.x + v_local.z) * 0.7, v_local.y), step(0.3, steep));
	float patches = value_noise(v_local.xz * 0.012) * 0.7 + value_noise(v_local.xz * 0.05) * 0.3;
	float weight[5];
	float built = smoothstep(VERTICAL - 0.03, VERTICAL, 1.0 - abs(v_normal.y));
	float bare = 0.45 * smoothstep(0.55, 0.8, patches);
	weight[GRASS] = (1.0 - bare) * (1.0 - steep);
	weight[MUD] = bare * (1.0 - steep);
	weight[GRAVEL] = 0.0;
	weight[ROCK] = steep * (1.0 - built);
	weight[CONCRETE] = steep * built;
	vec2 bumps;
	vec3 color = ground_materials(weight, p, dFdx(p), dFdy(p), bumps);
	// Fields differ: some drier and paler than others.
	float dry = smoothstep(0.35, 0.7, value_noise(v_local.xz * 0.009 + 5.0));
	color *= mix(vec3(1.0), vec3(1.3, 1.22, 1.3), dry * (1.0 - steep)) * mix(0.85, 1.12, patches);
	if (!map_mode) {
		NORMAL = normalize(NORMAL + (bumps.x * (VIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz
				- bumps.y * (VIEW_MATRIX * vec4(0.0, 0.0, 1.0, 0.0)).xyz) * (1.0 - steep) * 0.6);
	}
	ALBEDO = map_mode ? vec3(0.28) : color;
	ROUGHNESS = 1.0;
}
