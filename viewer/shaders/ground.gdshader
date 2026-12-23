shader_type spatial;
render_mode cull_disabled;

#include "res://shaders/noise.gdshaderinc"
#include "res://shaders/materials.gdshaderinc"
#include "res://shaders/photo.gdshaderinc"

uniform bool map_mode = false; // plain grey under data colours

varying vec3 v_local;
varying vec3 v_normal;
varying vec2 v_bank; // roughness of the nearest bank, and how much of its look the ground takes

void vertex() {
	v_local = VERTEX;
	v_normal = NORMAL;
	v_bank = CUSTOM0.xy;
}

void fragment() {
	// Bare slopes turn to rock; next to a channel only as steep ones as on its bed do.
	float steep = smoothstep(mix(0.12, 0.35, v_bank.y), mix(0.35, 0.7, v_bank.y), 1.0 - abs(v_normal.y));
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
	// Next to the channel the ground looks like its bank.
	float bank[5];
	bed_weights(v_bank.x, bank);
	for (int i = 0; i < LAYERS; i++) {
		if (i != ROCK) {
			weight[i] = mix(weight[i], bank[i] * (1.0 - steep), v_bank.y);
		}
	}
	vec2 bumps;
	vec3 color = ground_materials(weight, p, dFdx(p), dFdy(p), bumps) * land_tint(v_local.xz);
	// A photo seen from above says nothing about steep faces.
	vec4 aerial = aerial_photo(v_local.xz);
	float shown = aerial.a * (1.0 - steep);
	color = mix(color, aerial.rgb, shown);
	bumps *= 1.0 - shown;
	if (!map_mode) {
		NORMAL = normalize(NORMAL + (bumps.x * (VIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz
				- bumps.y * (VIEW_MATRIX * vec4(0.0, 0.0, 1.0, 0.0)).xyz) * (1.0 - steep) * 0.6);
	}
	ALBEDO = map_mode ? vec3(0.28) : color;
	ROUGHNESS = 1.0;
}
