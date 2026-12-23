// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
//
// Ground materials from two texture strips (see textures/SOURCES.md), laid out in the plan of the model,
// so that bed and ground continue each other's pattern. Needs noise.gdshaderinc.

uniform sampler2DArray ground_colour : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray ground_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;

const int GRASS = 0;
const int MUD = 1;
const int GRAVEL = 2;
const int ROCK = 3;
const int CONCRETE = 4;
const int LAYERS = 5;

// Metres one repeat of each texture covers, and tints that bring the five to one light.
const float SIZE[5] = { 3.0, 5.0, 3.0, 8.0, 4.0 };
const vec3 TINT[5] = { vec3(1.25, 1.3, 2.2), vec3(0.72, 0.68, 0.7), vec3(1.0, 0.92, 0.8), vec3(2.3, 2.0, 1.7),
		vec3(0.55, 0.54, 0.5) };
const float VERTICAL = 0.93; // 1 - |normal.y| beyond which a face is a built wall, not a natural bank

// Mixes the materials by `weight` at `p` (metres). Each is also laid out seven times larger, which hides
// the repetition far away. `bumps` gets the normal map's x and y.
vec3 ground_materials(float weight[5], vec2 p, vec2 dx, vec2 dy, out vec2 bumps) {
	vec3 color = vec3(0.0);
	float total = 0.0;
	bumps = vec2(0.0);
	for (int i = 0; i < LAYERS; i++) {
		if (weight[i] < 0.01) {
			continue;
		}
		float s = 1.0 / SIZE[i];
		vec3 near = textureGrad(ground_colour, vec3(p * s, float(i)), dx * s, dy * s).rgb;
		vec3 far = textureGrad(ground_colour, vec3(p * s / 7.3 + 0.37, float(i)), dx * s / 7.3, dy * s / 7.3).rgb;
		color += weight[i] * TINT[i] * mix(near, far, 0.5);
		bumps += weight[i] * (textureGrad(ground_normal, vec3(p * s, float(i)), dx * s, dy * s).xy * 2.0 - 1.0);
		total += weight[i];
	}
	bumps /= max(total, 1e-3);
	return color / max(total, 1e-3);
}

// Large-scale differences in colour, such as between fields, the same for bed and ground.
vec3 land_tint(vec2 xz) {
	float patches = value_noise(xz * 0.012) * 0.7 + value_noise(xz * 0.05) * 0.3;
	float dry = smoothstep(0.35, 0.7, value_noise(xz * 0.009 + 5.0));
	return mix(vec3(1.0), vec3(1.3, 1.22, 1.3), dry) * mix(0.85, 1.12, patches);
}

// Weights of the bed of a channel with Manning's n: concrete, mud, gravel, then grass as it gets rougher.
void bed_weights(float n, out float weight[5]) {
	float concrete = 1.0 - smoothstep(0.016, 0.021, n);
	float mud = (1.0 - concrete) * (1.0 - smoothstep(0.026, 0.033, n));
	float grass = smoothstep(0.04, 0.055, n);
	weight[GRASS] = grass;
	weight[MUD] = mud;
	weight[GRAVEL] = max(1.0 - concrete - mud - grass, 0.0);
	weight[ROCK] = 0.0;
	weight[CONCRETE] = concrete;
}
