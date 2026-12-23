// Sky with a sun, a hazy horizon and light clouds; below the horizon a plain neutral backdrop.
// Author: Hui Zhang <buaa.zhanghui@gmail.com>
// Date: 2026-12-23
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
shader_type sky;

#include "res://shaders/noise.gdshaderinc"

uniform vec3 zenith : source_color = vec3(0.24, 0.45, 0.76);
uniform vec3 horizon : source_color = vec3(0.74, 0.81, 0.87);
uniform vec3 backdrop : source_color = vec3(0.52, 0.55, 0.58);
uniform float cloud_cover : hint_range(0.0, 1.0) = 0.45;

const float SUN_RADIUS = 0.0093; // [rad]

float billows(vec2 p) {
	float sum = 0.0;
	float weight = 0.5;
	for (int i = 0; i < 5; i++) {
		sum += weight * value_noise(p);
		p = p * 2.03 + vec2(19.7, 7.1);
		weight *= 0.5;
	}
	return sum;
}

void sky() {
	float up = max(EYEDIR.y, 0.0);
	vec3 color = mix(horizon, zenith, sqrt(up));
	float toward = max(dot(EYEDIR, LIGHT0_DIRECTION), 0.0);
	vec3 sunlight = LIGHT0_COLOR * LIGHT0_ENERGY;
	color += sunlight * (0.05 * pow(toward, 6.0) + 0.12 * pow(toward, 80.0));
	if (EYEDIR.y > 0.0) {
		float cloud = billows(EYEDIR.xz / (EYEDIR.y + 0.12) * 1.4);
		float cover = smoothstep(1.0 - cloud_cover - 0.05, 1.0 - cloud_cover + 0.3, cloud) * smoothstep(0.0, 0.25, up);
		color = mix(color, vec3(0.78, 0.80, 0.83) + 0.2 * sunlight * pow(toward, 4.0), 0.85 * cover);
		if (!AT_CUBEMAP_PASS) { // the sun itself lights the scene as a light, not through reflections of the sky
			float disc = smoothstep(cos(SUN_RADIUS * 1.6), cos(SUN_RADIUS), dot(EYEDIR, LIGHT0_DIRECTION));
			color += sunlight * 12.0 * disc * (1.0 - cover);
		}
	}
	COLOR = mix(color, mix(horizon, backdrop, smoothstep(0.0, 0.35, -EYEDIR.y)), step(EYEDIR.y, 0.0));
}
