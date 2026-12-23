// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
//
// What water mirrors of the scene, found in the picture itself: banks, bridges and gates that are on the
// screen. What is not there stays the sky.

// The view position of what the picture shows at `uv`.
vec3 view_position(sampler2D depth_map, vec2 uv, mat4 inverse_projection) {
	vec4 at = inverse_projection * vec4(uv * 2.0 - 1.0, textureLod(depth_map, uv, 0.0).r, 1.0);
	return at.xyz / at.w;
}

vec2 screen_uv(vec3 at, mat4 projection) {
	vec4 clip = projection * vec4(at, 1.0);
	return clip.w > 0.0 ? clip.xy / clip.w * 0.5 + 0.5 : vec2(-1.0);
}

// Follows the ray from `from` along `direction` (view space) until it passes behind something in the
// picture. Returns that place's colour and, in alpha, how far to trust it; 0 when the ray meets nothing.
vec4 scene_reflection(sampler2D screen_map, sampler2D depth_map, vec3 from, vec3 direction, mat4 projection,
		mat4 inverse_projection, int steps) {
	float stride = 0.1 + 0.012 * length(from); // longer far away, where a pixel is wider
	float growth = steps > 32 ? 1.1 : 1.22;
	float gone = 0.0;
	bool was_in_front = true;
	for (int i = 0; i < steps; i++) {
		float next = gone + stride;
		vec3 at = from + direction * next;
		vec2 uv = screen_uv(at, projection);
		if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
			break;
		}
		bool in_front = view_position(depth_map, uv, inverse_projection).z <= at.z;
		if (was_in_front && !in_front) {
			// Halve the stride a few times to find where the ray goes behind.
			float low = gone;
			float high = next;
			for (int k = 0; k < 6; k++) {
				float middle = 0.5 * (low + high);
				vec3 p = from + direction * middle;
				if (view_position(depth_map, screen_uv(p, projection), inverse_projection).z > p.z) {
					high = middle;
				} else {
					low = middle;
				}
			}
			vec3 p = from + direction * high;
			uv = screen_uv(p, projection);
			// Close behind what is there, the ray has met it; far behind, it has only passed something by.
			if (view_position(depth_map, uv, inverse_projection).z - p.z < 0.3 + 0.01 * length(p)) {
				vec2 edge = min(uv, 1.0 - uv);
				float trust = smoothstep(0.0, 0.08, min(edge.x, edge.y))
						* (1.0 - smoothstep(0.75, 1.0, float(i) / float(steps)));
				return vec4(textureLod(screen_map, uv, 0.0).rgb, trust);
			}
		}
		was_in_front = in_front;
		gone = next;
		stride *= growth;
	}
	return vec4(0.0);
}
