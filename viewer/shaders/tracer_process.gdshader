shader_type particles;
render_mode keep_data, disable_velocity, disable_force;

#include "res://shaders/results.gdshaderinc"

uniform sampler2D lanes_position : filter_nearest, repeat_disable; // x, bed, z, n
uniform sampler2D lanes_data : filter_nearest, repeat_disable; // section 0, section 1, fraction, offset
uniform sampler2D lane_lengths : filter_nearest, repeat_disable;
uniform float step_seconds; // model seconds to move this frame
uniform bool still = false; // arrows at fixed places along five lanes of each route, not drifting tracers
uniform int across = 16; // lanes across each route
uniform sampler2D repeated : filter_nearest, repeat_disable, hint_default_black; // (sample, route) already drawn
uniform float spacing = 5.0; // between arrows along a lane [m]

float rand(inout uint seed) {
	seed = seed * 747796405u + 2891336453u;
	uint w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
	return float(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}

// CUSTOM: lane, fraction along it, age, lifetime.
void spawn(inout vec4 custom, inout uint seed, bool stagger) {
	int lanes = textureSize(lanes_position, 0).y;
	custom.x = floor(rand(seed) * float(lanes));
	custom.y = rand(seed);
	custom.w = 6.0 + 8.0 * rand(seed);
	custom.z = stagger ? rand(seed) * custom.w : 0.0;
}

void start() {
	uint seed = NUMBER * 2654435761u + RANDOM_SEED;
	spawn(CUSTOM, seed, true);
}

void process() {
	uint seed = NUMBER * 2654435761u + RANDOM_SEED + uint(TIME * 977.0);
	if (still) { // CUSTOM: lane, fraction along it, place along it, 0 for the middle of the channel
		int routes = textureSize(lanes_position, 0).y / across;
		int k = int(NUMBER);
		int which = k % 5;
		int route = (k / 5) % routes;
		int along = k / (5 * routes);
		// The middle of the channel, a quarter of the way in from either side, and the two floodplains.
		int offsets[5] = {across / 2, across / 4, (3 * across) / 4, 1, across - 2};
		int at = route * across + clamp(offsets[which], 0, across - 1);
		float share = (float(along) + 0.5) * spacing / texelFetch(lane_lengths, ivec2(at, 0), 0).r;
		CUSTOM = vec4(float(at), share, float(along), float(min(which, 1)));
	}
	int lane = int(CUSTOM.x + 0.5);
	int samples = textureSize(lanes_position, 0).x;
	float s = CUSTOM.y * float(samples - 1);
	int i = min(int(s), samples - 2);
	vec4 p = mix(texelFetch(lanes_position, ivec2(i, lane), 0),
			texelFetch(lanes_position, ivec2(i + 1, lane), 0), s - float(i));
	vec4 d = texelFetch(lanes_data, ivec2(int(s + 0.5), lane), 0);
	vec4 a = mix(fetch_section(results_a, int(d.x + 0.5)), fetch_section(results_a, int(d.y + 0.5)), d.z);
	vec4 b = mix(fetch_section(results_b, int(d.x + 0.5)), fetch_section(results_b, int(d.y + 0.5)), d.z);
	float depth = a.x - p.y;
	bool wet = depth > 0.05 && d.w >= b.x && d.w <= b.y;
	float speed = wet ? sign(a.y) * abs(a.w) * pow(depth, 2.0 / 3.0) / max(p.w, 0.005) : 0.0;

	float fade = 0.0;
	if (still) {
		bool drawn = texelFetch(repeated, ivec2(int(s + 0.5), lane / across), 0).r > 0.5; // by another route
		fade = wet && CUSTOM.y < 1.0 && !drawn ? 1.0 : 0.0;
	} else {
		CUSTOM.y += speed * step_seconds / texelFetch(lane_lengths, ivec2(lane, 0), 0).r;
		CUSTOM.z += step_seconds;
		if (CUSTOM.z > CUSTOM.w || CUSTOM.y >= 1.0 || CUSTOM.y < 0.0) {
			spawn(CUSTOM, seed, false);
		}
		fade = wet ? sin(3.14159 * clamp(CUSTOM.z / CUSTOM.w, 0.0, 1.0)) : 0.0;
	}
	COLOR = vec4(1.0, 1.0, 1.0, fade);
	TRANSFORM = mat4(1.0);
	vec2 way = texelFetch(lanes_position, ivec2(i + 1, lane), 0).xz - texelFetch(lanes_position, ivec2(i, lane), 0).xz;
	way = normalize(way + vec2(1e-9, 0.0)) * speed;
	TRANSFORM[0].xyz = vec3(way.x, 0.0, way.y); // the velocity, which the streak follows
	TRANSFORM[3].xyz = vec3(p.x, a.x + 0.03, p.z);
	if (!wet && !still) {
		CUSTOM.z += step_seconds * 4.0 + 0.02; // move dry tracers elsewhere soon
	}
}
