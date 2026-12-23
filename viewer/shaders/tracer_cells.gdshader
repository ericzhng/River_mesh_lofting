shader_type particles;
render_mode keep_data, disable_velocity, disable_force;

// Tracers that drift with the velocity of the 2D cell under them.

#include "res://shaders/results.gdshaderinc"
#include "res://shaders/cells.gdshaderinc"

uniform sampler2D cells_centre : filter_nearest, repeat_disable; // x, lowest ground, z, size
uniform sampler2D lookup : filter_nearest, repeat_disable; // cell index, -1 outside
uniform vec2 lookup_origin;
uniform float lookup_step;
uniform int cell_count;
uniform float step_seconds; // model seconds to move this frame
uniform bool still = false; // arrows on a square lattice, not drifting tracers
uniform float spacing = 5.0; // between arrows [m]
uniform int columns = 1; // of the lattice

float rand(inout uint seed) {
	seed = seed * 747796405u + 2891336453u;
	uint w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
	return float(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}

int cell_at(vec2 p) {
	ivec2 at = ivec2(floor((p - lookup_origin) / lookup_step));
	ivec2 size = textureSize(lookup, 0);
	if (any(lessThan(at, ivec2(0))) || any(greaterThanEqual(at, size))) {
		return -1;
	}
	return int(floor(texelFetch(lookup, at, 0).r + 0.5));
}

// A place in a wet cell if a few tries find one. CUSTOM: unused, unused, age, lifetime.
vec2 spawn(inout vec4 custom, inout uint seed, bool stagger) {
	int cell = 0;
	for (int i = 0; i < 6; i++) {
		cell = min(int(rand(seed) * float(cell_count)), cell_count - 1);
		if (cell_values(cell).w > 0.02) {
			break;
		}
	}
	int width = textureSize(cells_centre, 0).x;
	vec4 centre = texelFetch(cells_centre, ivec2(cell % width, cell / width), 0);
	custom.w = 6.0 + 8.0 * rand(seed);
	custom.z = stagger ? rand(seed) * custom.w : 0.0;
	return centre.xz + (vec2(rand(seed), rand(seed)) - 0.5) * centre.w;
}

void start() {
	uint seed = NUMBER * 2654435761u + RANDOM_SEED;
	vec2 p = spawn(CUSTOM, seed, true);
	TRANSFORM = mat4(1.0);
	TRANSFORM[3].xyz = vec3(p.x, 0.0, p.y);
	COLOR = vec4(0.0);
}

void process() {
	uint seed = NUMBER * 2654435761u + RANDOM_SEED + uint(TIME * 977.0);
	vec2 p = TRANSFORM[3].xz;
	if (still) { // CUSTOM: unused, unused, column, row
		ivec2 at = ivec2(int(NUMBER) % columns, int(NUMBER) / columns);
		p = lookup_origin + (vec2(at) + 0.5) * spacing;
		CUSTOM = vec4(0.0, 0.0, vec2(at));
	}
	int cell = cell_at(p);
	vec4 a = cell < 0 ? vec4(0.0) : cell_values(cell);
	bool wet = a.w > 0.02;
	float fade = wet ? 1.0 : 0.0;
	if (!still) {
		if (wet) {
			p += a.yz * step_seconds;
		}
		CUSTOM.z += wet ? step_seconds : step_seconds * 4.0 + 0.02;
		fade = wet ? sin(3.14159 * clamp(CUSTOM.z / CUSTOM.w, 0.0, 1.0)) : 0.0;
		if (CUSTOM.z > CUSTOM.w) {
			p = spawn(CUSTOM, seed, false);
			fade = 0.0;
		}
	}
	COLOR = vec4(1.0, 1.0, 1.0, fade);
	TRANSFORM[0].xyz = wet ? vec3(a.y, 0.0, a.z) : vec3(0.0); // the velocity, which the streak follows
	TRANSFORM[3].xyz = vec3(p.x, a.x + 0.03, p.y);
}
