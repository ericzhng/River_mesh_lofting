shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_disabled, skip_vertex_transform;

// A tracer is a streak along the flow: the particle's x axis is its velocity [m/s].

uniform float size = 0.1; // half width [m]
uniform float pixel_scale = 1.0; // pixels of a saved picture for each pixel on the screen
varying float coverage;

const float TRAIL = 1.2; // [s] a streak is as long as the water moves in this time

void vertex() {
	// Camera-facing quad held between about 1 and 3 pixels wide, so streaks stay visible far off.
	vec3 centre = (MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
	vec3 flow = (MODELVIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz;
	float speed = length(flow);
	bool flat_view = PROJECTION_MATRIX[3][3] != 0.0; // the map view, without perspective
	float depth = flat_view ? 1.0 : max(-centre.z, 0.1);
	float pixel = pixel_scale * abs(2.0 * depth / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y));
	float radius = clamp(size, 1.0 * pixel, 3.0 * pixel);
	float reach = clamp(0.5 * TRAIL * speed, radius, max(radius, 20.0 * pixel));
	coverage = clamp(size / radius, 0.0, 1.0); // fade streaks enlarged only to stay visible
	vec3 along = speed > 1e-4 ? flow / speed : vec3(1.0, 0.0, 0.0);
	vec3 side = cross(along, flat_view ? vec3(0.0, 0.0, -1.0) : normalize(centre));
	side = length(side) > 1e-4 ? normalize(side) : vec3(0.0, 1.0, 0.0);
	VERTEX = centre + along * (VERTEX.x * 2.0 * reach) + side * (VERTEX.y * 2.0 * radius);
}

void fragment() {
	float r = length(UV * 2.0 - 1.0);
	ALBEDO = vec3(0.55, 0.75, 0.85);
	ALPHA = COLOR.a * smoothstep(1.0, 0.2, r) * mix(0.25, 0.6, UV.x) * coverage; // brighter ahead
}
