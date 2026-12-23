// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
shader_type spatial;
render_mode unshaded, depth_draw_never, cull_disabled, skip_vertex_transform, shadows_disabled;

// A flow arrow: the particle's x axis is its velocity [m/s], its CUSTOM.zw its place in the lattice.
// Arrows keep APART pixels or more from each other by leaving out every other one, and again. All those
// about as far as what the camera looks at thin out together, so that no edge shows across the picture.

uniform float spacing = 5.0; // between neighbours of the lattice [m]
uniform float fastest = 2.0; // the longest arrows [m/s]
uniform float view_distance = 100.0; // to what the camera looks at [m]
uniform float pixel_scale = 1.0; // pixels of a saved picture for each pixel on the screen
varying float half_length; // [pixels]

const float APART = 26.0; // [pixels], at 1.5 times the view distance
const float HALF_WIDTH = 6.0; // [pixels]

void vertex() {
	vec3 centre = (MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
	vec3 flow = (MODELVIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz;
	float speed = length(flow);
	float per_metre = pixel_scale * abs(2.0 / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y)); // of depth, one pixel
	bool flat_view = PROJECTION_MATRIX[3][3] != 0.0; // the map view, without perspective
	float pixel = per_metre * (flat_view ? 1.0 : max(-centre.z, 0.1));
	float thinning = per_metre * (flat_view ? 1.0 : max(-centre.z, 1.5 * view_distance));
	int every = 1 << int(clamp(ceil(log2(APART * thinning / spacing)), 0.0, 16.0));
	bool kept = int(INSTANCE_CUSTOM.z + 0.5) % every == 0 && int(INSTANCE_CUSTOM.w + 0.5) % every == 0;
	half_length = 7.0 + 11.0 * clamp(speed / fastest, 0.0, 1.0);
	// Point with the flow along the water, and turn the flat of the arrow to the viewer.
	vec3 along = speed > 1e-4 ? flow / speed : vec3(1.0, 0.0, 0.0);
	vec3 side = cross(along, flat_view ? vec3(0.0, 0.0, -1.0) : normalize(centre));
	side = length(side) > 1e-4 ? normalize(side) : vec3(0.0, 1.0, 0.0);
	float shown = kept && COLOR.a > 0.5 && speed > 0.01 ? 1.0 : 0.0;
	VERTEX = centre + (along * VERTEX.x * 2.0 * half_length + side * VERTEX.y * 2.0 * HALF_WIDTH) * pixel * shown;
}

void fragment() {
	// Distances in pixels inside the quad: x along the arrow from its tail, y from its middle line.
	float x = UV.x * 2.0 * half_length;
	float y = abs(UV.y - 0.5) * 2.0 * HALF_WIDTH;
	float head = 8.0;
	float tip = 2.0 * half_length;
	float shaft = max(y - 1.6, max(1.0 - x, x - (tip - head)));
	float point = max(y - (tip - 1.0 - x) * 0.65, (tip - head) - x);
	float inside = min(shaft, point); // below zero on the arrow
	// White with a dark rim, to show on light and dark colours alike.
	float soft = 0.5 / max(pixel_scale, 1.0); // half a pixel of the picture
	ALBEDO = mix(vec3(1.0), vec3(0.02), smoothstep(-soft, soft, inside));
	ALPHA = 1.0 - smoothstep(1.5 - soft, 1.5 + soft, inside);
}
