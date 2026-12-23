shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_disabled, skip_vertex_transform;

uniform float size = 0.3;
varying float coverage;

void vertex() {
	// Camera-facing quad held between about 1.5 and 4 pixels, so dots stay visible far off and small up close.
	vec3 centre = (MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
	float pixel = 2.0 * max(-centre.z, 0.1) / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y);
	float radius = clamp(size, 1.5 * abs(pixel), 4.0 * abs(pixel));
	coverage = clamp(size / radius, 0.0, 1.0); // fade dots enlarged only to stay visible
	VERTEX = centre + vec3(VERTEX.xy * 2.0 * radius, 0.0);
}

void fragment() {
	float r = length(UV * 2.0 - 1.0);
	ALBEDO = vec3(0.55, 0.75, 0.85);
	ALPHA = COLOR.a * smoothstep(1.0, 0.2, r) * 0.55 * coverage;
}
