// Results textures: width = sections, height = output times.
uniform sampler2D results_a : filter_nearest, repeat_disable; // stage, flow, velocity, phi
uniform sampler2D results_b : filter_nearest, repeat_disable; // wet left, wet right, froude, width
uniform float frame; // fractional output time index

vec4 fetch_section(sampler2D table, int section) {
	int rows = textureSize(table, 0).y;
	int t0 = int(frame);
	int t1 = min(t0 + 1, rows - 1);
	return mix(texelFetch(table, ivec2(section, t0), 0), texelFetch(table, ivec2(section, t1), 0), fract(frame));
}

vec4 blend_sections(sampler2D table, vec4 sections, vec4 weights) {
	vec4 total = vec4(0.0);
	for (int i = 0; i < 4; i++) {
		if (weights[i] > 0.0) {
			total += weights[i] * fetch_section(table, int(sections[i] + 0.5));
		}
	}
	return total;
}
