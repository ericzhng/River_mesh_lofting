// Blue-cyan-yellow-red ramp; hud.gd draws the legend with the same stops.

// Linear light that is shown as this screen colour.
vec3 screen_colour(vec3 c) {
	return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 ramp(float t) {
	t = clamp(t, 0.0, 1.0) * 4.0;
	vec3 stops[5] = {vec3(0.10, 0.13, 0.55), vec3(0.05, 0.50, 0.80), vec3(0.15, 0.75, 0.35),
			vec3(0.97, 0.85, 0.10), vec3(0.85, 0.12, 0.08)};
	int i = min(int(t), 3);
	return screen_colour(mix(stops[i], stops[i + 1], t - float(i)));
}

// Lower in blue, unchanged in white, higher in red; t runs from -1 to 1.
vec3 change_ramp(float t) {
	vec3 end = t < 0.0 ? vec3(0.08, 0.22, 0.75) : vec3(0.80, 0.08, 0.05);
	return screen_colour(mix(vec3(0.93), end, clamp(abs(t), 0.0, 1.0)));
}
