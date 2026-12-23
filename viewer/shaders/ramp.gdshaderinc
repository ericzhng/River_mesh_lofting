// Colour bands of the data views: viewer/scripts/colormap.gd chooses them, and the legend draws the same.

uniform vec3 band_colour[12];
uniform float band_edge[12]; // lower edge of each band, in the units of the value shaded
uniform int band_count = 1;

// Linear light that is shown as this screen colour.
vec3 screen_colour(vec3 c) {
	return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

// The colour of a value's band; below the lowest edge and above the highest, that of the nearest band.
vec3 ramp(float value) {
	int k = 0;
	for (int i = 1; i < band_count; i++) {
		if (value >= band_edge[i]) {
			k = i;
		}
	}
	return screen_colour(band_colour[k]);
}
