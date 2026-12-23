// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
//
// The face of water where the land is cut across a river: it shows how deep the water is there.
shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, unshaded;

#include "res://shaders/results.gdshaderinc"
#include "res://shaders/ramp.gdshaderinc"

uniform int color_mode = 0; // as for the water surface
uniform sampler2D results_c : filter_nearest, repeat_disable; // change, valid, other stage
uniform float max_change = 1.0;
uniform float max_depth = 3.0;
uniform float max_velocity = 2.0;
uniform float stage_low = 0.0;
uniform float stage_high = 1.0;
uniform vec3 face_top : source_color = vec3(0.09, 0.27, 0.31);
uniform vec3 face_bottom : source_color = vec3(0.012, 0.075, 0.095);

varying float v_stage;
varying float v_height; // of this point [m]
varying float v_bed;
varying float v_phi;
varying float v_n;
varying vec2 v_change;
varying float v_outside;

// CUSTOM2: offset from the centerline, Manning's n, and 1 for the points that rise to the water level.
void vertex() {
	vec4 a = blend_sections(results_a, CUSTOM0, CUSTOM1);
	vec4 b = blend_sections(results_b, CUSTOM0, CUSTOM1);
	v_stage = a.x;
	v_bed = VERTEX.y;
	v_phi = a.w;
	v_n = CUSTOM2.y;
	v_change = color_mode == 4 ? blend_sections(results_c, CUSTOM0, CUSTOM1).xy : vec2(0.0);
	v_outside = max(b.x - CUSTOM2.x, CUSTOM2.x - b.y);
	if (CUSTOM2.z > 0.5) {
		VERTEX.y = max(a.x, VERTEX.y);
	}
	v_height = VERTEX.y;
}

void fragment() {
	float depth = v_stage - v_bed; // of the whole column here
	if (depth <= 0.001 || v_outside > 0.02) {
		discard;
	}
	float under = max(v_stage - v_height, 0.0);
	if (color_mode == 0) {
		// Clearer near the surface, dark towards the bed, with a pale line at the water's surface.
		vec3 color = mix(face_top, face_bottom, 1.0 - exp(-under * 0.6));
		float line = 1.0 - smoothstep(0.0, max(fwidth(v_height) * 1.5, 0.02), under);
		ALBEDO = mix(color, vec3(0.5, 0.65, 0.7), line);
		ALPHA = mix(0.72, 0.92, 1.0 - exp(-under * 0.6));
	} else {
		float value = depth / max_depth;
		if (color_mode == 2) {
			value = abs(v_phi) * pow(depth, 2.0 / 3.0) / max(v_n, 0.005) / max_velocity;
		} else if (color_mode == 3) {
			value = (v_stage - stage_low) / max(stage_high - stage_low, 0.01);
		}
		vec3 color = ramp(value);
		if (color_mode == 4) {
			color = v_change.y > 0.999 ? change_ramp(v_change.x / max_change) : vec3(0.2);
		}
		ALBEDO = color;
	}
}
