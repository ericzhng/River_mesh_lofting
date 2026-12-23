// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
//
// An aerial photo laid over the land in the plan of the model. Its mask hides it where water stands at the
// lowest level of the run, because the photo shows water there.

uniform sampler2D photo : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D photo_mask : filter_linear_mipmap, repeat_disable;
uniform vec4 photo_map; // west x, north z, width and depth [m]; no width: there is no photo

// The photo's colour at `xz` (x, z), and in alpha how much of it to show there.
vec4 aerial_photo(vec2 xz) {
	if (photo_map.z <= 0.0) {
		return vec4(0.0);
	}
	vec2 uv = (xz - photo_map.xy) / photo_map.zw;
	vec2 dx = dFdx(xz) / photo_map.zw;
	vec2 dy = dFdy(xz) / photo_map.zw;
	bool inside = all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
	float shown = inside ? textureGrad(photo_mask, uv, dx, dy).r : 0.0;
	return vec4(textureGrad(photo, uv, dx, dy).rgb, shown);
}
