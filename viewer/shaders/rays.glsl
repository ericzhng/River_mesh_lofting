// Author: Hui Zhang (buaa.zhanghui@gmail.com)
// Copyright: (c) 2026 Hui Zhang. All rights reserved.
// Date: 2026-12-23
//
// Trial: what water mirrors, found by tracing rays (scripts/ray_reflections.gd). For each pixel of a half-size
// picture one ray leaves the water (or whatever lies there; only water reads the result) as from a level
// mirror, and one goes from what it hits towards the sun. Alpha is 0 where the ray reaches the sky.

#[raygen]

#version 460
#extension GL_EXT_ray_tracing : require

struct Hit {
	float t; // along the ray; -1 for the sky
	uint kind; // 0 ground, 1 bed, 2 sides of the block, 3 concrete, 4 steel
	vec3 normal;
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D mirrored;
layout(set = 0, binding = 2) uniform sampler2D depth_map;
layout(set = 0, binding = 3) uniform sampler2D color_map;
layout(set = 0, binding = 4, std140) uniform Params {
	mat4 view_projection; // world to clip
	mat4 inverse_projection; // clip to view
	mat4 view_to_world;
	vec4 camera; // position; w = 1 without perspective
	vec4 forward;
	vec4 sun_towards;
	vec4 sun_light;
	vec4 ambient;
	vec4 photo_map; // west x, north z, width, depth; no width: no photo
} p;
layout(set = 0, binding = 6) uniform sampler2D photo;
layout(set = 0, binding = 7) uniform sampler2D photo_mask;

layout(location = 0) rayPayloadEXT Hit hit;

vec3 linear(vec3 c) {
	return pow(c, vec3(2.2));
}

vec3 place(vec2 ndc, float depth) {
	vec4 at = p.inverse_projection * vec4(ndc, depth, 1.0);
	return (p.view_to_world * vec4(at.xyz / at.w, 1.0)).xyz;
}

// The colour of what was hit: from the picture if it shows that very place, else worked out here.
vec3 colour_of(vec3 at) {
	vec4 clip = p.view_projection * vec4(at, 1.0);
	if (clip.w > 0.0) {
		vec2 ndc = clip.xy / clip.w;
		if (all(lessThan(abs(ndc), vec2(1.0)))) {
			vec2 uv = ndc * 0.5 + 0.5;
			float shown = textureLod(depth_map, uv, 0.0).r;
			if (shown > 0.0 && distance(place(ndc, shown), at) < 0.3 + 0.01 * distance(at, p.camera.xyz)) {
				return textureLod(color_map, uv, 0.0).rgb;
			}
		}
	}
	const vec3 COLOURS[5] = vec3[](vec3(0.40, 0.43, 0.24), vec3(0.35, 0.30, 0.22), vec3(0.40, 0.33, 0.27),
			vec3(0.55, 0.54, 0.50), vec3(0.20, 0.24, 0.27));
	vec3 albedo = linear(COLOURS[hit.kind]);
	if (hit.kind == 0u && p.photo_map.z > 0.0) {
		vec2 uv = (at.xz - p.photo_map.xy) / p.photo_map.zw;
		if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)))) {
			albedo = mix(albedo, textureLod(photo, uv, 1.0).rgb, textureLod(photo_mask, uv, 0.0).r);
		}
	}
	vec3 normal = hit.normal;
	float facing = max(dot(normal, p.sun_towards.xyz), 0.0);
	float lit = 0.0;
	if (facing > 0.0) {
		hit.t = 0.0; // stays so if anything is in the way
		traceRayEXT(scene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT
				| gl_RayFlagsSkipClosestHitShaderEXT, 0xff, 0, 0, 0, at + normal * 0.05, 0.01, p.sun_towards.xyz,
				5000.0, 0);
		lit = hit.t < 0.0 ? 1.0 : 0.0;
	}
	return albedo * (p.sun_light.rgb * facing * lit + p.ambient.rgb);
}

void main() {
	vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
	float depth = textureLod(depth_map, uv, 0.0).r;
	vec4 result = vec4(0.0);
	if (depth > 0.0) {
		vec3 world = place(uv * 2.0 - 1.0, depth);
		vec3 view = p.camera.w > 0.5 ? p.forward.xyz : normalize(world - p.camera.xyz);
		if (view.y < 0.0) {
			vec3 direction = reflect(view, vec3(0.0, 1.0, 0.0));
			vec3 from = world + vec3(0.0, 0.02 + 0.0002 * distance(world, p.camera.xyz), 0.0);
			traceRayEXT(scene, gl_RayFlagsOpaqueEXT, 0xff, 0, 0, 0, from, 0.01, direction, 5000.0, 0);
			if (hit.t >= 0.0) {
				result = vec4(colour_of(from + direction * hit.t), 1.0);
			}
		}
	}
	imageStore(mirrored, ivec2(gl_LaunchIDEXT.xy), result);
}

#[miss]

#version 460
#extension GL_EXT_ray_tracing : require

struct Hit {
	float t;
	uint kind;
	vec3 normal;
};

layout(location = 0) rayPayloadInEXT Hit hit;

void main() {
	hit.t = -1.0;
}

#[closest_hit]

#version 460
#extension GL_EXT_ray_tracing : require

struct Hit {
	float t;
	uint kind;
	vec3 normal;
};

layout(set = 0, binding = 5, std430) readonly buffer Normals {
	vec4 normals[]; // of every triangle, mesh after mesh
};

layout(location = 0) rayPayloadInEXT Hit hit;

void main() {
	uint id = gl_InstanceCustomIndexEXT; // kind, and where this mesh's normals start
	vec3 normal = normals[(id >> 3) + gl_PrimitiveID].xyz;
	normal = normalize(normal * mat3(gl_WorldToObjectEXT)); // the inverse transpose, for the exaggeration
	hit.normal = dot(normal, gl_WorldRayDirectionEXT) > 0.0 ? -normal : normal;
	hit.kind = id & 7u;
	hit.t = gl_HitTEXT;
}
