// 2D flow area textures: each output time takes cell_rows rows of textureSize().x cells.
// Needs `frame` from results.gdshaderinc.
uniform sampler2D cells_a : filter_nearest, repeat_disable; // stage, velocity x, velocity z, depth
uniform sampler2D cells_c : filter_nearest, repeat_disable; // change, valid, other stage
uniform int cell_rows = 1;

const float FILM = 0.001; // shallower cells are dry [m]

vec4 fetch_cell(sampler2D table, int cell) {
	ivec2 size = textureSize(table, 0);
	int times = size.y / cell_rows;
	int t0 = int(frame);
	int t1 = min(t0 + 1, times - 1);
	ivec2 at = ivec2(cell % size.x, cell / size.x);
	return mix(texelFetch(table, at + ivec2(0, t0 * cell_rows), 0),
			texelFetch(table, at + ivec2(0, t1 * cell_rows), 0), fract(frame));
}
