// 2D flow area textures: each output time takes cell_rows rows of textureSize().x cells.
// Their 16-bit channels span low .. low + span. Needs `frame` from results.gdshaderinc.
uniform sampler2D cells_a : filter_nearest, repeat_disable; // stage, velocity x, velocity z, depth
uniform sampler2D cells_c : filter_nearest, repeat_disable; // change, valid, other stage
uniform int cell_rows = 1;
uniform vec4 cells_a_low;
uniform vec4 cells_a_span;
uniform vec4 cells_c_low;
uniform vec4 cells_c_span;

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

// Stage, velocity x, velocity z and depth of a cell.
vec4 cell_values(int cell) {
	return cells_a_low + cells_a_span * fetch_cell(cells_a, cell);
}

// Change in stage, whether it is known, and the second plan's stage.
vec4 cell_change(int cell) {
	return cells_c_low + cells_c_span * fetch_cell(cells_c, cell);
}
