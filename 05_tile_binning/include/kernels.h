#pragma once

#include "simple_types.h"

void launch_projection(const Gaussian *d_gaussians, const Camera &camera, Projected *d_projected, int count);
int tile_columns(const Camera &camera);
int tile_rows(const Camera &camera);
void launch_count_tiles(const Projected *projected, Camera camera, uint64_t *counts, int count);
void launch_emit_tiles(const Projected *projected, Camera camera, const uint64_t *ends,
                       uint64_t *keys, int *ids, int count);
void launch_find_tile_ranges(const uint64_t *keys, int count, TileRange *ranges);
void launch_rasterize(const Projected *d_projected, const int *d_sorted_ids,
                      const TileRange *d_ranges, const Camera &camera, Vec3 *d_render);
