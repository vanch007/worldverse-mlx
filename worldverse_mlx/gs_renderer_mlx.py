"""Pure Apple Silicon MLX + Metal tile-based 3DGS rasterizer outputting RGB + Expected Depth + Alpha.

Replaces CUDA `gsplat.rendering.rasterization(..., render_mode="RGB+ED")` for WorldVerse-AR.
Adapted from our read-only reference `openpersongs-mlx/openpersongs_mlx/rasterizer_mlx.py` (MIT).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import mlx.core as mx
import numpy as np

from .spz_io import GaussianData

TILE_SIZE = 16

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant float SH_C0 = 0.28209479177387814f;
constant float SH_C1 = 0.4886025119029199f;
constant float SH_C2_0 = 1.0925484305920792f;
constant float SH_C2_1 = -1.0925484305920792f;
constant float SH_C2_2 = 0.31539156525252005f;
constant float SH_C2_3 = -1.0925484305920792f;
constant float SH_C2_4 = 0.5462742152960396f;
constant float SH_C3_0 = -0.5900435899266435f;
constant float SH_C3_1 = 2.890611442640554f;
constant float SH_C3_2 = -0.4570457994644658f;
constant float SH_C3_3 = 0.3731763325901154f;
constant float SH_C3_4 = -0.4570457994644658f;
constant float SH_C3_5 = 1.445305721320277f;
constant float SH_C3_6 = -0.5900435899266435f;
"""

_PREPROCESS_SRC = r"""
uint i = thread_position_in_grid.x;
uint N = (uint)params[0];
if (i >= N) return;

uint width = (uint)params[1];
uint height = (uint)params[2];
uint tiles_x = (uint)params[3];
uint tiles_y = (uint)params[4];
uint sh_deg = (uint)params[5];
uint sh_k = (uint)params[6];
float eps2d = cam[16];
float near_plane = cam[17];
float far_plane = cam[18];
float fx = cam[12];
float fy = cam[13];
float cx = cam[14];
float cy = cam[15];
float cam_px = cam[19];
float cam_py = cam[20];
float cam_pz = cam[21];

float op = opacity[i];
if (op < (1.0f / 255.0f)) {
    tiles_touched[i] = 0;
    radii[i] = 0;
    return;
}

uint i3 = i * 3u;
float wx = xyz[i3 + 0];
float wy = xyz[i3 + 1];
float wz = xyz[i3 + 2];

float px = cam[0]*wx + cam[1]*wy + cam[2]*wz + cam[3];
float py = cam[4]*wx + cam[5]*wy + cam[6]*wz + cam[7];
float pz = cam[8]*wx + cam[9]*wy + cam[10]*wz + cam[11];

if (pz <= near_plane || pz >= far_plane) {
    tiles_touched[i] = 0;
    radii[i] = 0;
    return;
}

uint i4 = i * 4u;
float r = rot[i4 + 0];
float qx = rot[i4 + 1];
float qy = rot[i4 + 2];
float qz = rot[i4 + 3];
float qn = rsqrt(max(1e-16f, r*r + qx*qx + qy*qy + qz*qz));
r *= qn; qx *= qn; qy *= qn; qz *= qn;

float sx = scale[i3 + 0];
float sy = scale[i3 + 1];
float sz = scale[i3 + 2];

float m00 = (1.0f - 2.0f*(qy*qy + qz*qz)) * sx;
float m01 = (2.0f*(qx*qy - r*qz)) * sy;
float m02 = (2.0f*(qx*qz + r*qy)) * sz;
float m10 = (2.0f*(qx*qy + r*qz)) * sx;
float m11 = (1.0f - 2.0f*(qx*qx + qz*qz)) * sy;
float m12 = (2.0f*(qy*qz - r*qx)) * sz;
float m20 = (2.0f*(qx*qz - r*qy)) * sx;
float m21 = (2.0f*(qy*qz + r*qx)) * sy;
float m22 = (1.0f - 2.0f*(qx*qx + qy*qy)) * sz;

float s00 = m00*m00 + m01*m01 + m02*m02;
float s01 = m00*m10 + m01*m11 + m02*m12;
float s02 = m00*m20 + m01*m21 + m02*m22;
float s11 = m10*m10 + m11*m11 + m12*m12;
float s12 = m10*m20 + m11*m21 + m12*m22;
float s22 = m20*m20 + m21*m21 + m22*m22;

float lim_x = 1.3f * (max(cx, (float)width - cx) / fx);
float lim_y = 1.3f * (max(cy, (float)height - cy) / fy);
float inv_z = 1.0f / pz;
float tx = clamp(px * inv_z, -lim_x, lim_x) * pz;
float ty = clamp(py * inv_z, -lim_y, lim_y) * pz;
float inv_z2 = inv_z * inv_z;
float j00 = fx * inv_z;
float j02 = -fx * tx * inv_z2;
float j11 = fy * inv_z;
float j12 = -fy * ty * inv_z2;

float t00 = j00*cam[0] + j02*cam[8];
float t01 = j00*cam[1] + j02*cam[9];
float t02 = j00*cam[2] + j02*cam[10];
float t10 = j11*cam[4] + j12*cam[8];
float t11 = j11*cam[5] + j12*cam[9];
float t12 = j11*cam[6] + j12*cam[10];

float st00 = s00*t00 + s01*t01 + s02*t02;
float st10 = s01*t00 + s11*t01 + s12*t02;
float st20 = s02*t00 + s12*t01 + s22*t02;
float st01 = s00*t10 + s01*t11 + s02*t12;
float st11 = s01*t10 + s11*t11 + s12*t12;
float st21 = s02*t10 + s12*t11 + s22*t12;

float a = t00*st00 + t01*st10 + t02*st20 + eps2d;
float b = t00*st01 + t01*st11 + t02*st21;
float c = t10*st01 + t11*st11 + t12*st21 + eps2d;

float det = a * c - b * b;
if (det <= 1e-6f || !isfinite(det)) {
    tiles_touched[i] = 0;
    radii[i] = 0;
    return;
}

float inv_det = 1.0f / det;
float cx2 = c * inv_det;
float cy2 = -b * inv_det;
float cz2 = a * inv_det;

float mid = 0.5f * (a + c);
float disc = sqrt(max(0.1f, mid * mid - det));
float lam_max = mid + disc;
float alpha_extend = min(3.0f, sqrt(max(0.0f, 2.0f * log(255.0f * min(op, 0.99f)))));
int rad = (int)ceil(alpha_extend * sqrt(lam_max));
if (rad <= 0 || rad > 1024) {
    tiles_touched[i] = 0;
    radii[i] = 0;
    return;
}

float u = fx * px * inv_z + cx;
float v = fy * py * inv_z + cy;

int tx0 = max(0, min((int)tiles_x, (int)floor((u - (float)rad) / 16.0f)));
int ty0 = max(0, min((int)tiles_y, (int)floor((v - (float)rad) / 16.0f)));
int tx1 = max(0, min((int)tiles_x, (int)floor((u + (float)rad) / 16.0f) + 1));
int ty1 = max(0, min((int)tiles_y, (int)floor((v + (float)rad) / 16.0f) + 1));

if (tx1 <= tx0 || ty1 <= ty0) {
    tiles_touched[i] = 0;
    radii[i] = 0;
    return;
}

uint base = i * sh_k * 3u;
float rr = SH_C0 * sh[base + 0];
float gg = SH_C0 * sh[base + 1];
float bb = SH_C0 * sh[base + 2];

if (sh_deg >= 1u) {
    float dx = wx - cam_px;
    float dy = wy - cam_py;
    float dz = wz - cam_pz;
    float dl = rsqrt(max(1e-16f, dx*dx + dy*dy + dz*dz));
    float x = dx * dl;
    float y = dy * dl;
    float z = dz * dl;

    rr += SH_C1 * (-y * sh[base + 3] + z * sh[base + 6] - x * sh[base + 9]);
    gg += SH_C1 * (-y * sh[base + 4] + z * sh[base + 7] - x * sh[base + 10]);
    bb += SH_C1 * (-y * sh[base + 5] + z * sh[base + 8] - x * sh[base + 11]);

    if (sh_deg >= 2u) {
        float xx = x*x, yy = y*y, zz = z*z;
        float xy = x*y, yz = y*z, xz = x*z;
        float b4 = SH_C2_0 * xy;
        float b5 = SH_C2_1 * yz;
        float b6 = SH_C2_2 * (2.0f*zz - xx - yy);
        float b7 = SH_C2_3 * xz;
        float b8 = SH_C2_4 * (xx - yy);
        rr += b4*sh[base+12] + b5*sh[base+15] + b6*sh[base+18] + b7*sh[base+21] + b8*sh[base+24];
        gg += b4*sh[base+13] + b5*sh[base+16] + b6*sh[base+19] + b7*sh[base+22] + b8*sh[base+25];
        bb += b4*sh[base+14] + b5*sh[base+17] + b6*sh[base+20] + b7*sh[base+23] + b8*sh[base+26];

        if (sh_deg >= 3u) {
            float c9  = SH_C3_0 * y * (3.0f*xx - yy);
            float c10 = SH_C3_1 * xy * z;
            float c11 = SH_C3_2 * y * (4.0f*zz - xx - yy);
            float c12 = SH_C3_3 * z * (2.0f*zz - 3.0f*xx - 3.0f*yy);
            float c13 = SH_C3_4 * x * (4.0f*zz - xx - yy);
            float c14 = SH_C3_5 * z * (xx - yy);
            float c15 = SH_C3_6 * x * (xx - 3.0f*yy);
            rr += c9*sh[base+27] + c10*sh[base+30] + c11*sh[base+33] + c12*sh[base+36] + c13*sh[base+39] + c14*sh[base+42] + c15*sh[base+45];
            gg += c9*sh[base+28] + c10*sh[base+31] + c11*sh[base+34] + c12*sh[base+37] + c13*sh[base+40] + c14*sh[base+43] + c15*sh[base+46];
            bb += c9*sh[base+29] + c10*sh[base+32] + c11*sh[base+35] + c12*sh[base+38] + c13*sh[base+41] + c14*sh[base+44] + c15*sh[base+47];
        }
    }
}

rr = max(0.0f, rr + 0.5f);
gg = max(0.0f, gg + 0.5f);
bb = max(0.0f, bb + 0.5f);

xy_d[i3 + 0] = u;
xy_d[i3 + 1] = v;
xy_d[i3 + 2] = pz;
conic_op[i4 + 0] = cx2;
conic_op[i4 + 1] = cy2;
conic_op[i4 + 2] = cz2;
conic_op[i4 + 3] = op;
rgb[i3 + 0] = rr;
rgb[i3 + 1] = gg;
rgb[i3 + 2] = bb;
tile_bbox[i4 + 0] = tx0;
tile_bbox[i4 + 1] = ty0;
tile_bbox[i4 + 2] = tx1;
tile_bbox[i4 + 3] = ty1;
radii[i] = rad;
tiles_touched[i] = (uint)((tx1 - tx0) * (ty1 - ty0));
"""

_EXPAND_U64_SRC = r"""
uint i = thread_position_in_grid.x;
uint N = (uint)params[0];
if (i >= N) return;
uint count = tiles_touched[i];
if (count == 0u) return;

uint tiles_x = (uint)params[1];
uint off = offsets[i] - count;
float d = xy_d[i * 3u + 2];
uint d_bits = as_type<uint>(max(0.0f, d));
uint i4 = i * 4u;
int tx0 = tile_bbox[i4 + 0];
int ty0 = tile_bbox[i4 + 1];
int tx1 = tile_bbox[i4 + 2];
int ty1 = tile_bbox[i4 + 3];

for (int ty = ty0; ty < ty1; ++ty) {
    uint row = (uint)ty * tiles_x;
    for (int tx = tx0; tx < tx1; ++tx) {
        ulong tile_id = (ulong)(row + (uint)tx);
        keys[off] = (tile_id << 32) | (ulong)d_bits;
        vals[off] = i;
        ++off;
    }
}
"""

_RANGES_U64_SRC = r"""
uint k = thread_position_in_grid.x;
uint M = (uint)params[0];
if (k >= M) return;
uint t = (uint)(keys[k] >> 32);
if (k == 0u) {
    starts[t] = 0u;
} else {
    uint prev = (uint)(keys[k - 1u] >> 32);
    if (prev != t) {
        ends[prev] = k;
        starts[t] = k;
    }
}
if (k == M - 1u) {
    ends[t] = M;
}
"""

# Output 5 floats per pixel: [R, G, B, expected_depth, alpha]
_RASTER_RGBED_SRC = r"""
uint2 tid = thread_position_in_threadgroup.xy;
uint2 gid = threadgroup_position_in_grid.xy;
uint lane = tid.y * 16u + tid.x;
uint width = (uint)params[0];
uint height = (uint)params[1];
uint tiles_x = (uint)params[2];

uint tile_id = gid.y * tiles_x + gid.x;
uint px_x = gid.x * 16u + tid.x;
uint px_y = gid.y * 16u + tid.y;
bool inside = (px_x < width) && (px_y < height);
float fx_p = (float)px_x + 0.5f;
float fy_p = (float)px_y + 0.5f;

uint start = starts[tile_id];
uint end = ends[tile_id];
uint todo = (end > start) ? (end - start) : 0u;
uint num_batches = (todo + 255u) / 256u;

threadgroup float2 s_xy[256];
threadgroup float4 s_co[256];
threadgroup float4 s_rgbd[256];

float T = 1.0f;
float3 C = float3(0.0f);
float D = 0.0f;
bool done = !inside;

for (uint b = 0u; b < num_batches; ++b) {
    uint idx = start + b * 256u + lane;
    if (idx < end) {
        uint gs = sorted_vals[idx];
        uint g3 = gs * 3u;
        uint g4 = gs * 4u;
        s_xy[lane] = float2(xy_d[g3 + 0], xy_d[g3 + 1]);
        s_co[lane] = float4(conic_op[g4 + 0], conic_op[g4 + 1], conic_op[g4 + 2], conic_op[g4 + 3]);
        s_rgbd[lane] = float4(rgb[g3 + 0], rgb[g3 + 1], rgb[g3 + 2], xy_d[g3 + 2]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!done) {
        uint lim = min(256u, todo - b * 256u);
        for (uint j = 0u; j < lim; ++j) {
            float2 d = float2(fx_p, fy_p) - s_xy[j];
            float4 co = s_co[j];
            float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
            if (power > 0.0f) continue;
            float alpha = min(0.99f, co.w * exp(power));
            if (alpha < (1.0f / 255.0f)) continue;
            float next_T = T * (1.0f - alpha);
            if (next_T < 0.0001f) {
                done = true;
                break;
            }
            float w = alpha * T;
            float4 rgbd = s_rgbd[j];
            C += rgbd.xyz * w;
            D += rgbd.w * w;
            T = next_T;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (inside) {
    float A = 1.0f - T;
    // Expected depth matches gsplat RGB+ED convention (sum w_i * z_i / max(alpha, 1e-10))
    float ed = (A > 1e-6f) ? (D / A) : 0.0f;
    uint out_i = (px_y * width + px_x) * 5u;
    out_rgbda[out_i + 0] = C.x;
    out_rgbda[out_i + 1] = C.y;
    out_rgbda[out_i + 2] = C.z;
    out_rgbda[out_i + 3] = max(0.0f, ed);
    out_rgbda[out_i + 4] = A;
}
"""

_KERNELS: Optional[Dict[str, object]] = None


def _get_kernels() -> Dict[str, object]:
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = {
            "preprocess": mx.fast.metal_kernel(
                name="wv_gs_preprocess",
                input_names=["xyz", "rot", "scale", "opacity", "sh", "cam", "params"],
                output_names=["xy_d", "conic_op", "rgb", "tile_bbox", "radii", "tiles_touched"],
                header=_HEADER,
                source=_PREPROCESS_SRC,
            ),
            "expand_u64": mx.fast.metal_kernel(
                name="wv_gs_expand_u64",
                input_names=["xy_d", "tile_bbox", "tiles_touched", "offsets", "params"],
                output_names=["keys", "vals"],
                source=_EXPAND_U64_SRC,
            ),
            "ranges_u64": mx.fast.metal_kernel(
                name="wv_gs_ranges_u64",
                input_names=["keys", "params"],
                output_names=["starts", "ends"],
                source=_RANGES_U64_SRC,
            ),
            "raster_rgbed": mx.fast.metal_kernel(
                name="wv_gs_raster_rgbed",
                input_names=["xy_d", "conic_op", "rgb", "sorted_vals", "starts", "ends", "params"],
                output_names=["out_rgbda"],
                source=_RASTER_RGBED_SRC,
            ),
        }
    return _KERNELS


@dataclass
class MLXGaussians:
    xyz: mx.array
    rot: mx.array
    scale: mx.array
    opacity: mx.array
    sh: mx.array
    degree: int
    count: int

    @classmethod
    def from_data(cls, data: GaussianData) -> "MLXGaussians":
        xyz = mx.array(data.means)
        rot = mx.array(data.quats)
        scale = mx.array(data.scales)
        opacity = mx.array(data.opacities)
        sh = mx.array(data.sh)
        mx.eval(xyz, rot, scale, opacity, sh)
        return cls(xyz=xyz, rot=rot, scale=scale, opacity=opacity, sh=sh, degree=data.sh_degree, count=data.count)


def render_gaussians_rgbed(
    gs: MLXGaussians,
    poses_c2w: np.ndarray,
    intrinsics: np.ndarray,
    height: int,
    width: int,
    *,
    near_plane: float = 0.01,
    far_plane: float = 1e6,
    eps2d: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render `[F, 4, 4]` c2w poses -> `(rgb [F,H,W,3], depth [F,H,W,1], alpha [F,H,W,1])` float32."""
    kernels = _get_kernels()
    f = len(poses_c2w)
    tiles_x = (width + TILE_SIZE - 1) // TILE_SIZE
    tiles_y = (height + TILE_SIZE - 1) // TILE_SIZE
    num_tiles = tiles_x * tiles_y
    n = gs.count
    sh_k = (gs.degree + 1) ** 2
    tg1 = min(256, max(1, n))
    grid1 = ((n + tg1 - 1) // tg1) * tg1

    rgbs = np.empty((f, height, width, 3), dtype=np.float32)
    depths = np.empty((f, height, width, 1), dtype=np.float32)
    alphas = np.empty((f, height, width, 1), dtype=np.float32)

    for i in range(f):
        viewmat = np.linalg.inv(poses_c2w[i].astype(np.float64))
        R = viewmat[:3, :3]
        t = viewmat[:3, 3]
        cam_pos = -R.T @ t
        K = intrinsics[i].astype(np.float64)
        cam = mx.array(
            np.array(
                [
                    R[0, 0], R[0, 1], R[0, 2], t[0],
                    R[1, 0], R[1, 1], R[1, 2], t[1],
                    R[2, 0], R[2, 1], R[2, 2], t[2],
                    K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                    eps2d, near_plane, far_plane,
                    cam_pos[0], cam_pos[1], cam_pos[2],
                ],
                dtype=np.float32,
            )
        )
        params = mx.array([n, width, height, tiles_x, tiles_y, gs.degree, sh_k], dtype=mx.uint32)
        xy_d, conic_op, rgb_pt, tile_bbox, radii, tiles_touched = kernels["preprocess"](
            inputs=[gs.xyz, gs.rot, gs.scale, gs.opacity, gs.sh, cam, params],
            template=[],
            grid=(grid1, 1, 1),
            threadgroup=(tg1, 1, 1),
            output_shapes=[(n, 3), (n, 4), (n, 3), (n, 4), (n,), (n,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32, mx.int32, mx.uint32],
        )
        del radii
        offsets = mx.cumsum(tiles_touched)
        total_isects_arr = offsets[n - 1]
        mx.eval(total_isects_arr)
        total_isects = int(total_isects_arr.item())
        if total_isects <= 0:
            rgbs[i] = 0.0
            depths[i] = 0.0
            alphas[i] = 0.0
            continue

        ep = mx.array([n, tiles_x], dtype=mx.uint32)
        keys, vals = kernels["expand_u64"](
            inputs=[xy_d, tile_bbox, tiles_touched, offsets, ep],
            template=[],
            grid=(grid1, 1, 1),
            threadgroup=(tg1, 1, 1),
            output_shapes=[(total_isects,), (total_isects,)],
            output_dtypes=[mx.uint64, mx.uint32],
        )
        order = mx.argsort(keys)
        sorted_keys = keys[order]
        sorted_vals = vals[order]
        rp = mx.array([total_isects], dtype=mx.uint32)
        tg_m = min(256, max(1, total_isects))
        grid_m = ((total_isects + tg_m - 1) // tg_m) * tg_m
        starts, ends = kernels["ranges_u64"](
            inputs=[sorted_keys, rp],
            template=[],
            grid=(grid_m, 1, 1),
            threadgroup=(tg_m, 1, 1),
            output_shapes=[(num_tiles,), (num_tiles,)],
            output_dtypes=[mx.uint32, mx.uint32],
            init_value=0,
        )
        rast_p = mx.array([width, height, tiles_x], dtype=mx.uint32)
        (out_rgbda,) = kernels["raster_rgbed"](
            inputs=[xy_d, conic_op, rgb_pt, sorted_vals, starts, ends, rast_p],
            template=[],
            grid=(tiles_x * TILE_SIZE, tiles_y * TILE_SIZE, 1),
            threadgroup=(TILE_SIZE, TILE_SIZE, 1),
            output_shapes=[(height, width, 5)],
            output_dtypes=[mx.float32],
        )
        mx.eval(out_rgbda)
        arr = np.asarray(out_rgbda, dtype=np.float32)
        rgbs[i] = np.clip(arr[..., :3], 0.0, 1.0)
        depths[i] = np.maximum(arr[..., 3:4], 0.0)
        alphas[i] = np.clip(arr[..., 4:5], 0.0, 1.0)
    mx.clear_cache()
    return rgbs, depths, alphas
