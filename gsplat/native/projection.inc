// Derived from the GaussianImage gsplat kernels. See ../LICENSE.

inline float ndc2pix(const float x, const float W, const float cx) {
    return 0.5f * W * x + cx - 0.5f;
}

inline void get_bbox(
    const float2 center,
    const float2 dims,
    const Dimensions img_size,
    LOCAL uint2& bb_min,
    LOCAL uint2& bb_max
) {
    // get bounding box with center and dims, within bounds
    // bounding box coords returned in tile coords, inclusive min, exclusive max
    // clamp between 0 and tile bounds
    bb_min.x = min(max(0, (int)(center.x - dims.x)), int(img_size.x));
    bb_max.x = min(max(0, (int)(center.x + dims.x + 1)), int(img_size.x));
    bb_min.y = min(max(0, (int)(center.y - dims.y)), int(img_size.y));
    bb_max.y = min(max(0, (int)(center.y + dims.y + 1)), int(img_size.y));
}

inline void get_tile_bbox(
    const float2 pix_center,
    const float pix_radius,
    const Dimensions tile_bounds,
    LOCAL uint2& tile_min,
    LOCAL uint2& tile_max
) {
    // gets gaussian dimensions in tile space, i.e. the span of a gaussian in
    // tile_grid (image divided into tiles)
    float2 tile_center = {
        pix_center.x / (float)BLOCK_X, pix_center.y / (float)BLOCK_Y
    };
    float2 tile_radius = {
        pix_radius / (float)BLOCK_X, pix_radius / (float)BLOCK_Y
    };
    get_bbox(tile_center, tile_radius, tile_bounds, tile_min, tile_max);
}

inline bool
covariance_bounds(const float3 cov2d, LOCAL float3& conic, LOCAL float& radius) {
    // find eigenvalues of 2d covariance matrix
    // expects upper triangular values of cov matrix as float3
    // then compute the radius and conic dimensions
    // the conic is the inverse cov2d matrix, represented here with upper
    // triangular values.
    float det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
    if (det == 0.f)
        return false;
    float inv_det = 1.f / det;

    // inverse of 2x2 cov2d matrix
    conic.x = cov2d.z * inv_det;
    conic.y = -cov2d.y * inv_det;
    conic.z = cov2d.x * inv_det;

    float b = 0.5f * (cov2d.x + cov2d.z);
    float v1 = b + sqrt(max(0.1f, b * b - det));
    float v2 = b - sqrt(max(0.1f, b * b - det));
    // take 3 sigma of covariance
    radius = ceil(3.f * sqrt(max(v1, v2)));
    return true;
}

// compute vjp from df/d_conic to df/c_cov2d
inline void cov2d_to_conic_vjp(
    const LOCAL float3& conic, const LOCAL float3& v_conic, LOCAL float3& v_cov2d
) {
    // conic = inverse cov2d
    // df/d_cov2d = -conic * df/d_conic * conic
    matrix2 X = matrix2(conic.x, conic.y, conic.y, conic.z);
    matrix2 G = matrix2(v_conic.x, v_conic.y, v_conic.y, v_conic.z);
    matrix2 v_Sigma = matrix2(-X[0], -X[1]) * G * X;
    v_cov2d.x = v_Sigma[0][0];
    v_cov2d.y = v_Sigma[1][0] + v_Sigma[0][1];
    v_cov2d.z = v_Sigma[1][1];
}

// helper for applying R * p + T, expect mat to be ROW MAJOR
inline float3 transform_4x3(DEVICE const float* mat, const float3 p) {
    float3 out = {
        mat[0] * p.x + mat[1] * p.y + mat[2] * p.z + mat[3],
        mat[4] * p.x + mat[5] * p.y + mat[6] * p.z + mat[7],
        mat[8] * p.x + mat[9] * p.y + mat[10] * p.z + mat[11],
    };
    return out;
}

// helper to apply 4x4 transform to 3d vector, return homo coords
// expects mat to be ROW MAJOR
inline float4 transform_4x4(DEVICE const float* mat, const float3 p) {
    float4 out = {
        mat[0] * p.x + mat[1] * p.y + mat[2] * p.z + mat[3],
        mat[4] * p.x + mat[5] * p.y + mat[6] * p.z + mat[7],
        mat[8] * p.x + mat[9] * p.y + mat[10] * p.z + mat[11],
        mat[12] * p.x + mat[13] * p.y + mat[14] * p.z + mat[15],
    };
    return out;
}

inline float2 project_pix(
    DEVICE const float* mat, const float3 p, const Dimensions img_size, const float2 pp
) {
    // ROW MAJOR mat
    float4 p_hom = transform_4x4(mat, p);
    float rw = 1.f / (p_hom.w + 1e-6f);
    float3 p_proj = {p_hom.x * rw, p_hom.y * rw, p_hom.z * rw};
    return {
        ndc2pix(p_proj.x, img_size.x, pp.x), ndc2pix(p_proj.y, img_size.y, pp.y)
    };
}

// given v_xy_pix, get v_xyz
inline float3 project_pix_vjp(
    DEVICE const float* mat, const float3 p, const Dimensions img_size, const float2 v_xy
) {
    // ROW MAJOR mat
    float4 p_hom = transform_4x4(mat, p);
    float rw = 1.f / (p_hom.w + 1e-6f);

    float3 v_ndc = {0.5f * img_size.x * v_xy.x, 0.5f * img_size.y * v_xy.y, 0.f};
    float4 v_proj = {
        v_ndc.x * rw, v_ndc.y * rw, 0.f, -(v_ndc.x + v_ndc.y) * rw * rw
    };
    // df / d_world = df / d_cam * d_cam / d_world
    // = v_proj * P[:3, :3]
    return {
        mat[0] * v_proj.x + mat[4] * v_proj.y + mat[8] * v_proj.z,
        mat[1] * v_proj.x + mat[5] * v_proj.y + mat[9] * v_proj.z,
        mat[2] * v_proj.x + mat[6] * v_proj.y + mat[10] * v_proj.z
    };
}

inline matrix3 quat_to_rotmat(const float4 quat) {
    // quat to rotation matrix
    float s = reciprocal_sqrt(
        quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z
    );
    float w = quat.x * s;
    float x = quat.y * s;
    float y = quat.z * s;
    float z = quat.w * s;

    // glm matrices are column-major
    return matrix3(
        1.f - 2.f * (y * y + z * z),
        2.f * (x * y + w * z),
        2.f * (x * z - w * y),
        2.f * (x * y - w * z),
        1.f - 2.f * (x * x + z * z),
        2.f * (y * z + w * x),
        2.f * (x * z + w * y),
        2.f * (y * z - w * x),
        1.f - 2.f * (x * x + y * y)
    );
}

inline float4
quat_to_rotmat_vjp(const float4 quat, const matrix3 v_R) {
    float s = reciprocal_sqrt(
        quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z
    );
    float w = quat.x * s;
    float x = quat.y * s;
    float y = quat.z * s;
    float z = quat.w * s;

    float4 v_quat;
    // v_R is COLUMN MAJOR
    // w element stored in x field
    v_quat.x =
        2.f * (
                  x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) +
                  z * (v_R[0][1] - v_R[1][0])
              );
    // x element in y field
    v_quat.y =
        2.f *
        (
            -2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
            z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1])
        );
    // y element in z field
    v_quat.z =
        2.f *
        (
            x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
            z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2])
        );
    // z element in w field
    v_quat.w =
        2.f *
        (
            x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
            2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0])
        );
    return v_quat;
}

inline matrix3
scale_to_mat(const float3 scale, const float glob_scale) {
    matrix3 S = matrix3(1.f);
    S[0][0] = glob_scale * scale.x;
    S[1][1] = glob_scale * scale.y;
    S[2][2] = glob_scale * scale.z;
    return S;
}

inline matrix2
scale_to_mat2d(const float2 scale) {
    matrix2 S = matrix2(1.f);
    S[0][0] = scale.x;
    S[1][1] = scale.y;
    return S;
}

inline matrix2 rotmat2d(const float rot) {
    float cosr = cos(rot);
    float sinr = sin(rot);

    matrix2 R = matrix2(cosr);
    R[0][1] = -sinr;
    R[1][0] = sinr;

    // glm matrices are column-major
    return R;
}

inline matrix2 rotmat2d_gradient(const float rot) {
    float cosr = cos(rot);
    float sinr = sin(rot);

    matrix2 R = matrix2(-sinr);
    R[0][1] = -cosr;
    R[1][0] = cosr;

    // glm matrices are column-major
    return R;
}

// device helper for culling near points
inline bool clip_near_plane(
    const float3 p, DEVICE const float* viewmat, LOCAL float3& p_view, float thresh
) {
    p_view = transform_4x3(viewmat, p);
    if (p_view.z <= thresh) {
        return true;
    }
    return false;
}
inline float3 project_cov3d_ewa(
    const LOCAL float3& mean3d,
    DEVICE const float* cov3d,
    DEVICE const float* viewmat,
    const float fx,
    const float fy,
    const float tan_fovx,
    const float tan_fovy
) {
    // clip the
    // we expect row major matrices as input, glm uses column major
    // upper 3x3 submatrix
    matrix3 W = matrix3(
        viewmat[0],
        viewmat[4],
        viewmat[8],
        viewmat[1],
        viewmat[5],
        viewmat[9],
        viewmat[2],
        viewmat[6],
        viewmat[10]
    );
    float3 p = float3(viewmat[3], viewmat[7], viewmat[11]);
    float3 t = W * float3(mean3d.x, mean3d.y, mean3d.z) + p;

    // clip so that the covariance
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    t.x = t.z * min(lim_x, max(-lim_x, t.x / t.z));
    t.y = t.z * min(lim_y, max(-lim_y, t.y / t.z));

    float rz = 1.f / t.z;
    float rz2 = rz * rz;

    // column major
    // we only care about the top 2x2 submatrix
    matrix3 J = matrix3(
        fx * rz,
        0.f,
        0.f,
        0.f,
        fy * rz,
        0.f,
        -fx * t.x * rz2,
        -fy * t.y * rz2,
        0.f
    );
    matrix3 T = J * W;

    matrix3 V = matrix3(
        cov3d[0],
        cov3d[1],
        cov3d[2],
        cov3d[1],
        cov3d[3],
        cov3d[4],
        cov3d[2],
        cov3d[4],
        cov3d[5]
    );

    matrix3 cov = T * V * transpose(T);

    // add a little blur along axes and save upper triangular elements
    return float3(float(cov[0][0]) + 0.3f, float(cov[0][1]), float(cov[1][1]) + 0.3f);
}

// device helper to get 3D covariance from scale and quat parameters
inline void scale_rot_to_cov3d(
    const float3 scale, const float glob_scale, const float4 quat, DEVICE float* cov3d
) {

    matrix3 R = quat_to_rotmat(quat);

    matrix3 S = scale_to_mat(scale, glob_scale);

    matrix3 M = R * S;
    matrix3 tmp = M * transpose(M);

    // save upper right because symmetric
    cov3d[0] = tmp[0][0];
    cov3d[1] = tmp[0][1];
    cov3d[2] = tmp[0][2];
    cov3d[3] = tmp[1][1];
    cov3d[4] = tmp[1][2];
    cov3d[5] = tmp[2][2];
}
// output space: 2D covariance, input space: cov3d
inline void project_cov3d_ewa_vjp(
    const LOCAL float3& mean3d,
    DEVICE const float* cov3d,
    DEVICE const float* viewmat,
    const float fx,
    const float fy,
    const LOCAL float3& v_cov2d,
    LOCAL float3& v_mean3d,
    DEVICE float* v_cov3d
) {
    // viewmat is row major, glm is column major
    // upper 3x3 submatrix

    matrix3 W = matrix3(
        viewmat[0], viewmat[4], viewmat[8],
        viewmat[1], viewmat[5], viewmat[9],
        viewmat[2], viewmat[6], viewmat[10]
    );

    float3 p = float3(viewmat[3], viewmat[7], viewmat[11]);
    float3 t = W * float3(mean3d.x, mean3d.y, mean3d.z) + p;
    float rz = 1.f / t.z;
    float rz2 = rz * rz;

    // column major
    // we only care about the top 2x2 submatrix

    matrix3 J = matrix3(
        fx * rz,         0.f,             0.f,
        0.f,             fy * rz,         0.f,
        -fx * t.x * rz2, -fy * t.y * rz2, 0.f
    );
    matrix3 V = matrix3(
        cov3d[0], cov3d[1], cov3d[2],
        cov3d[1], cov3d[3], cov3d[4],
        cov3d[2], cov3d[4], cov3d[5]
    );
    // cov = T * V * Tt; G = df/dcov = v_cov
    // -> d/dV = Tt * G * T
    // -> df/dT = G * T * Vt + Gt * T * V
    matrix3 v_cov = matrix3(
        v_cov2d.x,        0.5f * v_cov2d.y, 0.f,
        0.5f * v_cov2d.y, v_cov2d.z,        0.f,
        0.f,              0.f,              0.f
    );

    matrix3 T = J * W;
    matrix3 Tt = transpose(T);
    matrix3 Vt = transpose(V);
    matrix3 v_V = Tt * v_cov * T;
    matrix3 v_T = v_cov * T * Vt + transpose(v_cov) * T * V;

    // vjp of cov3d parameters
    // v_cov3d_i = v_V : dV/d_cov3d_i
    // where : is frobenius inner product
    v_cov3d[0] = v_V[0][0];
    v_cov3d[1] = v_V[0][1] + v_V[1][0];
    v_cov3d[2] = v_V[0][2] + v_V[2][0];
    v_cov3d[3] = v_V[1][1];
    v_cov3d[4] = v_V[1][2] + v_V[2][1];
    v_cov3d[5] = v_V[2][2];

    // compute df/d_mean3d
    // T = J * W
    matrix3 v_J = v_T * transpose(W);
    float rz3 = rz2 * rz;
    float3 v_t = float3(
        -fx * rz2 * v_J[2][0],
        -fy * rz2 * v_J[2][1],
        -fx * rz2 * v_J[0][0] + 2.f * fx * t.x * rz3 * v_J[2][0] -
            fy * rz2 * v_J[1][1] + 2.f * fy * t.y * rz3 * v_J[2][1]
    );

    v_mean3d.x += (float)dot(v_t, W[0]);
    v_mean3d.y += (float)dot(v_t, W[1]);
    v_mean3d.z += (float)dot(v_t, W[2]);
}

// given cotangent v in output space (e.g. d_L/d_cov3d) in R(6)
// compute vJp for scale and rotation
inline void scale_rot_to_cov3d_vjp(
    const float3 scale,
    const float glob_scale,
    const float4 quat,
    DEVICE const float* v_cov3d,
    LOCAL float3& v_scale,
    LOCAL float4& v_quat
) {
    // cov3d is upper triangular elements of matrix
    // off-diagonal elements count grads from both ij and ji elements,
    // must halve when expanding back into symmetric matrix
    matrix3 v_V = matrix3(
        v_cov3d[0],
        0.5f * v_cov3d[1],
        0.5f * v_cov3d[2],
        0.5f * v_cov3d[1],
        v_cov3d[3],
        0.5f * v_cov3d[4],
        0.5f * v_cov3d[2],
        0.5f * v_cov3d[4],
        v_cov3d[5]
    );
    matrix3 R = quat_to_rotmat(quat);
    matrix3 S = scale_to_mat(scale, glob_scale);
    matrix3 M = R * S;
    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    matrix3 v_M = 2.f * v_V * M;
    // matrix3 v_S = transpose(R) * v_M;
    v_scale.x = (float)dot(R[0], v_M[0]);
    v_scale.y = (float)dot(R[1], v_M[1]);
    v_scale.z = (float)dot(R[2], v_M[2]);

    matrix3 v_R = v_M * S;
    v_quat = quat_to_rotmat_vjp(quat, v_R);
}
KERNEL void project_gaussians_forward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const packed_float3* means3d BUFFER(1),
    DEVICE const packed_float3* scales BUFFER(2),
    PARAM float& glob_scale BUFFER(3),
    DEVICE const float4* quats BUFFER(4),
    DEVICE const float* viewmat BUFFER(5),
    DEVICE const float* projmat BUFFER(6),
    PARAM float4& intrins BUFFER(7),
    PARAM Dimensions& img_size BUFFER(8),
    PARAM Dimensions& tile_bounds BUFFER(9),
    PARAM float& clip_thresh BUFFER(10),
    DEVICE float* covs3d BUFFER(11),
    DEVICE float2* xys BUFFER(12),
    DEVICE float* depths BUFFER(13),
    DEVICE int* radii BUFFER(14),
    DEVICE packed_float3* conics BUFFER(15),
    DEVICE int32_t* num_tiles_hit BUFFER(16),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) {
        return;
    }
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float3 p_world = means3d[idx];

    float3 p_view;
    if (clip_near_plane(p_world, viewmat, p_view, clip_thresh)) {

        return;
    }

    // compute the projected covariance
    float3 scale = scales[idx];
    float4 quat = quats[idx];

    // quat.z);
    DEVICE float* cur_cov3d = &(covs3d[6 * idx]);
    scale_rot_to_cov3d(scale, glob_scale, quat, cur_cov3d);

    // project to 2d with ewa approximation
    float fx = intrins.x;
    float fy = intrins.y;
    float cx = intrins.z;
    float cy = intrins.w;
    float tan_fovx = 0.5f * img_size.x / fx;
    float tan_fovy = 0.5f * img_size.y / fy;
    float3 cov2d = project_cov3d_ewa(
        p_world, cur_cov3d, viewmat, fx, fy, tan_fovx, tan_fovy
    );

    float3 conic;
    float radius;
    bool ok = covariance_bounds(cov2d, conic, radius);
    if (!ok)
        return; // zero determinant

    conics[idx] = packed_float3(conic);

    // compute the projected mean
    float2 center = project_pix(projmat, p_world, img_size, {cx, cy});
    uint2 tile_min, tile_max;
    get_tile_bbox(center, radius, tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {

        return;
    }

    num_tiles_hit[idx] = tile_area;
    depths[idx] = p_view.z;
    radii[idx] = (int)radius;
    xys[idx] = center;

    //     "point %d x %.2f y %.2f z %.2f, radius %d, # tiles %d, tile_min %d
    //     %d, tile_max %d %d\n", idx, center.x, center.y, depths[idx],
    //     radii[idx], tile_area, tile_min.x, tile_min.y, tile_max.x, tile_max.y

}

// kernel to map each intersection from tile ID and depth to a gaussian
// writes output to isect_ids and gaussian_ids
KERNEL void map_gaussian_to_intersects(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const float2* xys BUFFER(1),
    DEVICE const float* depths BUFFER(2),
    DEVICE const int* radii BUFFER(3),
    DEVICE const int32_t* cum_tiles_hit BUFFER(4),
    PARAM Dimensions& tile_bounds BUFFER(5),
    PARAM int& num_intersects BUFFER(6),
    DEVICE int64_t* isect_ids BUFFER(7),
    DEVICE int32_t* gaussian_ids BUFFER(8),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points)
        return;
    if (radii[idx] <= 0)
        return;
    // get the tile bbox for gaussian
    uint2 tile_min, tile_max;
    float2 center = xys[idx];
    get_tile_bbox(center, radii[idx], tile_bounds, tile_min, tile_max);

    // update the intersection info for all tiles this gaussian hits
    int32_t cur_idx = (idx == 0) ? 0 : cum_tiles_hit[idx - 1];
    int32_t end = cum_tiles_hit[idx];
    if (cur_idx < 0 || end > num_intersects ||
        end - cur_idx != int((tile_max.x - tile_min.x) * (tile_max.y - tile_min.y))) {
        return;
    }

    int64_t depth_id = int64_t(unsigned(float_bits(depths[idx])));
    for (unsigned i = tile_min.y; i < tile_max.y; ++i) {
        for (unsigned j = tile_min.x; j < tile_max.x; ++j) {
            // isect_id is tile ID and depth as int32
            int64_t tile_id = i * tile_bounds.x + j; // tile within image
            isect_ids[cur_idx] = (tile_id << 32) | depth_id; // tile | depth id
            gaussian_ids[cur_idx] = idx;                     // 3D gaussian id
            ++cur_idx; // handles gaussians that hit more than one tile
        }
    }

}

// kernel to map sorted intersection IDs to tile bins
// expect that intersection IDs are sorted by increasing tile ID
// i.e. intersections of a tile are in contiguous chunks
KERNEL void get_tile_bin_edges(
    PARAM unsigned& num_intersects BUFFER(0),
    DEVICE const int64_t* isect_ids_sorted BUFFER(1),
    DEVICE int* tile_bins BUFFER(2),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_intersects)
        return;
    // Neighboring threads can write opposite edges of the same tile.
    // Scalar stores keep these writes independent.
    int32_t cur_tile_idx = (int32_t)(isect_ids_sorted[idx] >> 32);
    if (idx == 0 || idx == num_intersects - 1) {
        if (idx == 0)
            tile_bins[2 * cur_tile_idx] = 0;
        if (idx == num_intersects - 1)
            tile_bins[2 * cur_tile_idx + 1] = num_intersects;
    }
    if (idx == 0)
        return;
    int32_t prev_tile_idx = (int32_t)(isect_ids_sorted[idx - 1] >> 32);
    if (prev_tile_idx != cur_tile_idx) {
        tile_bins[2 * prev_tile_idx + 1] = idx;
        tile_bins[2 * cur_tile_idx] = idx;
        return;
    }
}

KERNEL void project_gaussians_backward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const packed_float3* means3d BUFFER(1),
    DEVICE const packed_float3* scales BUFFER(2),
    PARAM float& glob_scale BUFFER(3),
    DEVICE const float4* quats BUFFER(4),
    DEVICE const float* viewmat BUFFER(5),
    DEVICE const float* projmat BUFFER(6),
    PARAM float4& intrins BUFFER(7),
    PARAM Dimensions& img_size BUFFER(8),
    DEVICE const float* cov3d BUFFER(9),
    DEVICE const int* radii BUFFER(10),
    DEVICE const packed_float3* conics BUFFER(11),
    DEVICE const float2* v_xy BUFFER(12),
    DEVICE const float* v_depth BUFFER(13),
    DEVICE const packed_float3* v_conic BUFFER(14),
    DEVICE packed_float3* v_cov2d BUFFER(15),
    DEVICE float* v_cov3d BUFFER(16),
    DEVICE packed_float3* v_mean3d BUFFER(17),
    DEVICE packed_float3* v_scale BUFFER(18),
    DEVICE float4* v_quat BUFFER(19),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points || radii[idx] <= 0) {
        return;
    }
    float3 p_world = means3d[idx];
    float fx = intrins.x;
    float fy = intrins.y;
    // get v_mean3d from v_xy
    float3 mean_gradient = project_pix_vjp(projmat, p_world, img_size, v_xy[idx]);

    // get z gradient contribution to mean3d gradient
    // z = viewmat[8] * mean3d.x + viewmat[9] * mean3d.y + viewmat[10] *
    // mean3d.z + viewmat[11]
    float v_z = v_depth[idx];
    mean_gradient.x += viewmat[8] * v_z;
    mean_gradient.y += viewmat[9] * v_z;
    mean_gradient.z += viewmat[10] * v_z;

    // get v_cov2d
    float3 covariance_gradient;
    cov2d_to_conic_vjp(conics[idx], v_conic[idx], covariance_gradient);
    v_cov2d[idx] = packed_float3(covariance_gradient);
    // get v_cov3d (and v_mean3d contribution)
    project_cov3d_ewa_vjp(
        p_world,
        &(cov3d[6 * idx]),
        viewmat,
        fx,
        fy,
        covariance_gradient,
        mean_gradient,
        &(v_cov3d[6 * idx])
    );
    v_mean3d[idx] = packed_float3(mean_gradient);
    float3 scale_gradient;
    float4 quat_gradient;
    // get v_scale and v_quat
    scale_rot_to_cov3d_vjp(
        scales[idx],
        glob_scale,
        quats[idx],
        &(v_cov3d[6 * idx]),
        scale_gradient,
        quat_gradient
    );
    v_scale[idx] = packed_float3(scale_gradient);
    v_quat[idx] = quat_gradient;
}

inline void project_gaussians_2d_forward_impl(float2 mean, float3 elements, Dimensions img_size, Dimensions tile_bounds,
    DEVICE float2* xys, DEVICE float* depths, DEVICE int* radii,
    DEVICE packed_float3* conics, DEVICE int32_t* num_tiles_hit, unsigned idx) {
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;
    depths[idx] = 0.f;

    // Retrieve the 2D Gaussian parameters

    float2 center = {0.5f * img_size.x * mean.x + 0.5f * img_size.x,
                     0.5f * img_size.y * mean.y + 0.5f * img_size.y};
    // Assuming L is packed row-wise in a 1D array: [l11, l21, l22]
    float l11 = elements.x; // scale_x
    float l21 = elements.y; // covariance_xy
    float l22 = elements.z; // scale_y

    // Construct the 2x2 covariance matrix from L

                                //    l11*l21, l21*l21 + l22*l22);
    float3 cov2d = float3(l11*l11, l11*l21, l21*l21 + l22*l22);

    float3 conic;
    float radius;
    bool ok = covariance_bounds(cov2d, conic, radius);
    if (!ok) {
        xys[idx] = float2(0.f); conics[idx] = packed_float3(0.f, 0.f, 0.f);
        return;
    }

    conics[idx] = packed_float3(conic);
    xys[idx] = center;
    radii[idx] = (int)radius;
    uint2 tile_min, tile_max;
    get_tile_bbox(center, radius, tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {

        return;
    }
    num_tiles_hit[idx] = tile_area;


}

KERNEL void project_gaussians_2d_forward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const float2* means2d BUFFER(1),
    DEVICE const packed_float3* L_elements BUFFER(2),
    PARAM Dimensions& img_size BUFFER(3),
    PARAM Dimensions& tile_bounds BUFFER(4),
    PARAM float& clip_thresh BUFFER(5),
    DEVICE float2* xys BUFFER(6),
    DEVICE float* depths BUFFER(7),
    DEVICE int* radii BUFFER(8),
    DEVICE packed_float3* conics BUFFER(9),
    DEVICE int32_t* num_tiles_hit BUFFER(10),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) return;
    project_gaussians_2d_forward_impl(means2d[idx], L_elements[idx], img_size, tile_bounds,
        xys, depths, radii, conics, num_tiles_hit, idx);
}

inline void project_gaussians_2d_scale_rot_forward_impl(float2 mean, float2 scale, float angle, Dimensions img_size, Dimensions tile_bounds,
    DEVICE float2* xys, DEVICE float* depths, DEVICE int* radii,
    DEVICE packed_float3* conics, DEVICE int32_t* num_tiles_hit, unsigned idx) {
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;
    depths[idx] = 0.f;

    // Retrieve the 2D Gaussian parameters
    float2 center = {0.5f * img_size.x * mean.x + 0.5f * img_size.x,
                     0.5f * img_size.y * mean.y + 0.5f * img_size.y};

    matrix2 R = rotmat2d(angle);
    matrix2 S = scale_to_mat2d(scale);
    matrix2 M = R * S;
    matrix2 tmp = M * transpose(M);
    // matrix2 tmp = R * S * transpose(R);

    float3 cov2d = float3(tmp[0][0], tmp[0][1], tmp[1][1]);

    float3 conic;
    float radius;
    bool ok = covariance_bounds(cov2d, conic, radius);
    if (!ok) {
        xys[idx] = float2(0.f); conics[idx] = packed_float3(0.f, 0.f, 0.f);
        return;
    }

    conics[idx] = packed_float3(conic);
    xys[idx] = center;
    radii[idx] = (int)radius;
    uint2 tile_min, tile_max;
    get_tile_bbox(center, radius, tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {

        return;
    }
    num_tiles_hit[idx] = tile_area;


}

KERNEL void project_gaussians_2d_scale_rot_forward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const float2* means2d BUFFER(1),
    DEVICE const float2* scales2d BUFFER(2),
    DEVICE const float* rotation BUFFER(3),
    PARAM Dimensions& img_size BUFFER(4),
    PARAM Dimensions& tile_bounds BUFFER(5),
    PARAM float& clip_thresh BUFFER(6),
    DEVICE float2* xys BUFFER(7),
    DEVICE float* depths BUFFER(8),
    DEVICE int* radii BUFFER(9),
    DEVICE packed_float3* conics BUFFER(10),
    DEVICE int32_t* num_tiles_hit BUFFER(11),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) return;
    project_gaussians_2d_scale_rot_forward_impl(means2d[idx], scales2d[idx], rotation[idx], img_size, tile_bounds,
        xys, depths, radii, conics, num_tiles_hit, idx);
}

KERNEL void project_gaussians_2d_backward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const float2* means2d BUFFER(1),
    DEVICE const packed_float3* L_elements BUFFER(2),
    PARAM Dimensions& img_size BUFFER(3),
    DEVICE const int* radii BUFFER(4),
    DEVICE const packed_float3* conics BUFFER(5),
    DEVICE const float2* v_xy BUFFER(6),
    DEVICE const float* v_depth BUFFER(7),
    DEVICE const packed_float3* v_conic BUFFER(8),
    DEVICE packed_float3* v_cov2d BUFFER(9),
    DEVICE float2* v_mean2d BUFFER(10),
    DEVICE packed_float3* v_L_elements BUFFER(11),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) return;
    if (radii[idx] <= 0) {
        v_cov2d[idx] = packed_float3(0.f, 0.f, 0.f); v_mean2d[idx] = float2(0.f);
        v_L_elements[idx] = packed_float3(0.f, 0.f, 0.f);
        return;
    }
    // get v_cov2d
    float3 covariance_gradient;
    cov2d_to_conic_vjp(conics[idx], v_conic[idx], covariance_gradient);
    v_cov2d[idx] = packed_float3(covariance_gradient);

    float G_11 = v_cov2d[idx].x; // dL/dSigma_11
    float G_12 = v_cov2d[idx].y; // dL/dSigma_12, which is the same as dL/dSigma_21
    float G_22 = v_cov2d[idx].z; // dL/dSigma_22

    // Extract the individual elements of the L matrix
    float l_11 = L_elements[idx].x; // L_11
    float l_21 = L_elements[idx].y; // L_21
    float l_22 = L_elements[idx].z; // L_22

    // Calculate the gradients with respect to the elements of L
    float grad_l_11 = 2 * l_11 * G_11 + 2 * G_12 * l_21; // dL/dl_11
    float grad_l_21 = 2 * l_11 * G_12 + 2 * l_21 * G_22; // dL/dl_21
    float grad_l_22 = 2 * l_22 * G_22; // dL/dl_22

    // Store the gradients back to the output gradient array
    v_L_elements[idx].x = grad_l_11;
    v_L_elements[idx].y = grad_l_21;
    v_L_elements[idx].z = grad_l_22;

    v_mean2d[idx].x = v_xy[idx].x * (0.5f * img_size.x);
    v_mean2d[idx].y = v_xy[idx].y * (0.5f * img_size.y);

}

KERNEL void project_gaussians_2d_scale_rot_backward(
    PARAM unsigned& num_points BUFFER(0),
    DEVICE const float2* means2d BUFFER(1),
    DEVICE const float2* scales2d BUFFER(2),
    DEVICE const float* rotation BUFFER(3),
    PARAM Dimensions& img_size BUFFER(4),
    DEVICE const int* radii BUFFER(5),
    DEVICE const packed_float3* conics BUFFER(6),
    DEVICE const float2* v_xy BUFFER(7),
    DEVICE const float* v_depth BUFFER(8),
    DEVICE const packed_float3* v_conic BUFFER(9),
    DEVICE packed_float3* v_cov2d BUFFER(10),
    DEVICE float2* v_mean2d BUFFER(11),
    DEVICE float2* v_scale BUFFER(12),
    DEVICE float* v_rot BUFFER(13),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) return;
    if (radii[idx] <= 0) {
        v_cov2d[idx] = packed_float3(0.f, 0.f, 0.f); v_mean2d[idx] = float2(0.f);
        v_scale[idx] = float2(0.f); v_rot[idx] = 0.f;
        return;
    }
    // get v_cov2d
    float3 covariance_gradient;
    cov2d_to_conic_vjp(conics[idx], v_conic[idx], covariance_gradient);
    v_cov2d[idx] = packed_float3(covariance_gradient);

    // get v_scale and v_rot
    // scale_rot_to_cov2d_vjp(
    //     scales2d[idx],
    //     rotation[idx],
    //     v_cov2d[idx],
    //     v_scale[idx],
    //     v_rot[idx]

    matrix2 R = rotmat2d(rotation[idx]);
    matrix2 R_g = rotmat2d_gradient(rotation[idx]);
    matrix2 S = scale_to_mat2d(scales2d[idx]);
    matrix2 M = R * S;
    matrix2 theta_g = R_g * S * transpose(M) + M * transpose(S) * transpose(R_g);

    matrix2 scale_x_g = matrix2(0.f);
    scale_x_g[0][0] = 2.f * scales2d[idx].x;
    matrix2 scale_y_g = matrix2(0.f);
    scale_y_g[1][1] = 2.f * scales2d[idx].y;

    matrix2 sigma_x_g = R * scale_x_g * transpose(R);
    matrix2 sigma_y_g = R * scale_y_g * transpose(R);

    float G_11 = v_cov2d[idx].x; // dL/dSigma_11
    float G_12 = v_cov2d[idx].y; // dL/dSigma_12, which is the same as dL/dSigma_21
    float G_22 = v_cov2d[idx].z; // dL/dSigma_22

    v_scale[idx].x = G_11 * sigma_x_g[0][0] + 2 * G_12 * sigma_x_g[0][1] + G_22 * sigma_x_g[1][1];
    v_scale[idx].y = G_11 * sigma_y_g[0][0] + 2 * G_12 * sigma_y_g[0][1] + G_22 * sigma_y_g[1][1];
    v_rot[idx] = G_11 * theta_g[0][0] + 2 * G_12 * theta_g[0][1] + G_22 * theta_g[1][1];

    v_mean2d[idx].x = v_xy[idx].x * (0.5f * img_size.x);
    v_mean2d[idx].y = v_xy[idx].y * (0.5f * img_size.y);

}CONSTANT float SH_C0 = 0.28209479177387814f;
CONSTANT float SH_C1 = 0.4886025119029199f;
CONSTANT float SH_C2[] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f};
CONSTANT float SH_C3[] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f};
CONSTANT float SH_C4[] = {
    2.5033429417967046f,
    -1.7701307697799304f,
    0.9461746957575601f,
    -0.6690465435572892f,
    0.10578554691520431f,
    -0.6690465435572892f,
    0.47308734787878004f,
    -1.7701307697799304f,
    0.6258357354491761f};

// This function is used in both host and device code
inline unsigned num_sh_bases(const unsigned degree) {
    if (degree == 0)
        return 1;
    if (degree == 1)
        return 4;
    if (degree == 2)
        return 9;
    if (degree == 3)
        return 16;
    return 25;
}

inline void sh_coeffs_to_color(
    const unsigned degree,
    const LOCAL float3& viewdir,
    DEVICE const float* coeffs,
    DEVICE float* colors
) {
    // Expects v_colors to be len 3
    // and v_coeffs to be num_bases * 3
    for (int c = 0; c < 3; ++c) {
        colors[c] = SH_C0 * coeffs[c];
    }
    if (degree < 1) {
        return;
    }

    float norm = sqrt(
        viewdir.x * viewdir.x + viewdir.y * viewdir.y + viewdir.z * viewdir.z
    );
    float x = viewdir.x / norm;
    float y = viewdir.y / norm;
    float z = viewdir.z / norm;

    float xx = x * x;
    float xy = x * y;
    float xz = x * z;
    float yy = y * y;
    float yz = y * z;
    float zz = z * z;
    // expects 3 * num_bases coefficients
    // supports up to num_bases = 25
    for (int c = 0; c < 3; ++c) {
        colors[c] += SH_C1 * (-y * coeffs[1 * 3 + c] +
                              z * coeffs[2 * 3 + c] -
                              x * coeffs[3 * 3 + c]);
        if (degree < 2) {
            continue;
        }
        colors[c] +=
            (SH_C2[0] * xy * coeffs[4 * 3 + c] +
             SH_C2[1] * yz * coeffs[5 * 3 + c] +
             SH_C2[2] * (2.f * zz - xx - yy) * coeffs[6 * 3 + c] +
             SH_C2[3] * xz * coeffs[7 * 3 + c] +
             SH_C2[4] * (xx - yy) * coeffs[8 * 3 + c]);
        if (degree < 3) {
            continue;
        }
        colors[c] +=
            (SH_C3[0] * y * (3.f * xx - yy) * coeffs[9 * 3 + c] +
             SH_C3[1] * xy * z * coeffs[10 * 3 + c] +
             SH_C3[2] * y * (4.f * zz - xx - yy) * coeffs[11 * 3 + c] +
             SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy) *
                 coeffs[12 * 3 + c] +
             SH_C3[4] * x * (4.f * zz - xx - yy) * coeffs[13 * 3 + c] +
             SH_C3[5] * z * (xx - yy) * coeffs[14 * 3 + c] +
             SH_C3[6] * x * (xx - 3.f * yy) * coeffs[15 * 3 + c]);
        if (degree < 4) {
            continue;
        }
        colors[c] +=
            (SH_C4[0] * xy * (xx - yy) * coeffs[16 * 3 + c] +
             SH_C4[1] * yz * (3.f * xx - yy) * coeffs[17 * 3 + c] +
             SH_C4[2] * xy * (7.f * zz - 1.f) * coeffs[18 * 3 + c] +
             SH_C4[3] * yz * (7.f * zz - 3.f) * coeffs[19 * 3 + c] +
             SH_C4[4] * (zz * (35.f * zz - 30.f) + 3.f) *
                 coeffs[20 * 3 + c] +
             SH_C4[5] * xz * (7.f * zz - 3.f) * coeffs[21 * 3 + c] +
             SH_C4[6] * (xx - yy) * (7.f * zz - 1.f) *
                 coeffs[22 * 3 + c] +
             SH_C4[7] * xz * (xx - 3.f * yy) * coeffs[23 * 3 + c] +
             SH_C4[8] * (xx * (xx - 3.f * yy) - yy * (3.f * xx - yy)) *
                 coeffs[24 * 3 + c]);
    }
}

inline void sh_coeffs_to_color_vjp(
    const unsigned degree,
    const LOCAL float3& viewdir,
    DEVICE const float* v_colors,
    DEVICE float* v_coeffs
) {
    // Expects v_colors to be len 3
    // and v_coeffs to be num_bases * 3
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        v_coeffs[c] = SH_C0 * v_colors[c];
    }
    if (degree < 1) {
        return;
    }

    float norm = sqrt(
        viewdir.x * viewdir.x + viewdir.y * viewdir.y + viewdir.z * viewdir.z
    );
    float x = viewdir.x / norm;
    float y = viewdir.y / norm;
    float z = viewdir.z / norm;

    float xx = x * x;
    float xy = x * y;
    float xz = x * z;
    float yy = y * y;
    float yz = y * z;
    float zz = z * z;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v1 = -SH_C1 * y;
        float v2 = SH_C1 * z;
        float v3 = -SH_C1 * x;
        v_coeffs[1 * 3 + c] = v1 * v_colors[c];
        v_coeffs[2 * 3 + c] = v2 * v_colors[c];
        v_coeffs[3 * 3 + c] = v3 * v_colors[c];
        if (degree < 2) {
            continue;
        }
        float v4 = SH_C2[0] * xy;
        float v5 = SH_C2[1] * yz;
        float v6 = SH_C2[2] * (2.f * zz - xx - yy);
        float v7 = SH_C2[3] * xz;
        float v8 = SH_C2[4] * (xx - yy);
        v_coeffs[4 * 3 + c] = v4 * v_colors[c];
        v_coeffs[5 * 3 + c] = v5 * v_colors[c];
        v_coeffs[6 * 3 + c] = v6 * v_colors[c];
        v_coeffs[7 * 3 + c] = v7 * v_colors[c];
        v_coeffs[8 * 3 + c] = v8 * v_colors[c];
        if (degree < 3) {
            continue;
        }
        float v9 = SH_C3[0] * y * (3.f * xx - yy);
        float v10 = SH_C3[1] * xy * z;
        float v11 = SH_C3[2] * y * (4.f * zz - xx - yy);
        float v12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
        float v13 = SH_C3[4] * x * (4.f * zz - xx - yy);
        float v14 = SH_C3[5] * z * (xx - yy);
        float v15 = SH_C3[6] * x * (xx - 3.f * yy);
        v_coeffs[9 * 3 + c] = v9 * v_colors[c];
        v_coeffs[10 * 3 + c] = v10 * v_colors[c];
        v_coeffs[11 * 3 + c] = v11 * v_colors[c];
        v_coeffs[12 * 3 + c] = v12 * v_colors[c];
        v_coeffs[13 * 3 + c] = v13 * v_colors[c];
        v_coeffs[14 * 3 + c] = v14 * v_colors[c];
        v_coeffs[15 * 3 + c] = v15 * v_colors[c];
        if (degree < 4) {
            continue;
        }
        float v16 = SH_C4[0] * xy * (xx - yy);
        float v17 = SH_C4[1] * yz * (3.f * xx - yy);
        float v18 = SH_C4[2] * xy * (7.f * zz - 1.f);
        float v19 = SH_C4[3] * yz * (7.f * zz - 3.f);
        float v20 = SH_C4[4] * (zz * (35.f * zz - 30.f) + 3.f);
        float v21 = SH_C4[5] * xz * (7.f * zz - 3.f);
        float v22 = SH_C4[6] * (xx - yy) * (7.f * zz - 1.f);
        float v23 = SH_C4[7] * xz * (xx - 3.f * yy);
        float v24 = SH_C4[8] * (xx * (xx - 3.f * yy) - yy * (3.f * xx - yy));
        v_coeffs[16 * 3 + c] = v16 * v_colors[c];
        v_coeffs[17 * 3 + c] = v17 * v_colors[c];
        v_coeffs[18 * 3 + c] = v18 * v_colors[c];
        v_coeffs[19 * 3 + c] = v19 * v_colors[c];
        v_coeffs[20 * 3 + c] = v20 * v_colors[c];
        v_coeffs[21 * 3 + c] = v21 * v_colors[c];
        v_coeffs[22 * 3 + c] = v22 * v_colors[c];
        v_coeffs[23 * 3 + c] = v23 * v_colors[c];
        v_coeffs[24 * 3 + c] = v24 * v_colors[c];
    }
}

KERNEL void compute_sh_forward(
    PARAM unsigned& num_points BUFFER(0),
    PARAM unsigned& degree BUFFER(1),
    PARAM unsigned& degrees_to_use BUFFER(2),
    DEVICE const packed_float3* viewdirs BUFFER(3),
    DEVICE const float* coeffs BUFFER(4),
    DEVICE float* colors BUFFER(5),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) {
        return;
    }
    const unsigned num_channels = 3;
    unsigned num_bases = num_sh_bases(degree);
    unsigned idx_sh = num_bases * num_channels * idx;
    unsigned idx_col = num_channels * idx;

    sh_coeffs_to_color(
        degrees_to_use, viewdirs[idx], &(coeffs[idx_sh]), &(colors[idx_col])
    );
}

KERNEL void compute_sh_backward(
    PARAM unsigned& num_points BUFFER(0),
    PARAM unsigned& degree BUFFER(1),
    PARAM unsigned& degrees_to_use BUFFER(2),
    DEVICE const packed_float3* viewdirs BUFFER(3),
    DEVICE const float* v_colors BUFFER(4),
    DEVICE float* v_coeffs BUFFER(5),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_points) {
        return;
    }
    const unsigned num_channels = 3;
    unsigned num_bases = num_sh_bases(degree);
    unsigned idx_sh = num_bases * num_channels * idx;
    unsigned idx_col = num_channels * idx;

    sh_coeffs_to_color_vjp(
        degrees_to_use, viewdirs[idx], &(v_colors[idx_col]), &(v_coeffs[idx_sh])
    );
}
KERNEL void compute_cov2d_bounds(
    PARAM unsigned& num_pts BUFFER(0),
    DEVICE const float* covs2d BUFFER(1),
    DEVICE float* conics BUFFER(2),
    DEVICE float* radii BUFFER(3),
    unsigned idx GRID_INDEX
) {
    if (idx >= num_pts) {
        return;
    }
    int index = idx * 3;
    float3 conic = float3(0.f);
    float radius = 0.f;
    float3 cov2d{
        (float)covs2d[index], (float)covs2d[index + 1], (float)covs2d[index + 2]
    };
    covariance_bounds(cov2d, conic, radius);
    conics[index] = conic.x;
    conics[index + 1] = conic.y;
    conics[index + 2] = conic.z;
    radii[idx] = radius;
}
