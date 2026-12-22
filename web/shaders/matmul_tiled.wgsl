struct Uniforms { M: u32, N: u32, K: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

const TILE: u32 = 16u;
var<workgroup> As: array<array<f32, 16>, 16>;
var<workgroup> Bs: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    let tiles = (u.K + TILE - 1u) / TILE;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let aCol = t * TILE + lid.x;
        let bRow = t * TILE + lid.y;
        if (row < u.M && aCol < u.K) { As[lid.y][lid.x] = A[row * u.K + aCol]; } else { As[lid.y][lid.x] = 0.0; }
        if (bRow < u.K && col < u.N) { Bs[lid.y][lid.x] = B[bRow * u.N + col]; } else { Bs[lid.y][lid.x] = 0.0; }
        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 1u) {
            acc = fma(As[lid.y][k], Bs[k][lid.x], acc);
        }
        workgroupBarrier();
    }
    if (row < u.M && col < u.N) {
        C[row * u.N + col] = acc;
    }
}
