struct Uniforms { M: u32, N: u32, K: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= u.M || col >= u.N) { return; }
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < u.K; k = k + 1u) {
        acc = fma(A[row * u.K + k], B[k * u.N + col], acc);
    }
    C[row * u.N + col] = acc;
}
