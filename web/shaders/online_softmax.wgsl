struct Uniforms { rows: u32, cols: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

var<workgroup> smax: array<f32, 256>;
var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    if (row >= u.rows) { return; }
    let base = row * u.cols;
    let tid = lid.x;

    var lm: f32 = -3.402823e+38;
    var ld: f32 = 0.0;
    for (var c = tid; c < u.cols; c = c + 256u) {
        let v = X[base + c];
        let nm = max(lm, v);
        ld = ld * exp(lm - nm) + exp(v - nm);
        lm = nm;
    }
    smax[tid] = lm;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { smax[tid] = max(smax[tid], smax[tid + s]); }
        workgroupBarrier();
    }
    let bm = smax[0];
    ssum[tid] = ld * exp(lm - bm);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { ssum[tid] = ssum[tid] + ssum[tid + s]; }
        workgroupBarrier();
    }
    let inv_d = 1.0 / ssum[0];
    for (var c = tid; c < u.cols; c = c + 256u) {
        Y[base + c] = exp(X[base + c] - bm) * inv_d;
    }
}
