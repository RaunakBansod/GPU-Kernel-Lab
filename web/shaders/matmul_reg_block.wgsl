struct Uniforms { M: u32, N: u32, K: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const TM: u32 = 4u;
const TN: u32 = 4u;

var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let cRow = wid.y * BM;
    let cCol = wid.x * BN;
    var acc: array<array<f32, 4>, 4>;
    for (var m = 0u; m < TM; m = m + 1u) {
        for (var n = 0u; n < TN; n = n + 1u) { acc[m][n] = 0.0; }
    }

    for (var bk: u32 = 0u; bk < u.K; bk = bk + BK) {
        for (var i = tid; i < BM * BK; i = i + 256u) {
            let r = i / BK;
            let c = i % BK;
            if (cRow + r < u.M && bk + c < u.K) { As[i] = A[(cRow + r) * u.K + (bk + c)]; } else { As[i] = 0.0; }
        }
        for (var i = tid; i < BK * BN; i = i + 256u) {
            let r = i / BN;
            let c = i % BN;
            if (bk + r < u.K && cCol + c < u.N) { Bs[i] = B[(bk + r) * u.N + (cCol + c)]; } else { Bs[i] = 0.0; }
        }
        workgroupBarrier();

        for (var k = 0u; k < BK; k = k + 1u) {
            var ra: array<f32, 4>;
            var rb: array<f32, 4>;
            for (var m = 0u; m < TM; m = m + 1u) { ra[m] = As[(lid.y * TM + m) * BK + k]; }
            for (var n = 0u; n < TN; n = n + 1u) { rb[n] = Bs[k * BN + lid.x * TN + n]; }
            for (var m = 0u; m < TM; m = m + 1u) {
                for (var n = 0u; n < TN; n = n + 1u) {
                    acc[m][n] = fma(ra[m], rb[n], acc[m][n]);
                }
            }
        }
        workgroupBarrier();
    }

    for (var m = 0u; m < TM; m = m + 1u) {
        let gr = cRow + lid.y * TM + m;
        for (var n = 0u; n < TN; n = n + 1u) {
            let gc = cCol + lid.x * TN + n;
            if (gr < u.M && gc < u.N) {
                C[gr * u.N + gc] = acc[m][n];
            }
        }
    }
}
