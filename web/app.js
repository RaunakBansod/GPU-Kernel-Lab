const FALLBACK_MANIFEST_URLS = [
  "./results/sm_75/t4_baseline.json",
  "../results/sm_75/t4_baseline.json",
];

let currentManifest = null;

async function loadManifest() {
  for (const url of FALLBACK_MANIFEST_URLS) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch (_) {}
  }
  return null;
}

function bottleneckClass(b) {
  if (!b) return "compute";
  if (b.includes("memory")) return "memory";
  if (b.includes("latency")) return "latency";
  return "compute";
}

function renderRoofline(manifest, family) {
  const svg = document.getElementById("roofline-svg");
  const dev = manifest.device;
  const rows = manifest.benchmarks.filter(r => family === "all" || r.family === family);
  const peakDram = dev.peak_dram_gbs;
  const peakFp32 = dev.peak_fp32_tflops * 1000;
  const peakFp16 = dev.peak_fp16_tc_tflops * 1000;

  const minX = 0.1, maxX = 500;
  const minY = 1, maxY = 100000;
  const pad = { l: 54, r: 20, t: 18, b: 34 };
  const W = 640 - pad.l - pad.r;
  const H = 320 - pad.t - pad.b;

  const sx = x => pad.l + (Math.log10(Math.max(x, minX)) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX)) * W;
  const sy = y => pad.t + H - (Math.log10(Math.max(y, minY)) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY)) * H;

  const ridge32 = peakFp32 / peakDram;
  const ridge16 = peakFp16 / peakDram;

  let out = "";
  for (const gx of [0.1, 1, 10, 100]) {
    const x = sx(gx);
    out += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${pad.t + H}" stroke="#1d283d" />`;
    out += `<text x="${x}" y="${pad.t + H + 18}" fill="#8fa1be" font-size="10" text-anchor="middle">${gx}</text>`;
  }
  for (const gy of [10, 100, 1000, 10000, 100000]) {
    const y = sy(gy);
    out += `<line x1="${pad.l}" y1="${y}" x2="${pad.l + W}" y2="${y}" stroke="#1d283d" />`;
    out += `<text x="${pad.l - 8}" y="${y + 3}" fill="#8fa1be" font-size="10" text-anchor="end">${gy >= 1000 ? (gy/1000) + "T" : gy}</text>`;
  }

  out += `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${sx(minX)},${sy(minX*peakDram)} ${sx(ridge32)},${sy(peakFp32)} ${sx(maxX)},${sy(peakFp32)}" />`;
  out += `<polyline fill="none" stroke="#34d399" stroke-dasharray="5,4" stroke-width="1.8" points="${sx(ridge32)},${sy(peakFp32)} ${sx(ridge16)},${sy(peakFp16)} ${sx(maxX)},${sy(peakFp16)}" />`;

  // Compute points and resolve label collisions with leader lines
  const pts = rows.map(r => ({
    r,
    cx: sx(r.performance.arithmetic_intensity),
    cy: sy(r.performance.gflops),
    label: r.version.split("_")[0],
    color: r.dtype === "fp16" ? "#34d399" : r.family === "sgemm" ? "#38bdf8" : "#fbbf24",
    opacity: r.provenance === "target" ? "0.7" : "1.0",
  })).sort((a, b) => a.cy - b.cy || a.cx - b.cx);

  const placed = [];
  const offsets = [
    [10, 3, "start"],
    [10, -10, "start"],
    [10, 14, "start"],
    [-10, 3, "end"],
    [-10, -10, "end"],
    [-10, 14, "end"],
    [22, -16, "start"],
    [22, 18, "start"],
    [-22, -16, "end"],
    [-22, 18, "end"],
  ];

  for (const pt of pts) {
    let best = { x: pt.cx + 10, y: pt.cy + 3, anchor: "start" };
    for (const [dx, dy, anchor] of offsets) {
      const lx = pt.cx + dx;
      const ly = pt.cy + dy;
      if (lx < pad.l + 4 || lx > pad.l + W - 18 || ly < pad.t + 10 || ly > pad.t + H - 4) continue;
      const collides = placed.some(b => Math.abs(lx - b.x) < 28 && Math.abs(ly - b.y) < 12);
      if (!collides) {
        best = { x: lx, y: ly, anchor };
        break;
      }
    }
    placed.push(best);
    const dist = Math.hypot(best.x - pt.cx, best.y - pt.cy);
    if (dist > 13) {
      out += `<line x1="${pt.cx}" y1="${pt.cy}" x2="${best.x}" y2="${best.y - 3}" stroke="#475569" stroke-width="1" />`;
    }
    out += `<circle cx="${pt.cx}" cy="${pt.cy}" r="5" fill="${pt.color}" fill-opacity="${pt.opacity}" stroke="#0b0f17" stroke-width="1.5"><title>${pt.r.family}/${pt.r.version} (${pt.r.provenance || "measured"}): ${pt.r.performance.gflops} GFLOP/s @ AI=${pt.r.performance.arithmetic_intensity}</title></circle>`;
    out += `<text x="${best.x}" y="${best.y}" fill="#e2e8f0" font-size="10" text-anchor="${best.anchor}">${pt.label}</text>`;
  }
  svg.innerHTML = out;
}

function renderTable(manifest, family) {
  const tbody = document.getElementById("cuda-tbody");
  const rows = manifest.benchmarks.filter(r => family === "all" || r.family === family);
  tbody.innerHTML = rows.map(r => {
    const b = r.roofline ? r.roofline.bottleneck : "compute-bound";
    const prov = r.provenance || "measured";
    const provClass = prov === "measured" ? "pass" : "target";
    return `<tr>
      <td>${r.family}</td>
      <td>${r.version}</td>
      <td><span class="pill ${provClass}">${prov}</span></td>
      <td>${r.shape}</td>
      <td>${r.timing.median_ms.toFixed(2)}</td>
      <td>${r.performance.gflops.toLocaleString()}</td>
      <td>${r.performance.dram_gbs.toFixed(1)}</td>
      <td>${r.performance.pct_of_reference.toFixed(1)}%</td>
      <td>${r.resources.registers_per_thread}r / ${(r.resources.shared_mem_bytes/1024).toFixed(1)}KB</td>
      <td>${r.resources.achieved_occupancy_pct.toFixed(1)}%</td>
      <td>${r.resources.top_stall_reason}</td>
      <td><span class="pill ${bottleneckClass(b)}">${b}</span></td>
    </tr>`;
  }).join("");
}

function renderAll(manifest) {
  currentManifest = manifest;
  const dev = manifest.device;
  document.getElementById("device-badge").textContent = `${dev.name} (${dev.arch}) · ${dev.peak_dram_gbs} GB/s`;
  const filter = document.getElementById("family-filter").value;
  renderRoofline(manifest, filter);
  renderTable(manifest, filter);
}

async function initWebGPUStatus() {
  const badge = document.getElementById("webgpu-badge");
  if (!navigator.gpu) {
    badge.textContent = "WebGPU: Unavailable";
    document.getElementById("run-webgpu-btn").disabled = true;
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    badge.textContent = "WebGPU: No Adapter";
    document.getElementById("run-webgpu-btn").disabled = true;
    return;
  }
  const ts = adapter.features.has("timestamp-query") ? "GPU Timestamps" : "Wall-Clock";
  badge.textContent = `WebGPU Ready (${ts})`;
}

async function timedDispatch(device, hasTs, pipeline, bg, gx, gy = 1) {
  let querySet = null, resolveBuf = null, readTsBuf = null;
  try {
    const enc = device.createCommandEncoder();
    let passDesc = {};
    if (hasTs) {
      querySet = device.createQuerySet({ type: "timestamp", count: 2 });
      resolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      readTsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      passDesc = { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } };
    }
    const t0 = performance.now();
    const pass = enc.beginComputePass(passDesc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy);
    pass.end();
    if (hasTs) {
      enc.resolveQuerySet(querySet, 0, 2, resolveBuf, 0);
      enc.copyBufferToBuffer(resolveBuf, 0, readTsBuf, 0, 16);
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const wallMs = performance.now() - t0;

    if (hasTs) {
      await readTsBuf.mapAsync(GPUMapMode.READ);
      const ts = new BigUint64Array(readTsBuf.getMappedRange().slice(0));
      readTsBuf.unmap();
      const gpuMs = Number(ts[1] - ts[0]) / 1e6;
      if (gpuMs > 0) return gpuMs;
    }
    return wallMs;
  } finally {
    if (querySet) querySet.destroy();
    if (resolveBuf) resolveBuf.destroy();
    if (readTsBuf) readTsBuf.destroy();
  }
}

async function runWgslMatmul(device, hasTs, shaderUrl, N, workgroupDiv) {
  const code = await (await fetch(shaderUrl)).text();
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });

  const count = N * N;
  const A = new Float32Array(count);
  const B = new Float32Array(count);
  for (let i = 0; i < count; i++) { A[i] = ((i % 13) - 6) * 0.1; B[i] = ((i % 7) - 3) * 0.1; }

  const mkBuf = (arr, usage) => {
    const b = device.createBuffer({ size: arr.byteLength, usage, mappedAtCreation: true });
    new Float32Array(b.getMappedRange()).set(arr);
    b.unmap();
    return b;
  };
  const uBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uBuf, 0, new Uint32Array([N, N, N, 0]));
  const aBuf = mkBuf(A, GPUBufferUsage.STORAGE);
  const bBuf = mkBuf(B, GPUBufferUsage.STORAGE);
  const cBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  try {
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });
    const gx = Math.ceil(N / workgroupDiv);
    await timedDispatch(device, hasTs, pipeline, bg, gx, gx); // warmup
    const times = [];
    for (let r = 0; r < 5; r++) times.push(await timedDispatch(device, hasTs, pipeline, bg, gx, gx));
    times.sort((a, b) => a - b);

    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(cBuf, 0, readBuf, 0, count * 4);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    let maxErr = 0;
    for (let col = 0; col < Math.min(N, 16); col++) {
      let ref = 0;
      for (let k = 0; k < N; k++) ref += A[k] * B[k * N + col];
      maxErr = Math.max(maxErr, Math.abs(out[col] - ref));
    }
    const medianMs = times[2];
    const gflops = (2 * N * N * N) / (medianMs * 1e6);
    return { medianMs, metric: `${gflops.toFixed(1)} GFLOP/s`, raw: gflops, passed: maxErr < 1e-3 };
  } finally {
    uBuf.destroy(); aBuf.destroy(); bBuf.destroy(); cBuf.destroy(); readBuf.destroy();
  }
}

async function runWgslSoftmax(device, hasTs, N) {
  const code = await (await fetch("./shaders/online_softmax.wgsl")).text();
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });

  const rows = N, cols = N, count = rows * cols;
  const X = new Float32Array(count);
  for (let i = 0; i < count; i++) X[i] = ((i % 19) - 9) * 0.25;

  const uBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uBuf, 0, new Uint32Array([rows, cols, 0, 0]));
  const xBuf = device.createBuffer({ size: X.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Float32Array(xBuf.getMappedRange()).set(X);
  xBuf.unmap();
  const yBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: cols * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  try {
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
      ],
    });
    await timedDispatch(device, hasTs, pipeline, bg, rows, 1);
    const times = [];
    for (let r = 0; r < 5; r++) times.push(await timedDispatch(device, hasTs, pipeline, bg, rows, 1));
    times.sort((a, b) => a - b);

    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(yBuf, 0, readBuf, 0, cols * 4);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const row0 = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    let sum = 0;
    for (let c = 0; c < cols; c++) sum += row0[c];
    const medianMs = times[2];
    const gbs = (2 * count * 4) / (medianMs * 1e6);
    return { medianMs, metric: `${gbs.toFixed(1)} GB/s`, raw: null, passed: Math.abs(sum - 1.0) < 1e-4 };
  } finally {
    uBuf.destroy(); xBuf.destroy(); yBuf.destroy(); readBuf.destroy();
  }
}

document.getElementById("run-webgpu-btn").addEventListener("click", async () => {
  const status = document.getElementById("webgpu-status");
  const tbody = document.getElementById("webgpu-tbody");
  const N = parseInt(document.getElementById("webgpu-size").value, 10);
  status.textContent = "Initializing GPU…";

  const adapter = await navigator.gpu.requestAdapter();
  let hasTs = adapter.features.has("timestamp-query");
  let device;
  try {
    device = await adapter.requestDevice({ requiredFeatures: hasTs ? ["timestamp-query"] : [] });
  } catch (_) {
    hasTs = false;
    device = await adapter.requestDevice();
  }

  const suite = [
    { name: "WGSL MatMul Naive", url: "./shaders/matmul_naive.wgsl", div: 16 },
    { name: "WGSL MatMul Tiled (16×16)", url: "./shaders/matmul_tiled.wgsl", div: 16 },
    { name: "WGSL MatMul 4×4 Reg-Blocked", url: "./shaders/matmul_reg_block.wgsl", div: 64 },
  ];

  try {
    const results = [];
    for (const s of suite) {
      status.textContent = `Running ${s.name}…`;
      const res = await runWgslMatmul(device, hasTs, s.url, N, s.div);
      results.push({ ...s, ...res });
    }
    status.textContent = "Running WGSL Online Softmax…";
    const smRes = await runWgslSoftmax(device, hasTs, N);
    results.push({ name: "WGSL Online Softmax", ...smRes });

    const baseGf = results[0].raw;
    tbody.innerHTML = results.map(r => `<tr>
      <td>${r.name}</td>
      <td>${r.medianMs.toFixed(2)}</td>
      <td>${r.metric}</td>
      <td>${r.raw ? (r.raw / baseGf).toFixed(1) + "×" : "—"}</td>
      <td><span class="pill pass">${r.passed ? "PASS" : "FAIL"}</span></td>
    </tr>`).join("");
    status.textContent = `Done (${hasTs ? "GPU Timestamps" : "Wall-Clock"})`;
  } finally {
    device.destroy();
  }
});

document.getElementById("family-filter").addEventListener("change", () => {
  if (currentManifest) renderAll(currentManifest);
});

document.getElementById("json-upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  renderAll(JSON.parse(await file.text()));
});

(async () => {
  initWebGPUStatus();
  const manifest = await loadManifest();
  if (manifest) renderAll(manifest);
})();
