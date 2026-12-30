// All site copy lives here. Edit text in both `en` and `zh`.
// Every number below comes from a measured run on an RTX 3070 (see FINDINGS.md / docs/baselines).

window.SITE = {
  email: "mingxuan.teng@alumni.utoronto.ca",
  github: "https://github.com/AlveinTeng",
  repo: "https://github.com/AlveinTeng/GaussForge",
};

const CODE = {
  lod: `// projectOneGaussian — LOD tiers inside the CUDA projection
float tx, ty, tz;
if (!transformMeanWorldToView(mx, my, mz, view, &tx, &ty, &tz)) return false;
const float depth = -tz;                 // OpenGL: visible iff tz < 0

float cov3D[6];
if (lodEnabled) {
  if (depth > lodDropDepth) return false; // tier 3: too far, cull
  if (depth > lodFarDepth) {              // tier 2: isotropic approximation
    const float s = fmaxf(sx, fmaxf(sy, sz));
    computeCov3D_axisAligned(s, s, s, cov3D);
    opacity *= 0.85f;
  } else {
    computeCov3D(sx, sy, sz, qw, qx, qy, qz, cov3D); // Σ = R S² Rᵀ
  }
}

float conic[3], radius;
if (!computeCov2D(cov3D, mx, my, mz, view, fx, fy, conic, &radius))
  return false;                          // Σ₂ = J W Σ Wᵀ Jᵀ
if (lodEnabled && radius < lodMinRadiusPx)
  return false;                          // tier 1: sub-pixel, drop`,

  cov: `// Σ = R S² Rᵀ  via  M = R·S,  Σ = M Mᵀ   (out6 = xx,xy,xz,yy,yz,zz)
__host__ __device__ void computeCov3D(float sx, float sy, float sz,
                                     float qw, float qx, float qy, float qz,
                                     float out6[6]) {
  const Mat3 R = quatToMat3(qw, qx, qy, qz);
  // columns of M = R * diag(sx, sy, sz)
  const float c0x = R.m[0]*sx, c0y = R.m[3]*sx, c0z = R.m[6]*sx;
  const float c1x = R.m[1]*sy, c1y = R.m[4]*sy, c1z = R.m[7]*sy;
  const float c2x = R.m[2]*sz, c2y = R.m[5]*sz, c2z = R.m[8]*sz;
  out6[0] = c0x*c0x + c1x*c1x + c2x*c2x;   // xx
  out6[1] = c0x*c0y + c1x*c1y + c2x*c2y;   // xy
  out6[2] = c0x*c0z + c1x*c1z + c2x*c2z;   // xz
  out6[3] = c0y*c0y + c1y*c1y + c2y*c2y;   // yy
  out6[4] = c0y*c0z + c1y*c1z + c2y*c2z;   // yz
  out6[5] = c0z*c0z + c1z*c1z + c2z*c2z;   // zz
}`,

  shadow: `// CUDA shadow ray: one thread per Gaussian, march toward the light
__device__ bool hitSphere(Vec3 o, Vec3 d, float tmax, Vec3 c, float r) {
  const Vec3 oc = sub3(o, c);
  const float b = dot3(oc, d);
  const float disc = b*b - (dot3(oc, oc) - r*r);
  if (disc < 0.0f) return false;
  const float s = sqrtf(disc);
  float t = -b - s;
  if (t < 1e-3f) t = -b + s;
  return t > 1e-3f && t < tmax;
}

__global__ void shadowNaiveKernel(const Vec3* means, const float* radii,
                                  Vec3 light, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Vec3 toL = sub3(light, means[i]);
  const float dist = length3(toL);
  const Vec3 d = {toL.x / dist, toL.y / dist, toL.z / dist};
  const float selfR = radii[i] * 1.05f;   // start outside own sphere: no acne
  const Vec3 origin = {means[i].x + d.x*selfR, means[i].y + d.y*selfR,
                       means[i].z + d.z*selfR};
  const float tmax = dist - selfR;
  for (int j = 0; j < n; ++j)
    if (j != i && hitSphere(origin, d, tmax, means[j], radii[j] * 0.85f)) {
      out[i] = 0.15f; return;            // occluded (+ ambient leak)
    }
  out[i] = 1.0f;
}`,

  cull: `// Block-level Kogge-Stone scan → exclusive local offsets + block sums
__global__ void scanKernel(unsigned* flags, unsigned* prefixSum,
                           unsigned* blockSums, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int tid = threadIdx.x;
  const int value = i >= n ? 0 : flags[i];
  __shared__ unsigned s[256];
  s[tid] = value;
  __syncthreads();
  for (int stride = 1; stride < blockDim.x; stride *= 2) {
    const int add = tid >= stride ? s[tid - stride] : 0;
    __syncthreads();
    s[tid] += add;
    __syncthreads();
  }
  if (i < n) prefixSum[i] = s[tid] - value;        // inclusive → exclusive
  if (tid == blockDim.x - 1 || i == n - 1) blockSums[blockIdx.x] = s[tid];
}

// visible ids land densely packed → one instanced draw
__global__ void scatterKernel(unsigned* blockOffset, unsigned* localOffsets,
                              unsigned* out, unsigned* flags, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n && flags[idx] == 1u)
    out[blockOffset[blockIdx.x] + localOffsets[idx]] = idx;
}`,
};

window.CONTENT = {
  en: {
    nav: { project: "GaussForge", bench: "Benchmarks", labs: "GPU Lab", about: "About", contact: "Contact" },
    hero: {
      eyebrow: "// ai infrastructure · gpu kernels · performance",
      lead: "I am obsessed with technology, and with making what I learn cross over. Graphics, GPU kernels, and systems stay separate until I can pull them together, build the thing, and watch it run.",
      cta1: "Explore GaussForge",
      cta2: "Résumé",
      hint: "drag to orbit · hover to stir the splats · press L to toggle LOD · this background is a live Gaussian splat renderer",
    },
    stats: [
      { value: 71, decimals: 0, suffix: "×", label: "GPU compact and depth sort vs CPU baseline" },
      { value: 4.0, decimals: 1, suffix: " ms", label: "CUDA projection of a multi-million Gaussian scene" },
      { value: 26, decimals: 0, suffix: "%", label: "sorting workload reduced by LOD" },
      { value: 3.9, decimals: 1, suffix: "×", label: "CUDA frustum culling vs the CPU path" },
    ],
    terminal: {
      title: "psst — this shell actually works, try it:",
      welcome: [
        "Welcome. This is an interactive shell — type <b>help</b>, or click a command below.",
        "Try: <b>gaussforge</b> · <b>bench</b> · <b>lod</b> · <b>hire</b>",
      ],
      help: [
        "<b>whoami</b>      who is this",
        "<b>gaussforge</b>  the flagship project",
        "<b>bench</b>       measured speedups",
        "<b>labs</b>        GPU experiment notebook",
        "<b>stack</b>       tools I use",
        "<b>lod</b>         toggle LOD on the background renderer",
        "<b>nvidia-smi</b>  my GPU",
        "<b>contact</b>     get in touch",
        "<b>clear</b>       clear screen",
      ],
      whoami: [
        "Mingxuan Teng — Software Engineer.",
        "Focus: AI infrastructure, GPU kernels, and performance.",
      ],
      gaussforge: [
        "GaussForge — realtime 3D Gaussian Splatting renderer (C++, CUDA, OpenGL)",
        "  ├─ game-engine design: realtime shadows and LOD",
        "  ├─ CUDA projection about 4.0 ms",
        "  ├─ GPU compact and depth sort 3.56 ms vs CPU baseline 253 ms (71×)",
        "  ├─ LOD reduces the sorting workload by 26%",
        "  └─ CUDA frustum culling 3.9× the CPU path",
        "→ scrolling you there…",
      ],
      bench: [
        "depth sort    CPU baseline 253 ms │ GPU 3.56 ms   71×",
        "frustum cull  CPU │ CUDA   3.9×",
        "LOD           sorting workload reduced by 26%",
        "tiled GEMM    N=2048 naive 12.85 ms │ tile16 9.36 ms  1.37×  1836 GFLOPS",
        "coalescing    stride 1 20.06 µs │ stride 32 223.65 µs  11.1×",
        "histogram     privatized 0.760 ms │ +coarsening 0.196 ms  3.9×",
        "divergence    %2 0.108 ms │ /32 0.057 ms  1.9×",
      ],
      labs: "Opening the GPU lab notebook…",
      stack: [
        "lang     C++ · CUDA · C#",
        "gpu      CUDA kernels · Nsight Compute · Nsight Systems · profiling · multithreaded programming",
        "tools    Git · CMake",
      ],
      lodOn: "LOD → ON  (sub-pixel splats dropped; watch the HUD)",
      lodOff: "LOD → OFF (full quality)",
      contact: "Scrolling to contact…",
      hire: [
        "[sudo] checking candidate…",
        "  ✓ writes CUDA   ✓ reads ncu reports   ✓ ships demos on deadline",
        "Access granted. Email is at the bottom of the page :)",
      ],
      notFound: "command not found: {cmd} — try <b>help</b>",
      smi: [
        "+---------------------------------------------------------+",
        "| GPU  Name             | Bus  | SMs | Mem    | Arch       |",
        "|   0  RTX 3070         | 01:00| 46  | 8 GB   | Ampere sm_86|",
        "+---------------------------------------------------------+",
        "| Processes:  gaussforge   cuda+gl                       |",
        "+---------------------------------------------------------+",
      ],
    },
    gf: {
      kicker: "Selected project",
      sub: "A realtime 3D Gaussian Splatting renderer in C++, CUDA, and OpenGL. It applies game-engine design approaches and solutions to implement realtime shadows and LOD. CUDA projection of a multi-million Gaussian scene takes about 4.0 ms. GPU compact and depth sort takes 3.56 ms, 71× the CPU baseline of 253 ms. Applying LOD reduces the sorting workload by 26%, and CUDA frustum culling is 3.9× the CPU path.",
      tags: ["C++", "CUDA", "OpenGL", "3D Gaussian Splatting", "Nsight"],
      videoFallback: "demo video → drop assets/demo.mp4",
      pipelineTitle: "Per-frame pipeline",
      compareTitle: "A / B — drag to compare",
      codeTitle: "Kernels worth reading",
      pillars: [
        { n: "01", t: "CUDA projection", d: "Projects each Gaussian on the GPU and evaluates view-dependent color. OpenGL then blends the resulting ellipses from far to near.", m: "4.0 ms" },
        { n: "02", t: "Distance LOD", d: "Approximates or drops splats with little screen contribution, so fewer splats enter the depth sort. The compare view marks dropped splats; the rendered scene stays close to the full path.", m: "26% less sorting workload" },
        { n: "03", t: "Realtime shadows", d: "Lights the scene with a movable source. Shadow Map and CUDA shadow rays use the same proxies, so the two paths can be compared on one view.", m: "Shadow Map · CUDA ray" },
        { n: "04", t: "CUDA visibility", d: "Culls instances outside the view frustum and compact-scans the visible set. The CUDA path returns the same visible IDs as the CPU path.", m: "3.9× the CPU path" },
      ],
      pipeline: [
        { t: "3DGS .ply", s: "means · scales · quats · SH₃ · α" },
        { t: "SoA upload", s: "once per scene" },
        { t: "CUDA project", s: "Σ, Jacobian, SH, LOD" },
        { t: "GPU depth sort", s: "far → near" },
        { t: "GL α-blend", s: "instanced conic quads" },
      ],
      pipelineSide: "Shadow Map │ CUDA ray → per-splat light factor",
      compares: [
        { a: "LOD OFF", b: "LOD ON · dropped marked", ia: "assets/shots/lod_off.png?v=2", ib: "assets/shots/lod_on.png?v=2" },
        { a: "Shadow OFF", b: "Shadow ON", ia: "assets/shots/shadow_off.png?v=2", ib: "assets/shots/shadow_cuda.png?v=2" },
      ],
      shotMissing: "screenshot pending",
      tabs: [
        { id: "lod", label: "LOD tiers" },
        { id: "cov", label: "Σ = R S² Rᵀ" },
        { id: "shadow", label: "shadow ray" },
        { id: "cull", label: "cull + compact" },
      ],
    },
    bench: {
      kicker: "Measured, not claimed",
      title: "Benchmarks",
      sub: "Measured on an RTX 3070. CUDA times use CUDA events unless noted. The CPU sort figure is the host baseline only.",
      groups: [
        { t: "Depth sort · GPU vs CPU baseline", unit: "ms", rows: [["CPU baseline", 253.47], ["GPU compact + sort", 3.56]], note: "Same projected frame. GPU time includes compact, key build, sort, gather, and device sync. CPU time is the host sort only." },
        { t: "Shadows · Shadow Map and CUDA ray", unit: "ms", ab: true, rows: [["Shadow Map (GL + readback)", 138.1], ["CUDA grid march", 21.3]], note: "Same camera and proxies. These timings are not the same scope: Shadow Map time includes host depth readback and sampling." },
        { t: "Frustum cull · CPU vs CUDA", unit: "ms", rows: [["CPU", 0.430], ["CUDA scan-compact", 0.109]], note: "Release measurement. The CUDA path returns the same visible IDs as the CPU path." },
        { t: "Shadows · small-scene baseline", unit: "ms", ab: true, rows: [["Shadow Map (GL + readback)", 1.521], ["CUDA ray (naive O(N²))", 0.298]], note: "Small-scene average. The naive ray is the baseline path; larger scenes use the grid march." },
        { t: "GEMM · N = 2048", unit: "ms", rows: [["naive", 12.85], ["tile 32", 10.35], ["tile 16", 9.36]], note: "Tile 16 wins: 6 blocks/SM vs 1 for tile 32." },
        { t: "Memory coalescing · copy", unit: "µs", rows: [["stride 32", 223.65], ["stride 1", 20.06]], note: "ncu: 88% excessive sectors at stride 32." },
        { t: "Histogram · 16M bytes", unit: "ms", rows: [["shared privatized", 0.76], ["+ thread coarsening", 0.196]], note: "4× fewer blocks amortize merge cost." },
        { t: "Warp divergence", unit: "ms", rows: [["tid % 2 branch", 0.108], ["tid / 32 branch", 0.057]], note: "Same work; half the warp replays." },
      ],
    },
    labs: {
      kicker: "GPU lab notebook",
      title: "Experiments, profiled",
      sub: "Each experiment records the observation, the change, and the measured result. Partial and negative results are kept.",
      items: [
        { k: "COALESCING", t: "Why stride kills bandwidth", m: "334 → 37 GB/s", d: "Swept access stride on a copy kernel. Nsight Compute showed 8× more L1 sectors and 8× DRAM bytes at stride 32 for the same useful data.", tool: "ncu" },
        { k: "OCCUPANCY", t: "100% occupancy, slower kernel", m: "2.18 → 1.29 ms", d: "More live values per thread raised registers and cut occupancy to 67%, yet ran 1.7× faster: ILP hid latency better than extra warps.", tool: "ncu · events" },
        { k: "GEMM", t: "Tiling, and the shift it causes", m: "1,836 GFLOPS", d: "Shared-memory tiling cut global loads by T; the bottleneck moved from LG to MIO throttle. A float4 fill experiment reduced MIO stalls but not runtime, so it was recorded as a partial win.", tool: "ncu · nsys" },
        { k: "PROFILING", t: "Fix the measurement first", m: "98 s → 0.66 s span", d: "Host -O0 and an in-window CPU reference were hiding the GPU. Scoped cudaProfilerStart/Stop until the trace was 88% kernel time, then profiled.", tool: "nsys" },
        { k: "HISTOGRAM", t: "Privatization + coarsening", m: "3.9×", d: "Privatization alone tied on uniform data. Coarsening 4 elements per thread amortized init/merge per block and delivered the win.", tool: "events" },
        { k: "REDUCTION · SCAN", t: "From tree to warp shuffle", m: "→ powers the cull", d: "Divergent tree → contiguous tree → __shfl_down_sync. Exclusive scan + scatter compaction later became GaussForge's visibility pass.", tool: "PMPP ch.10–11" },
      ],
    },
    about: {
      kicker: "About",
      title: "Hi, I'm Alvein.",
      paras: [
        "I am a software engineer focused on <b>AI infrastructure, GPU kernels, and performance</b>. I hold a B.Sc. in Computer Science from the University of Toronto, with minors in Mathematics and Statistics.",
        "Research with Joshua Speagle, Jimmy Ba, and Raquel Urtasun; nominated in 2019 to a National University of Singapore research program.",
        "Selected work includes a realtime 3D Gaussian Splatting renderer in C++, CUDA, and OpenGL, and a C++ rendering engine. Professional experience covers an AI-driven UI platform and C++ rendering infrastructure.",
      ],
      stack: [
        { t: "Languages", items: ["C++", "CUDA", "C#"] },
        { t: "GPU & Performance", items: ["CUDA kernels", "Nsight Compute", "Nsight Systems", "profiling", "multithreaded programming"] },
        { t: "Tools", items: ["Git", "CMake"] },
      ],
      more: [
        { t: "Open source", d: "Active in AI infrastructure open-source contribution and community discussion. Contributed repositories span the AI infrastructure stack, including compilers, CUDA libraries, and inference kernels. Several pull requests have been merged.", tag: "merged PRs", links: [
          { href: "https://github.com/llvm/llvm-project/pull/253516", t: "LLVM #253516", d: "llvm-project" },
          { href: "https://github.com/llvm/llvm-project/pull/253523", t: "LLVM #253523", d: "llvm-project" },
          { href: "https://github.com/NVIDIA/cccl/pull/12943", t: "CCCL #12943", d: "NVIDIA CCCL" },
          { href: "https://github.com/fla-org/flash-linear-attention/pull/2286", t: "FLA #2286", d: "flash-linear-attention" },
        ] },
        { t: "PMPP exercises", d: "Worked CUDA exercises from Programming Massively Parallel Processors, covering memory access, performance, histogram, and reduction.", tag: "CUDA" },
      ],
    },
    contact: {
      kicker: "Contact",
      title: "Lets <span class='grad'>Coding</span>!",
    },
    footer: { built: "background = live splat renderer" },
    palette: {
      placeholder: "Type a command…",
      cmds: [
        ["Go to GaussForge", "#gaussforge"],
        ["Go to Benchmarks", "#bench"],
        ["Go to GPU Lab", "#labs"],
        ["Go to About", "#about"],
        ["Go to Contact", "#contact"],
        ["Toggle LOD on background", "@lod"],
        ["Switch language", "@lang"],
        ["Copy email", "@email"],
        ["Open GitHub", "@github"],
      ],
    },
    toast: { copied: "Email copied", lodOn: "LOD ON", lodOff: "LOD OFF" },
  },

  zh: {
    nav: { project: "GaussForge", bench: "性能数据", labs: "GPU 实验", about: "关于我", contact: "联系" },
    hero: {
      eyebrow: "// ai 基础设施 · gpu kernel · 性能",
      lead: "我对技术很狂热，也痴迷于把学到的东西交叉起来，融会贯通。图形、GPU kernel 和系统原本是分开的，我要把它们放进同一个项目，做成真正跑得起来的东西。",
      cta1: "查看 GaussForge",
      cta2: "简历",
      hint: "拖动旋转视角 · 悬停拨动 splat · 按 L 开关 LOD · 背景是实时 splat 渲染",
    },
    stats: [
      { value: 71, decimals: 0, suffix: "×", label: "GPU 压缩与深度排序，对比 CPU 基线" },
      { value: 4.0, decimals: 1, suffix: " ms", label: "数百万高斯的 CUDA 投影" },
      { value: 26, decimals: 0, suffix: "%", label: "LOD 后，待排序规模下降" },
      { value: 3.9, decimals: 1, suffix: "×", label: "CUDA 视锥剔除相对 CPU 的加速" },
    ],
    terminal: {
      title: "这个终端可以输入命令，试一下：",
      welcome: [
        "这是一个可以交互的终端。输入 <b>help</b>，或者点下面的命令。",
        "可以先试：<b>gaussforge</b> · <b>bench</b> · <b>lod</b> · <b>hire</b>",
      ],
      help: [
        "<b>whoami</b>      我是谁",
        "<b>gaussforge</b>  代表项目",
        "<b>bench</b>       实测数据",
        "<b>labs</b>        GPU 实验笔记",
        "<b>stack</b>       技术栈",
        "<b>lod</b>         开关背景里的 LOD",
        "<b>nvidia-smi</b>  显卡信息",
        "<b>contact</b>     联系方式",
        "<b>clear</b>       清屏",
      ],
      whoami: [
        "Mingxuan Teng，软件工程师。",
        "方向是 AI 基础设施、GPU Kernel 与性能。",
      ],
      gaussforge: [
        "GaussForge：基于 C++、CUDA 与 OpenGL 的实时 3D Gaussian Splatting 渲染器",
        "  ├─ 结合游戏引擎的设计思路，实现实时阴影与 LOD",
        "  ├─ CUDA 投影约 4.0 ms",
        "  ├─ GPU 压缩与深度排序 3.56 ms，CPU 基线 253 ms，提升 71 倍",
        "  ├─ LOD 使待排序规模下降 26%",
        "  └─ CUDA 视锥剔除相对 CPU 提升 3.9 倍",
        "正在前往项目介绍…",
      ],
      bench: [
        "深度排序   CPU 基线 253 ms │ GPU 3.56 ms   71×",
        "视锥剔除   CPU │ CUDA   3.9×",
        "LOD        待排序规模下降 26%",
        "分块 GEMM  N=2048 朴素 12.85 ms │ tile16 9.36 ms  1.37×  1836 GFLOPS",
        "访存合并   stride 1 20.06 µs │ stride 32 223.65 µs  11.1×",
        "直方图     私有化 0.760 ms │ 再加粗化 0.196 ms  3.9×",
        "分支发散   %2 0.108 ms │ /32 0.057 ms  1.9×",
      ],
      labs: "正在打开 GPU 实验笔记…",
      stack: [
        "语言     C++ · CUDA · C#",
        "GPU      CUDA kernel · Nsight Compute · Nsight Systems · 性能分析 · 多线程编程",
        "工具     Git · CMake",
      ],
      lodOn: "LOD 已打开。屏幕上过小的 splat 不再绘制，可看 HUD。",
      lodOff: "LOD 已关闭，按完整精度绘制。",
      contact: "正在前往联系方式…",
      hire: [
        "[sudo] 正在核对…",
        "  ✓ 能写 CUDA   ✓ 能读 ncu 报告   ✓ 能按期交出演示",
        "通过。邮箱在页面底部。",
      ],
      notFound: "没有这个命令：{cmd}。输入 <b>help</b> 查看可用命令。",
      smi: [
        "+---------------------------------------------------------+",
        "| GPU  Name             | Bus  | SMs | Mem    | Arch       |",
        "|   0  RTX 3070         | 01:00| 46  | 8 GB   | Ampere sm_86|",
        "+---------------------------------------------------------+",
        "| Processes:  gaussforge   cuda+gl                       |",
        "+---------------------------------------------------------+",
      ],
    },
    gf: {
      kicker: "代表项目",
      sub: "基于 C++、CUDA 与 OpenGL 的实时 3D Gaussian Splatting 渲染器。结合游戏引擎的设计思路与解决方案，实现实时阴影与 LOD。数百万高斯的 CUDA 投影约 4.0 ms。GPU 压缩与深度排序耗时 3.56 ms，相对 CPU 基线水平的 253 ms 提升 71 倍。LOD 技术的应用使待排序规模下降 26%，CUDA 视锥剔除相对 CPU 提升 3.9 倍。",
      tags: ["C++", "CUDA", "OpenGL", "3D Gaussian Splatting", "Nsight"],
      videoFallback: "演示视频尚未放入 assets/demo.mp4",
      pipelineTitle: "每一帧怎么画出来",
      compareTitle: "左右拖动，对比开关前后",
      codeTitle: "几段核心 kernel",
      pillars: [
        { n: "01", t: "CUDA 投影", d: "每个高斯都在 GPU 上投影，并算出随视角变化的颜色。OpenGL 再按从远到近的顺序，把这些椭圆混合到画面上。", m: "4.0 ms" },
        { n: "02", t: "距离 LOD", d: "屏幕上贡献很小的 splat 会被近似或丢掉，进入深度排序的数量随之减少。对比图会标出被丢掉的 splat，画面和关闭 LOD 时接近。", m: "待排序规模下降 26%" },
        { n: "03", t: "实时阴影", d: "场景由可移动的光源照亮。Shadow Map 和 CUDA 阴影射线使用同一套代理体，可以在同一视角下对照两种做法。", m: "Shadow Map · CUDA 射线" },
        { n: "04", t: "CUDA 可见性", d: "先去掉视锥外的实例，再把仍可见的实例收集起来。CUDA 路径和 CPU 路径得到的可见编号一致。", m: "相对 CPU 提升 3.9 倍" },
      ],
      pipeline: [
        { t: "3DGS .ply", s: "位置 · 尺度 · 旋转 · SH₃ · 不透明度" },
        { t: "SoA 上传", s: "每个场景只传一次" },
        { t: "CUDA 投影", s: "协方差、雅可比、SH、LOD" },
        { t: "GPU 深度排序", s: "从远到近" },
        { t: "OpenGL 混合", s: "按实例绘制椭圆" },
      ],
      pipelineSide: "Shadow Map 或 CUDA 射线，给出每个 splat 的光照系数",
      compares: [
        { a: "LOD 关", b: "LOD 开，标出丢掉的 splat", ia: "assets/shots/lod_off.png?v=2", ib: "assets/shots/lod_on.png?v=2" },
        { a: "阴影关", b: "阴影开", ia: "assets/shots/shadow_off.png?v=2", ib: "assets/shots/shadow_cuda.png?v=2" },
      ],
      shotMissing: "截图尚未放入",
      tabs: [
        { id: "lod", label: "LOD 分档" },
        { id: "cov", label: "Σ = R S² Rᵀ" },
        { id: "shadow", label: "阴影射线" },
        { id: "cull", label: "剔除与收集" },
      ],
    },
    bench: {
      kicker: "实测",
      title: "性能数据",
      sub: "均在 RTX 3070 上测得。没有另外说明时，CUDA 时间用 CUDA event 计时。CPU 排序只统计主机端这一步。",
      groups: [
        { t: "深度排序：GPU 对比 CPU 基线", unit: "ms", rows: [["CPU 基线", 253.47], ["GPU 压缩与排序", 3.56]], note: "同一帧的投影结果。GPU 时间包括压缩、生成排序键、排序、按序取回，以及设备同步。CPU 时间只包含主机端排序。" },
        { t: "阴影：Shadow Map 与 CUDA 射线", unit: "ms", ab: true, rows: [["Shadow Map（含回读）", 138.1], ["CUDA 网格步进", 21.3]], note: "相机和代理体相同。两项时间的统计范围不同：Shadow Map 还包含把深度读回主机并采样。" },
        { t: "视锥剔除：CPU 与 CUDA", unit: "ms", rows: [["CPU", 0.430], ["CUDA 扫描压缩", 0.109]], note: "Release 版本下的测量。CUDA 路径和 CPU 路径得到的可见编号一致。" },
        { t: "阴影：小场景基线", unit: "ms", ab: true, rows: [["Shadow Map（含回读）", 1.521], ["CUDA 射线（朴素 O(N²)）", 0.298]], note: "小场景多次测量后取平均。朴素射线是基线做法；场景更大时改用网格步进。" },
        { t: "GEMM，N = 2048", unit: "ms", rows: [["朴素实现", 12.85], ["tile 32", 10.35], ["tile 16", 9.36]], note: "tile 16 更快：每个 SM 能同时放下 6 个 block，tile 32 只能放下 1 个。" },
        { t: "访存合并：拷贝", unit: "µs", rows: [["stride 32", 223.65], ["stride 1", 20.06]], note: "Nsight Compute：stride 为 32 时，88% 的 sector 访问是多余的。" },
        { t: "直方图，1600 万字节", unit: "ms", rows: [["共享内存私有化", 0.76], ["再加上线程粗化", 0.196]], note: "block 数量降为原来的四分之一，合并开销被摊薄。" },
        { t: "Warp 分支发散", unit: "ms", rows: [["按 tid % 2 分支", 0.108], ["按 tid / 32 分支", 0.057]], note: "工作量相同，warp 需要重放的次数减半。" },
      ],
    },
    labs: {
      kicker: "GPU 实验笔记",
      title: "实验记录",
      sub: "每条记录包括看到的现象、做的改动和测到的结果。没有完全做成的实验也留在这里。",
      items: [
        { k: "访存合并", t: "步长加大后，带宽为什么掉下去", m: "334 → 37 GB/s", d: "对拷贝 kernel 逐步加大访问步长。有用数据量不变时，Nsight Compute 显示 stride 为 32 的 L1 sector 数和 DRAM 读取量都到了原来的 8 倍。", tool: "ncu" },
        { k: "占用率", t: "占用率到 100%，反而更慢", m: "2.18 → 1.29 ms", d: "每个线程同时保留的变量增多后，寄存器用量上升，占用率降到 67%，运行却快了 1.7 倍。指令级并行比增加 warp 更能掩盖延迟。", tool: "ncu · events" },
        { k: "GEMM", t: "分块之后，瓶颈换到了哪里", m: "1,836 GFLOPS", d: "共享内存分块后，全局内存读取降为原来的 1/T，瓶颈从 LG 转到 MIO throttle。后来改用 float4 填充，MIO stall 下降了，总时间没有变短，所以记为部分有效。", tool: "ncu · nsys" },
        { k: "性能剖析", t: "先确认测到的是 GPU", m: "98 s → 0.66 s", d: "主机端用 -O0 编译，再加上计时范围里的 CPU 对照实现，把 GPU 时间盖住了。用 cudaProfilerStart/Stop 收窄统计范围，直到 trace 里 88% 是 kernel 时间，再开始剖析。", tool: "nsys" },
        { k: "直方图", t: "私有化，再加上线程粗化", m: "3.9×", d: "数据均匀时，只做私有化和原来差不多。每个线程处理 4 个元素后，每个 block 的初始化和合并成本被摊开，加速才出现。", tool: "events" },
        { k: "规约与扫描", t: "从树形规约到 warp shuffle", m: "后来用于剔除", d: "先把会发散的树形规约改成连续访问，再改成 __shfl_down_sync。后面的 exclusive scan 和 scatter 压缩，成了 GaussForge 判断可见性的部分。", tool: "PMPP 第 10–11 章" },
      ],
    },
    about: {
      kicker: "关于我",
      title: "我是 Alvein。",
      paras: [
        "我是软件工程师，方向是 <b>AI 基础设施、GPU Kernel 与性能</b>。本科毕业于多伦多大学计算机科学专业，辅修数学与统计学。",
        "曾在 Joshua Speagle、Jimmy Ba 和 Raquel Urtasun 指导下开展研究，并于 2019 年获提名参加新加坡国立大学科研项目。",
        "代表项目有两个：基于 C++、CUDA 与 OpenGL 的实时 3D Gaussian Splatting 渲染器，以及一套 C++ 渲染引擎。工作上做过 AI 驱动的 UI 平台，也做过 C++ 渲染基础设施。",
      ],
      stack: [
        { t: "编程语言", items: ["C++", "CUDA", "C#"] },
        { t: "GPU 与性能", items: ["CUDA kernel", "Nsight Compute", "Nsight Systems", "性能分析", "多线程编程"] },
        { t: "工具", items: ["Git", "CMake"] },
      ],
      more: [
        { t: "开源贡献", d: "积极参与 AI 基础设施的开源贡献与社区交流。参与贡献的仓库涵盖 AI Infra 上下游链路，包括编译器、CUDA 库以及推理 kernel 等，其中多个 PR 已合并。", tag: "已合并 PR", links: [
          { href: "https://github.com/llvm/llvm-project/pull/253516", t: "LLVM #253516", d: "llvm-project" },
          { href: "https://github.com/llvm/llvm-project/pull/253523", t: "LLVM #253523", d: "llvm-project" },
          { href: "https://github.com/NVIDIA/cccl/pull/12943", t: "CCCL #12943", d: "NVIDIA CCCL" },
          { href: "https://github.com/fla-org/flash-linear-attention/pull/2286", t: "FLA #2286", d: "flash-linear-attention" },
        ] },
        { t: "PMPP 习题", d: "做了《Programming Massively Parallel Processors》里的 CUDA 习题，内容包括内存访问、性能、直方图和规约。", tag: "CUDA" },
      ],
    },
    contact: {
      kicker: "联系",
      title: "Lets <span class='grad'>Coding</span>!",
    },
    footer: { built: "背景是实时 splat 渲染" },
    palette: {
      placeholder: "输入命令…",
      cmds: [
        ["前往 GaussForge", "#gaussforge"],
        ["前往性能数据", "#bench"],
        ["前往 GPU 实验", "#labs"],
        ["前往关于我", "#about"],
        ["前往联系", "#contact"],
        ["开关背景 LOD", "@lod"],
        ["切换语言", "@lang"],
        ["复制邮箱", "@email"],
        ["打开 GitHub", "@github"],
      ],
    },
    toast: { copied: "已复制邮箱", lodOn: "LOD 已开", lodOff: "LOD 已关" },
  },
};

window.CODE = CODE;
