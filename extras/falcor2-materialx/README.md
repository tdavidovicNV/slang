<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Falcor2 MaterialX vanilla-versus-V10 handoff

We would like Slang team advice on closing a large compile-time and CUDA
runtime gap without replacing our handwritten generic material implementation
with bespoke generated algorithms.

This package compares two implementations of the same complex MaterialX
OpenPBR material:

| Backend | Implementation | Why it matters |
| --- | --- | --- |
| `materialx` | The existing generic graph plus handwritten `MxMaterialInstance` | This is the maintainable source of truth, but it compiles and runs slowly. |
| `materialx_v10` | A bespoke, fully scalarized generated material instance | This is much faster, but required substantial operation-specific C++ code generation. |

The question is: **how can we get close to V10 performance while keeping code
close to the existing handwritten `MxMaterialInstance`?** We are interested in
both small, conventional source changes and generally applicable Slang compiler
improvements. We are not asking Slang team to build or use a custom compiler
branch for this handoff.

## Honest common material

Both arms use MaterialX's `open_pbr_default.mtlx`, staged so all six authored
lobe-weight inputs are 0.5. Closure pruning is explicitly disabled. The harness
asserts:

- 11 BSDF occurrences;
- 10 combiners;
- zero pruned closure nodes;
- the same ordered BSDF inventory in both arms.

OpenPBR selects mutually exclusive thick- and thin-walled subsurface branches,
so no single physical instance gives all 11 occurrences nonzero effective
weight. The focused parity test covers default, all-authored-weight thick, and
all-authored-weight thin variants. The timed benchmark uses the thick variant.

## What V10 changes

Vanilla retains the generated MaterialX graph and fills a generic dynamic stack
consumed by handwritten `MxMaterialInstance`. Its hot operations use indexed
weights, selections, frames, and heterogeneous BSDF dispatch.

V10 keeps the individual BSDF implementations and the outer
`IMaterialInstance` boundary, but code generation additionally emits:

- one concrete field per BSDF occurrence;
- named scalar weights, selections, frames, and layer state;
- a direct typed graph producer that fills the final instance;
- literal, unrolled operation schedules for `sample`, `eval`, and `eval_pdf`;
- no dynamic lobe index in the hot consumer.

This gives Slang/NVRTC full visibility, but it duplicates much of the
handwritten material algorithm in C++ string emission. That maintenance cost is
what we want to avoid.

Checked-in generated-source snapshots are under `captures/vanilla/` and
`captures/v10/`. They are the exact `generated.slang` files emitted by the
benchmark's all-authored-weight thick material. The benchmark command below
also retains downstream CUDA and PTX for `sample`, `eval`, and `eval_pdf`.

## Existing measurement

The retained clean comparison used an RTX 5090, CUDA `compute_120`, three fresh
processes per arm, 200 warmup dispatches, 50 GPU-timed dispatches, and
1920x1080x2 material calls per dispatch. Compilation was immediate and measured
from Slang's internal compilation reports.

| Arm | Compiler total | Slang | NVRTC | Pipeline | Cold ready |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 25,841.2 ms | 3,225.3 ms | 22,615.9 ms | 9,236.9 ms | 36,523.4 ms |
| V10 | 16,372.6 ms | 2,504.5 ms | 13,868.1 ms | 3,866.3 ms | 21,547.3 ms |

| Arm | `sample` | `eval` | `eval_pdf` |
| --- | ---: | ---: | ---: |
| Vanilla | 14.7464 ms | 13.7432 ms | 4.8083 ms |
| V10 | 9.6631 ms | 8.7812 ms | 0.7720 ms |

V10 improves compiler total by 36.6% and the three operations by
34.5%/36.1%/83.9%. The result is not caused by removing zero-weight BSDFs.

## Run the benchmark

Use an already provisioned and built Falcor2 checkout at internal branch
`feature/tdavidovic/materialx-mdl-control`, revision `1fd6f0be` or a descendant.
The repository is
`https://gitlab-master.nvidia.com/nvresearch-gfx/Tools/falcor2.git`.

From this Slang checkout, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\extras\falcor2-materialx\benchmark.ps1 `
  -Falcor2Root D:\path\to\falcor2
```

The script does not configure or build Slang or Falcor2. It uses the compiler
already present in the Falcor2 Release build. It first runs focused CUDA source
and default/thick/thin parity checks, then launches the two-arm benchmark.

Each cold repetition uses fresh module, shader, NVRTC, and CUDA driver caches.
The first operation call compiles and executes but is excluded from GPU timing.
After 200 warmups, 50 dispatches per operation are measured with an SGL GPU
profiler zone. The harness asserts that no new compilation reports appear
during runtime sampling; it never treats dispatch wall time as GPU runtime.

Every run creates a unique directory below
`<Falcor2Root>/.tmp/slang-materialx-compiler-handoff` containing:

- combined `result.json`, per-worker JSON, and logs;
- both exact generated MaterialX Slang files and codegen metadata;
- downstream CUDA and PTX for all three operations;
- all isolated cache directories and cache hit/miss counters.

Useful smoke overrides are `-Repetitions 1 -Warmup 20 -Samples 10`. Keep the
defaults for results intended for comparison.

## What we tried

We first moved the complete `eval_pdf` algorithm into ordinary handwritten
Slang. The generated material retained only two literal 11-slot traversals and
a concrete one-line adapter:

```slang
public float eval_pdf(const SurfaceInteraction si, const float3 wo_ws)
{
    return this.mx_eval_pdf_policy(si, wo_ws);
}
```

That experiment succeeded. It preserved V10's 104-register, zero-local-memory,
zero-call PTX and measured 0.7811 versus 0.7743 ms for V10. It demonstrates that
the algorithm itself can remain handwritten without a meaningful runtime cost.
The remaining generated seam, however, is still the concrete method declaration
above.

We then tried to remove even that declaration. A token-free generic extension
supplied the identical `[ForceInline]` method for a generated concrete material
through its `IMaterialInstance` conformance. This version compiled, retained all
11 BSDF occurrences, and passed default/thick/thin parity, but `eval_pdf`
regressed from 0.7856 to 5.8718 ms (7.47x). Its PTX grew from roughly 440 to
719 KiB, retained both `material_eval_pdf_0` and the MaterialX graph as callable
functions, and contained 124 local loads and 337 local stores. The concrete
adapter had no surviving calls or local-memory instructions.

Our current hypothesis is that the generic-extension/interface-witness path is
not fully specialized, devirtualized, or force-inlined before CUDA lowering.
Once the material and graph calls remain outlined, their aggregate state stays
addressable and NVRTC cannot scalar-replace it across those boundaries, causing
the local-memory traffic and runtime cliff. This attribution comes from the
generated source and PTX; we have not yet traced the first divergent Slang IR
pass, so it should be treated as the leading hypothesis rather than a confirmed
compiler diagnosis.

This source-ownership experiment was deliberately focused on `eval_pdf`. We
did not attempt the corresponding reconstruction of V10's manually unrolled
and scalarized `sample` and `eval` implementations through handwritten generic
code. That is also a major concern: the substantial V10 gains for those
operations currently depend on bespoke generated schedules, and we want a path
to expose the same static dataflow without maintaining separate generated
algorithms.

## Advice requested

The checked-in source and freshly dumped PTX should make it possible to assess
the gap without reconstructing our MaterialX setup. We would especially value
guidance on:

1. Small changes to the vanilla Slang structure that would let normal
   specialization, devirtualization, SROA, inlining, and scalar replacement see
   the same facts V10 exposes.
2. Language patterns that preserve one readable handwritten
   `MxMaterialInstance` while hiding only mechanical literal traversal and
   heterogeneous dispatch behind generics, visitors, extensions, or generated
   helpers.
3. Missed generally applicable compiler optimizations visible in this pair,
   particularly around known concrete interface witnesses, dynamic indexing of
   short fixed arrays, aggregate escape/addressability, and cleanup after
   specialization.
4. The smallest source reduction or compiler diagnostic that would isolate the
   first phase where vanilla loses the scalar shape achieved by V10.

The target architecture is not required to reproduce the exact timing ratios.
The important comparison is the same unpruned material, same operations, same
compiler/build, and the generated-source/PTX delta between vanilla and V10.
