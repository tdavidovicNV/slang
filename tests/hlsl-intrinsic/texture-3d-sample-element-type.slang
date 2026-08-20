// Regression for #12634: a Texture3D<float3> sample on CUDA/PTX used to emit
// tex3DLod<float3>, but CUDA's texture-fetch template family only instantiates
// scalar / 2- / 4-component results, so NVRTC rejected the 3-component form.
// The fix widens the fetch to a four-component result and narrows it back to the
// declared element type, mirroring what SPIRV (__sampledType/__truncate) already does.
//TEST:SIMPLE(filecheck=CUDA): -target cuda -entry computeMain -stage compute
//TEST:SIMPLE(filecheck=PTX): -target ptx -entry computeMain -stage compute

Texture3D<float> texF1;
Texture3D<float2> texF2;
Texture3D<float3> texF3;
Texture3D<float4> texF4;
Texture2DArray<float3> texArrF3;
SamplerState samp;

// Combined texture-samplers exercise the other CUDA arm (texture at operand $0,
// coordinate at operand $1 with no separate sampler operand).
Sampler3D<float3> combF3;
Sampler2DArray<float3> combArrF3;

RWStructuredBuffer<float> outF1;
RWStructuredBuffer<float2> outF2;
RWStructuredBuffer<float3> outF3;
RWStructuredBuffer<float4> outF4;

[numthreads(1, 1, 1)]
void computeMain()
{
    // The three-component case is the one that used to fail: it must widen the
    // fetch to a four-component result and narrow it back to float3. The buggy
    // three-component template argument must never appear on any arm.
    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex3DLod<float4>
    // CUDA-NOT: tex3DLod<float3
    outF3[0] = texF3.SampleLevel(samp, float3(0.5, 0.5, 0.5), 0.0);

    // Sample (non-Lod) exercises the same three-component hazard on tex3D.
    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex3D<float4>
    // CUDA-NOT: tex3D<float3
    outF3[1] = texF3.Sample(samp, float3(0.5, 0.5, 0.5));

    // The layered arm (tex2DLayeredLod) must widen/narrow the same way.
    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex2DLayeredLod<float4>
    // CUDA-NOT: tex2DLayeredLod<float3
    outF3[2] = texArrF3.SampleLevel(samp, float3(0.5, 0.5, 0.0), 0.0);

    // The combined-sampler arms are emitted from a different set of intrinsic
    // strings (coordinate at $1, not $2) and must widen/narrow identically.
    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex3DLod<float4>
    outF3[3] = combF3.SampleLevel(float3(0.5, 0.5, 0.5), 0.0);

    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex3D<float4>
    outF3[4] = combF3.Sample(float3(0.5, 0.5, 0.5));

    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex2DLayeredLod<float4>
    outF3[5] = combArrF3.SampleLevel(float3(0.5, 0.5, 0.0), 0.0);

    // Controls: scalar / 2- / 4-component widths already compiled and must be
    // left unchanged — the fetch template argument is the element type verbatim
    // and there is no reshape wrapper (the narrowing is identity for them).
    // CUDA: tex3DLod<float>
    // CUDA-NOT: _slang_vector_reshape<float, 1
    outF1[0] = texF1.SampleLevel(samp, float3(0.5, 0.5, 0.5), 0.0);

    // CUDA: tex3DLod<float2 >
    // CUDA-NOT: _slang_vector_reshape<float, 2
    outF2[0] = texF2.SampleLevel(samp, float3(0.5, 0.5, 0.5), 0.0);

    // CUDA: tex3DLod<float4 >
    // CUDA-NOT: _slang_vector_reshape<float, 4
    outF4[0] = texF4.SampleLevel(samp, float3(0.5, 0.5, 0.5), 0.0);
}

// PTX must build (NVRTC accepts it, which is the whole point of the fix) and
// fetch four components for the 3D samples.
// PTX: tex.level.3d.v4.f32
// PTX: tex.3d.v4.f32
