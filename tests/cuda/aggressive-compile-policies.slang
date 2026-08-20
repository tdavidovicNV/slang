//TEST:SIMPLE(filecheck=CHECK): -target cuda -line-directive-mode none
//TEST:SIMPLE(filecheck=CHECK_PTX): -target ptx

RWStructuredBuffer<float> outputBuffer;

// CHECK-DAG: {{^}}__device__ __forceinline__ float forcedHelper
[ForceInline]
float forcedHelper(float x)
{
    return x * x + 1.0;
}

// CHECK-DAG: {{^}}__device__ __noinline__ float ordinaryHelper
float ordinaryHelper(float x)
{
    return cos(x) + pow(x, 2.0);
}

[numthreads(1, 1, 1)]
[shader("compute")]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    outputBuffer[0] = forcedHelper(ordinaryHelper(float(tid.x)));
}

// CHECK_PTX: {{^}}.visible .entry computeMain
