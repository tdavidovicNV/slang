//TEST:SIMPLE(filecheck=CUDA): -target cuda -entry computeMain -stage compute -line-directive-mode none

// Small side-effect-free constructors must be visible to the ordinary simplification pipeline.
// Keeping this constructor as an out-of-line call makes its returned aggregate addressable.

struct Policy
{
    float value;
    float scale;

    __init(float input)
    {
        value = input;
        scale = 2.0;
    }
}

StructuredBuffer<float> inputBuffer;
RWStructuredBuffer<float> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID: SV_DispatchThreadID)
{
    Policy policy = Policy(inputBuffer[dispatchThreadID.x]);
    outputBuffer[dispatchThreadID.x] = policy.value * policy.scale;
}

// CUDA-NOT: Policy_x24init
// CUDA-LABEL: computeMain
// CUDA-NOT: Policy_x24init
// CUDA: 2.0
