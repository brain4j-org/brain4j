groupshared float partial[128];

float sumRow(float value, int lane)
{
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (int stride = 64; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return partial[0];
}

[shader("compute")]
[numthreads(128, 1, 1)]
void affine_layer_norm(
    uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID,
    uniform StructuredBuffer<float> input,
    uniform StructuredBuffer<float> weight,
    uniform StructuredBuffer<float> bias,
    uniform RWStructuredBuffer<float> output,
    uniform int width,
    uniform float epsilon
)
{
    int base = int(group.x) * width;
    int lane = local.x;
    float sum = 0.0f;
    for (int i = lane; i < width; i += 128) sum += input[base + i];
    float mean = sumRow(sum, lane) / float(width);
    GroupMemoryBarrierWithGroupSync();

    float variance = 0.0f;
    for (int i = lane; i < width; i += 128) {
        float centered = input[base + i] - mean;
        variance += centered * centered;
    }
    float invStd = rsqrt(sumRow(variance, lane) / float(width) + epsilon);

    for (int i = lane; i < width; i += 128) {
        output[base + i] = (input[base + i] - mean) * invStd * weight[i] + bias[i];
    }
}
