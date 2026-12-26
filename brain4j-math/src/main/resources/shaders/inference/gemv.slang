groupshared float partial[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void gemv(
    uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID,
    uniform StructuredBuffer<float> input,
    uniform StructuredBuffer<float> weights,
    uniform StructuredBuffer<float> bias,
    uniform RWStructuredBuffer<float> output,
    uniform int width,
    uniform int columns,
    uniform int hasBias
)
{
    int lane = local.x;
    int column = int(group.x) * 32 + lane % 32;
    float sum = 0.0f;

    if (column < columns) {
        for (int k = lane / 32; k < width; k += 8) {
            sum += input[k] * weights[k * columns + column];
        }
    }

    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();

    if (lane < 32 && column < columns) {
        for (int i = 32; i < 256; i += 32) sum += partial[lane + i];
        output[column] = hasBias != 0 ? sum + bias[column] : sum;
    }
}
