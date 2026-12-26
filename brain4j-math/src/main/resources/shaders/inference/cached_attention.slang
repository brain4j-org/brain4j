groupshared float tileScores[64];
groupshared float previousScale;
groupshared float normalizer;

[shader("compute")]
[numthreads(64, 1, 1)]
void cached_attention(
    uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID,
    uniform StructuredBuffer<float> qkv,
    uniform RWStructuredBuffer<float> history,
    uniform RWStructuredBuffer<float> output,
    uniform int rows,
    uniform int heads,
    uniform int headSize,
    uniform int capacity,
    uniform int position,
    uniform float scale
)
{
    int lane = local.x;
    int feature = int(group.x) * 64 + lane;
    int row = group.y;
    int head = group.z;
    int batch = head / heads;
    int start = (head % heads) * headSize;
    int width = heads * headSize;
    int query = (batch * rows + row) * 3 * width + start;
    int base = head * capacity * 2 * headSize;
    int current = base + (position + row) * 2 * headSize;

    if (feature < headSize) {
        history[current + feature] = qkv[query + width + feature];
        history[current + headSize + feature] = qkv[query + 2 * width + feature];
    }

    int length = position + row + 1;
    float maximum = -3.402823e38f;
    float numerator = 0.0f;

    for (int tile = 0; tile < length; tile += 64) {
        int count = min(64, length - tile);
        int t = tile + lane;

        if (lane < count) {
            int oldKey = base + t * 2 * headSize;
            int newKey = (batch * rows + t - position) * 3 * width + start + width;
            float score = 0.0f;

            for (int d = 0; d < headSize; d++) {
                float key;
                if (t < position) key = history[oldKey + d];
                else key = qkv[newKey + d];
                score += qkv[query + d] * key;
            }
            tileScores[lane] = score * scale;
        }
        GroupMemoryBarrierWithGroupSync();

        // Rescale earlier tiles when a larger score changes the softmax maximum.
        if (lane == 0) {
            float oldMax = maximum;
            for (int i = 0; i < count; i++) maximum = max(maximum, tileScores[i]);
            previousScale = exp(oldMax - maximum);
            float sum = 0.0f;
            for (int i = 0; i < count; i++) {
                float weight = exp(tileScores[i] - maximum);
                tileScores[i] = weight;
                sum += weight;
            }
            if (tile == 0) normalizer = sum;
            else normalizer = normalizer * previousScale + sum;
        }
        GroupMemoryBarrierWithGroupSync();

        if (feature < headSize) {
            numerator *= previousScale;
            for (int i = 0; i < count; i++) {
                int index = tile + i;
                float value;
                if (index < position) value = history[base + (2 * index + 1) * headSize + feature];
                else value = qkv[(batch * rows + index - position) * 3 * width + start + 2 * width + feature];
                numerator += tileScores[i] * value;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (feature < headSize) {
        output[(batch * rows + row) * width + start + feature] = numerator / normalizer;
    }
}
