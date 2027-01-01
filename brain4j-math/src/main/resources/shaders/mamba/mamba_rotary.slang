// Each (batch, head, pair) owns a phase shared by B and C across all ranks.
[shader("compute")]
[numthreads(256, 1, 1)]
void mamba_rotary(
    uint3 tid : SV_DispatchThreadID,
    uniform RWStructuredBuffer<float> values,
    uniform StructuredBuffer<float> delta,
    uniform StructuredBuffer<float> output,
    uniform RWStructuredBuffer<float> dPhase,
    uniform RWStructuredBuffer<float> phase,
    uniform int batch, uniform int time, uniform int heads, uniform int n, uniform int rank, uniform int mode)
{
    int pos = tid.x;
    int pairs = n / 4;
    if (pos >= batch * heads * pairs) return;
    int h = pos / pairs % heads;
    int j = pos % pairs;
    int start = pos / (heads * pairs) * time;
    float angle = mode == 1 ? phase[pos] : 0;
    for (int t = 0; t < time; t++) {
        int row = start + t;
        int i = (row * heads + h) * pairs + j;
        // Bound the running angle so small increments survive long contexts in FP32.
        angle += delta[i];
        angle -= floor(angle * 0.15915494309f + 0.5f) * 6.28318530718f;
        float c = cos(angle), s = sin(angle);
        if (mode == 2) s = -s;
        float grad = 0;
        for (int r = 0; r < 2 * rank; r++) {
            int u = ((row * 2 * rank + r) * heads + h) * n + (rank == 1 ? 2 * j : j);
            int v = u + (rank == 1 ? 1 : n / 2);
            float left = values[u], right = values[v];
            if (mode == 2) grad += right * output[u] - left * output[v];
            values[u] = c * left - s * right;
            values[v] = s * left + c * right;
        }
        if (mode == 2) dPhase[i] = grad;
    }
    if (mode == 1) phase[pos] = angle;
    if (mode == 2) {
        float sum = 0;
        for (int t = time - 1; t >= 0; t--) {
            int i = ((start + t) * heads + h) * pairs + j;
            sum += dPhase[i];
            dPhase[i] = sum;
        }
    }
}
