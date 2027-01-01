float decay_rate(float x, bool trap)
{
    if (!trap) return -exp(x);
    return x >= 0 ? -1 - x : -max(1e-4f, 1 / (1 - x));
}

// One warp owns a channel. Each lane advances every 32nd state coordinate.
// For backward, replay the forward recurrence into a tape and reuse the drive slots for dDrive.
[shader("compute")]
[numthreads(32, 1, 1)]
void mamba_scan(
    uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID,
    uniform StructuredBuffer<float> x,
    uniform StructuredBuffer<float> bc,
    uniform StructuredBuffer<float> dt,
    uniform StructuredBuffer<float> rawA,
    uniform StructuredBuffer<float> mix,
    uniform StructuredBuffer<float> dy,
    uniform RWStructuredBuffer<float> mem,
    uniform RWStructuredBuffer<float> result,
    uniform RWStructuredBuffer<float> dTime,
    uniform RWStructuredBuffer<float> dA,
    uniform RWStructuredBuffer<float> dMix,
    uniform int version, uniform int time, uniform int heads, uniform int p,
    uniform int n, uniform int rank, uniform int prefix, uniform int backward)
{
    int lane = local.x;
    int inner = heads * p;
    int channel = int(group.x) % inner;
    int head = channel / p;
    int start = int(group.x) / inner * time;
    bool trap = version == 3;
    int stride = trap ? heads * n : n;
    int column = trap ? head * n : 0;
    int steps = backward != 0 ? time : 1;
    int base = max(prefix, 0) + int(group.x) * n * (steps * 2 + 1);
    if (backward == 0) base = max(prefix, 0) + int(group.x) * n * (trap ? 2 : 1);
    int drive = base + steps * n;
    int carry = drive + steps * n;

    for (int t = 0; t < time; t++) {
        int row = start + t;
        int i = row * heads + head;
        int xi = row * rank * inner + channel;
        int bi = row * 2 * rank * stride + column;
        int pos = backward != 0 ? t * n : 0;
        int prev = backward != 0 ? max(t - 1, 0) * n : 0;
        float step = dt[i];
        float m = trap ? mix[i] : 1;
        bool reset = t == 0 && prefix < 0;

        for (int j = lane; j < n; j += 32) {
            int ai = version == 1 ? head * n + j : trap ? i : head;
            float a = decay_rate(rawA[ai], trap);
            float s = reset ? 0 : mem[base + prev + j];
            float last = reset || !trap ? 0 : mem[drive + prev + j];
            float v = 0;
            for (int r = 0; r < rank; r++) v += x[xi + r * inner] * bc[bi + r * stride + j];
            mem[base + pos + j] = exp(step * a) * (s + (1 - m) * step * last) + m * step * v;
            if (trap || backward != 0) mem[drive + pos + j] = v;
        }

        if (backward == 0) {
            for (int r = 0; r < rank; r++) {
                float sum = 0;
                for (int j = lane; j < n; j += 32) sum += bc[bi + (rank + r) * stride + j] * mem[base + j];
                float y = WaveActiveSum(sum);
                if (lane == 0) result[xi + r * inner] = y;
            }
        }
    }
    if (backward == 0) return;

    float nextLeft = 0;
    for (int t = time - 1; t >= 0; t--) {
        int row = start + t;
        int i = row * heads + head;
        int xi = row * rank * inner + channel;
        int bi = row * 2 * rank * stride + column;
        float step = dt[i];
        float m = trap ? mix[i] : 1;
        float gradTime = 0, gradA = 0, gradMix = 0;
        for (int j = lane; j < n; j += 32) {
            int pos = t * n + j;
            int ai = version == 1 ? head * n + j : trap ? i : head;
            float raw = rawA[ai];
            float a = decay_rate(raw, trap);
            float alpha = exp(step * a);
            float v = mem[drive + pos];
            float last = trap && t > 0 ? mem[drive + pos - n] : 0;
            float old = t > 0 ? mem[base + pos - n] : 0;
            float next = t == time - 1 ? 0 : mem[carry + j];
            float ds = next;
            for (int r = 0; r < rank; r++) ds += dy[xi + r * inner] * bc[bi + (rank + r) * stride + j];

            // The left drive contributes to both this token and its successor.
            mem[drive + pos] = ds * m * step + nextLeft * next;
            mem[carry + j] = ds * alpha;
            float dLog = ds * alpha * (old + (1 - m) * step * last);
            gradTime += dLog * a + ds * (m * v + (1 - m) * alpha * last);
            gradMix += ds * step * (v - alpha * last);
            float da = dLog * step * (!trap ? a : raw >= 0 ? -1 : 1 / (1 - raw) < 1e-4f ? 0 : -a * a);
            if (version == 1) {
                int k = int(group.x) * n + j;
                dA[k] = t == time - 1 ? da : dA[k] + da;
            } else gradA += da;
        }
        nextLeft = (1 - m) * step;
        float3 grads = WaveActiveSum(float3(gradTime, gradA, gradMix));
        if (lane == 0) {
            int dst = row * inner + channel;
            dTime[dst] = grads.x;
            if (version != 1) dA[dst] = grads.y;
            if (trap) dMix[dst] = grads.z;
        }
        for (int r = 0; r < rank; r++) {
            float dx = 0;
            for (int j = lane; j < n; j += 32) dx += bc[bi + r * stride + j] * mem[drive + t * n + j];
            float sum = WaveActiveSum(dx);
            if (lane == 0) result[xi + r * inner] = sum;
        }
    }
}
