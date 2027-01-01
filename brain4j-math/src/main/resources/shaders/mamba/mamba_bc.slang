// Each B/C gradient has one writer. v1/v2 share B and C over all channels, v3 over one head.
[shader("compute")]
[numthreads(256, 1, 1)]
void mamba_bc(
    uint3 tid : SV_DispatchThreadID,
    uniform StructuredBuffer<float> x,
    uniform StructuredBuffer<float> dy,
    uniform StructuredBuffer<float> tape,
    uniform RWStructuredBuffer<float> dbc,
    uniform int count, uniform int time, uniform int inner, uniform int width,
    uniform int n, uniform int rank)
{
    int i = tid.x;
    if (i >= count) return;
    int stride = inner / width * n;
    int row = i / (rank * stride);
    int r = i / stride % rank;
    int first = i % stride / n * width;
    int pos = row % time * n + i % n;
    int base = (row / time * inner + first) * (2 * time + 1) * n;
    float db = 0, dc = 0;
    for (int d = 0; d < width; d++) {
        int xi = (row * rank + r) * inner + first + d;
        dc += dy[xi] * tape[base + pos];
        db += x[xi] * tape[base + time * n + pos];
        base += (2 * time + 1) * n;
    }
    int dst = i + row * rank * stride;
    dbc[dst] = db;
    dbc[dst + rank * stride] = dc;
}
