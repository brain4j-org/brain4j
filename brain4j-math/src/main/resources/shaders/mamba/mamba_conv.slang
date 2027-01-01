// One thread owns one channel's cache. Full sequences use independent token/channel pairs.
[shader("compute")]
[numthreads(256, 1, 1)]
void mamba_conv(
    uint3 tid : SV_DispatchThreadID,
    uniform StructuredBuffer<float> x,
    uniform StructuredBuffer<float> weight,
    uniform StructuredBuffer<float> bias,
    uniform StructuredBuffer<float> dy,
    uniform RWStructuredBuffer<float> output,
    uniform RWStructuredBuffer<float> history,
    uniform RWStructuredBuffer<float> dw,
    uniform RWStructuredBuffer<float> db,
    uniform int batch, uniform int time, uniform int dim, uniform int width, uniform int mode)
{
    int i = tid.x;
    int c = i % dim;
    int past = width - 1;
    if (mode == 2 && i < width * dim) {
        int lag = past - i / dim;
        float grad = 0, sum = 0;
        for (int b = 0; b < batch; b++) {
            for (int t = lag; t < time; t++) {
                int row = (b * time + t) * dim + c;
                grad += dy[row] * x[row - lag * dim];
                sum += dy[row];
            }
        }
        dw[i] = grad;
        if (lag == 0) db[c] = sum;
    }

    bool cached = mode == 1;
    if (i >= batch * (cached ? 1 : time) * dim) return;
    int b = i / dim / (cached ? 1 : time);
    int start = cached ? 0 : i / dim % time;
    for (int t = start; t < (cached ? time : start + 1); t++) {
        int row = (b * time + t) * dim + c;
        float value = mode == 2 ? 0 : bias[c];
        for (int k = 0; k < width; k++) {
            int lag = past - k;
            float w = weight[k * dim + c];
            if (mode == 2) {
                if (t + lag < time) value += w * dy[row + lag * dim];
            } else if (t >= lag) value += w * x[row - lag * dim];
            else if (cached) value += w * history[(b * past + t + k) * dim + c];
        }
        output[row] = value;
    }
    if (cached) {
        for (int k = 0; k < past; k++) {
            int src = time + k - past;
            history[(b * past + k) * dim + c] = src < 0
                ? history[(b * past + k + time) * dim + c] : x[(b * time + src) * dim + c];
        }
    }
}
