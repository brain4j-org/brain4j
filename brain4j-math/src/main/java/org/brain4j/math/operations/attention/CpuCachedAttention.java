package org.brain4j.math.operations.attention;

import java.util.stream.IntStream;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.operations.matmul.impl.SIMDMatMulProvider;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Computes causal attention directly from projected rows and cached keys and values.
 * Each head only visits positions up to the current query.
 */
final class CpuCachedAttention implements CachedAttention {

    private static final boolean SIMD = DeviceUtils.isSimdAvailable();

    private final int batch;
    private final int capacity;
    private final int width;
    private final int heads;
    private final int headSize;
    private final float scale;
    private final float[] keys;
    private final float[] values;
    private final float[] scores;
    private int length;

    CpuCachedAttention(int batch, int heads, int width, int capacity) {
        this.batch = batch;
        this.capacity = capacity;
        this.width = width;
        this.heads = heads;
        this.headSize = width / heads;
        this.scale = (float) Math.sqrt(headSize);
        this.keys = new float[Math.multiplyExact(Math.multiplyExact(batch, capacity), width)];
        this.values = new float[keys.length];
        this.scores = new float[batch * heads * capacity];
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int heads() {
        return heads;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor forward(Tensor qkv, int position) {
        if (qkv.rank() != 3 || qkv.shapeAt(1) < 1) {
            throw new IllegalArgumentException("Expected a non-empty chunk of QKV projections");
        }

        int rows = qkv.shapeAt(1);

        if (!(qkv instanceof CpuTensor) || position != length || rows > capacity - position
            || qkv.shapeAt(0) != batch || qkv.shapeAt(2) != 3 * width) {
            throw new IllegalArgumentException("Incompatible input for cached CPU attention");
        }

        float[] projected = qkv.data();
        Tensor output = Tensors.zeros(batch, rows, width);
        float[] result = output.data();

        if ((long) batch * width * rows * (position + rows) >= 1 << 18) {
            IntStream.range(0, batch * heads).parallel()
                .forEach(head -> attendHead(projected, result, head, rows, position));
        } else {
            for (int head = 0; head < batch * heads; head++) {
                attendHead(projected, result, head, rows, position);
            }
        }

        length += rows;
        return output;
    }

    private void attendHead(float[] projected, float[] result, int head, int rows, int position) {
        int b = head / heads;
        int feature = head % heads * headSize;
        int scratch = head * capacity;
        int base = scratch * headSize;

        for (int row = 0; row < rows; row++) {
            int query = (b * rows + row) * 3 * width + feature;
            int target = (b * rows + row) * width + feature;
            int visible = position + row + 1;
            float max = Float.NEGATIVE_INFINITY;

            // Store each head's history contiguously for the two scans below.
            int current = base + (visible - 1) * headSize;
            System.arraycopy(projected, query + width, keys, current, headSize);
            System.arraycopy(projected, query + 2 * width, values, current, headSize);

            for (int t = 0; t < visible; t++) {
                int key = base + t * headSize;
                float score = dot(projected, query, key) / scale;
                scores[scratch + t] = score;
                max = Math.max(max, score);
            }

            float sum = 0;

            for (int t = 0; t < visible; t++) {
                float exp = (float) Math.exp(scores[scratch + t] - max);
                scores[scratch + t] = exp;
                sum += exp;
            }

            for (int t = 0; t < visible; t++) {
                int value = base + t * headSize;
                float probability = scores[scratch + t] / sum;

                for (int i = 0; i < headSize; i++) {
                    result[target + i] += probability * values[value + i];
                }
            }
        }
    }

    private float dot(float[] projected, int query, int key) {
        if (SIMD) {
            return SIMDMatMulProvider.dot(projected, keys, query, key, headSize);
        }

        float sum = 0;

        for (int i = 0; i < headSize; i++) {
            sum += projected[query + i] * keys[key + i];
        }

        return sum;
    }
}
