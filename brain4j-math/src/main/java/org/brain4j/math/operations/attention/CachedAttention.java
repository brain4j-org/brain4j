package org.brain4j.math.operations.attention;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Computes causal attention for a chunk of new positions using one layer's
 * key and value history. Each instance belongs to a single generation.
 */
public interface CachedAttention extends AutoCloseable {

    /**
     * Creates storage on the same backend as the projected input.
     *
     * @return the attention implementation for this layer
     */
    static CachedAttention create(Tensor qkv, int heads, int capacity) {
        if (qkv.rank() != 3 || heads < 1 || capacity < 1 || qkv.shapeAt(0) < 1 || qkv.shapeAt(2) <= 0
            || qkv.shapeAt(2) % 3 != 0 || qkv.shapeAt(2) / 3 % heads != 0) {
            throw new IllegalArgumentException("Invalid dimensions for cached attention");
        }

        int batch = qkv.shapeAt(0);
        int width = qkv.shapeAt(2) / 3;

        if (qkv instanceof GpuTensor gpu) {
            return new GpuCachedAttention(gpu.device(), batch, heads, width, capacity);
        }

        return new CpuCachedAttention(batch, heads, width, capacity);
    }

    /**
     * Returns the number of attention heads used to partition the stored features.
     *
     * @return the head count
     */
    int heads();

    /**
     * Appends the new keys and values and evaluates only the new queries.
     *
     * @param qkv contiguous projections shaped [batch, rows, 3 * width]
     * @param position absolute offset of the first new row
     * @return context shaped [batch, rows, width] on the input device
     */
    Tensor forward(Tensor qkv, int position);

    /**
     * Releases device storage owned by this generation.
     */
    @Override
    default void close() {
    }
}
