package org.brain4j.math.operations.matmul;

import org.brain4j.math.tensor.Tensor;

/**
 * Computes batched matrix products with a scalar or vectorized CPU kernel.
 */
public interface MatmulProvider {

    /**
     * Multiplies the last two axes of each operand, broadcasting compatible batch axes.
     *
     * @param a left operand of shape {@code [..., m, n]}
     * @param b right operand of shape {@code [..., n, p]}
     * @param c zero-filled contiguous output with the broadcast batch shape followed by {@code [m, p]}
     */
    void multiply(Tensor a, Tensor b, Tensor c);
}
