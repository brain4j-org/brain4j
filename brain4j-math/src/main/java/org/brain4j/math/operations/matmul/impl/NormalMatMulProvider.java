package org.brain4j.math.operations.matmul.impl;

import org.brain4j.math.operations.matmul.MatmulProvider;
import org.brain4j.math.tensor.Tensor;

/**
 * Multiplies matrices using scalar loops with arbitrary input strides.
 */
public class NormalMatMulProvider implements MatmulProvider {

    /**
     * {@inheritDoc}
     */
    @Override
    public void multiply(Tensor a, Tensor b, Tensor c) {
        float[] left = MatmulBatch.buffer(a);
        float[] right = MatmulBatch.buffer(b);
        float[] output = c.data();
        int n = a.shapeAt(-1);
        int p = b.shapeAt(-1);
        int rowA = a.strides()[a.rank() - 2];
        int colA = a.strides()[a.rank() - 1];
        int rowB = b.strides()[b.rank() - 2];
        int colB = b.strides()[b.rank() - 1];

        MatmulBatch batch = new MatmulBatch(a, b, c);

        if (a.shapeAt(-2) == 1 && colA == 1 && rowB == 1) {
            batch.forEachColumnBlock(64, (offsetA, offsetB, offsetC, start, end) -> {
                for (int j = start; j < end; j++) {
                    int column = offsetB + j * colB;
                    float sum = 0;

                    for (int k = 0; k < n; k++) {
                        sum += left[offsetA + k] * right[column + k];
                    }

                    output[offsetC + j] = sum;
                }
            });
            return;
        }

        batch.forEachRowBlock(8, (offsetA, offsetB, offsetC, start, end) -> {
            for (int i = start; i < end; i++) {
                int dst = offsetC + i * p;

                for (int k = 0; k < n; k++) {
                    float value = left[offsetA + i * rowA + k * colA];
                    int src = offsetB + k * rowB;

                    for (int j = 0; j < p; j++) {
                        output[dst + j] += value * right[src + j * colB];
                    }
                }
            }
        });
    }
}
