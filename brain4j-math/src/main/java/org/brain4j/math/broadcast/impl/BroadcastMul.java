package org.brain4j.math.broadcast.impl;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

import org.brain4j.math.broadcast.BaseBroadcast;
import org.brain4j.math.tensor.Tensor;

/**
 * Broadcast multiplication. Use it to multiply tensors of compatible shapes in place.
 */
public class BroadcastMul extends BaseBroadcast {

    /**
     * {@inheritDoc}
     */
    @Override
    protected void sameShape(float[] a, float[] b) {
        for (int i = 0; i < a.length; i++) {
            a[i] *= b[i];
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void sameShapeSimd(float[] a, float[] b) {
        Simd.rows(a, b, 1, a.length);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void rowWise(float[] a, float[] b, int batch, int dim) {
        for (int r = 0; r < batch; r++) {
            int off = r * dim;

            for (int j = 0; j < dim; j++) {
                a[off + j] *= b[j];
            }
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void rowWiseSimd(float[] a, float[] b, int batch, int dim) {
        Simd.rows(a, b, batch, dim);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void bias(Tensor output, Tensor biasTensor) {
        float[] out = output.data();
        float[] bv = biasTensor.data();
        int[] shape = output.shape().dims();

        int batch = shape[0];
        int filters = shape[1];
        int hw = shape[2] * shape[3];
        int strideB = filters * hw;

        for (int b = 0; b < batch; b++) {
            for (int f = 0; f < filters; f++) {
                int base = b * strideB + f * hw;
                float v = bv[f];

                for (int i = 0; i < hw; i++) {
                    out[base + i] *= v;
                }
            }
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void applyRow(float[] data, int offset, int width, float value) {
        if (vector) {
            Simd.applyRow(data, offset, width, value);
        } else {
            super.applyRow(data, offset, width, value);
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected float scalar(float a, float b) {
        return a * b;
    }

    /**
     * Keeps Vector API references out of the scalar implementation.
     */
    private static final class Simd {

        private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

        private static void rows(float[] a, float[] b, int batch, int dim) {
            int bound = SPECIES.loopBound(dim);

            for (int r = 0; r < batch; r++) {
                int off = r * dim;
                int j = 0;

                for (; j < bound; j += SPECIES.length()) {
                    var va = FloatVector.fromArray(SPECIES, a, off + j);
                    var vb = FloatVector.fromArray(SPECIES, b, j);

                    va.mul(vb).intoArray(a, off + j);
                }

                for (; j < dim; j++) {
                    a[off + j] *= b[j];
                }
            }
        }

        private static void applyRow(float[] data, int offset, int width, float value) {
            int i = 0;
            int bound = SPECIES.loopBound(width);
            var operand = FloatVector.broadcast(SPECIES, value);

            for (; i < bound; i += SPECIES.length()) {
                var current = FloatVector.fromArray(SPECIES, data, offset + i);
                current.mul(operand).intoArray(data, offset + i);
            }

            for (; i < width; i++) {
                data[offset + i] *= value;
            }
        }
    }
}
