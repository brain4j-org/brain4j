package org.brain4j.math.broadcast;

import java.util.Arrays;

import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.tensor.Tensor;

/**
 * Fast paths for common broadcast shapes. Use it to extend with a new element-wise op.
 */
public abstract class BaseBroadcast implements BroadcastOperation {

    protected final boolean vector = DeviceUtils.isSimdAvailable();

    /**
     * {@inheritDoc}
     */
    @Override
    public final Tensor defaultOp(Tensor A, Tensor B) {
        int[] shapeA = A.shape().dims();
        int[] shapeB = B.shape().dims();

        float[] aData = A.data();
        float[] bData = B.data();

        if (Arrays.equals(shapeA, shapeB)) {
            if (vector) {
                sameShapeSimd(aData, bData);
            } else {
                sameShape(aData, bData);
            }

            return A;
        }

        if (shapeA.length == 2 && shapeB.length == 1 && shapeA[1] == shapeB[0]) {
            if (vector) {
                rowWiseSimd(aData, bData, shapeA[0], shapeA[1]);
            } else {
                rowWise(aData, bData, shapeA[0], shapeA[1]);
            }

            return A;
        }

        if (shapeA.length == 3) {
            int d0 = shapeA[0];
            int d1 = shapeA[1];
            int d2 = shapeA[2];

            // [a, b, c] op [c] broadcasts the last axis across leading rows.
            if (shapeB.length == 1 && shapeA[2] == shapeB[0]) {
                if (vector) {
                    rowWiseSimd(aData, bData, d0 * d1, d2);
                } else {
                    rowWise(aData, bData, d0 * d1, d2);
                }

                return A;
            }

            // [a, b, c] op [b, c] broadcasts one matrix across the batch.
            if (shapeB.length == 2 && shapeA[1] == shapeB[0] && shapeA[2] == shapeB[1]) {
                if (vector) {
                    rowWiseSimd(aData, bData, d0, d1 * d2);
                } else {
                    rowWise(aData, bData, d0, d1 * d2);
                }

                return A;
            }
        }

        // [B, F, H, W] op [F] broadcasts one bias value per feature map.
        if (isBiasShape(shapeA, shapeB)) {
            if (vector) {
                biasSimd(A, B);
            } else {
                bias(A, B);
            }

            return A;
        }

        return fallbackOp(A, B);
    }

    /**
     * Applies the op element-wise on equal shapes.
     */
    protected abstract void sameShape(float[] a, float[] b);

    /**
     * Applies the op element-wise on equal shapes using SIMD.
     */
    protected abstract void sameShapeSimd(float[] a, float[] b);

    /**
     * Applies the op row by row.
     *
     * @param batch row count
     * @param dim row length
     */
    protected abstract void rowWise(float[] a, float[] b, int batch, int dim);

    /**
     * Applies the op row by row using SIMD.
     *
     * @param batch row count
     * @param dim row length
     */
    protected abstract void rowWiseSimd(float[] a, float[] b, int batch, int dim);

    /**
     * Applies the op with a convolutional bias tensor.
     */
    protected abstract void bias(Tensor output, Tensor biasTensor);

    /**
     * Applies the op with a convolutional bias tensor using SIMD.
     */
    protected void biasSimd(Tensor output, Tensor biasTensor) {
        float[] data = output.data();
        float[] bias = biasTensor.data();
        int[] shape = output.shape().dims();
        int width = shape[2] * shape[3];

        for (int batch = 0; batch < shape[0]; batch++) {
            for (int channel = 0; channel < shape[1]; channel++) {
                int offset = (batch * shape[1] + channel) * width;
                applyRow(data, offset, width, bias[channel]);
            }
        }
    }

    /**
     * Combines a contiguous row with one broadcast value in place.
     *
     * @param offset index of the first element in the row
     * @param width number of consecutive elements to update
     */
    protected void applyRow(float[] data, int offset, int width, float value) {
        for (int i = offset; i < offset + width; i++) {
            data[i] = scalar(data[i], value);
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor fallbackOp(Tensor A, Tensor B) {
        int[] shapeA = A.shape().dims();
        int[] shapeB = B.shape().dims();

        float[] aData = A.data();
        float[] bData = B.data();

        int[] broadcastedShape = broadcastShape(shapeA, shapeB);

        if (!Arrays.equals(shapeA, broadcastedShape)) {
            throw new IllegalArgumentException("Broadcast result does not match shape of A! A = " +
                Arrays.toString(shapeA) + ", B = " + Arrays.toString(shapeB));
        }

        int total = A.elements();
        int[] stridesB = B.strides();

        if (total == 0) {
            return A;
        }

        if (aData != bData && applyContiguous(aData, bData, shapeA, shapeB, stridesB)) {
            return A;
        }

        int[] index = new int[shapeA.length];

        for (int i = 0; i < total; i++) {
            unravelIndex(i, shapeA, index);

            int bIndex = 0;

            for (int d = 0; d < shapeA.length; d++) {
                int dimB = shapeB.length - shapeA.length + d;

                if (dimB >= 0 && shapeB[dimB] != 1) {
                    bIndex += index[d] * stridesB[dimB];
                }
            }

            aData[i] = scalar(aData[i], bData[bIndex]);
        }

        return A;
    }

    private boolean applyContiguous(float[] a, float[] b, int[] shapeA, int[] shapeB, int[] stridesB) {
        int length = 1;

        for (int i = shapeB.length - 1; i >= 0; i--) {
            if (shapeB[i] != 1 && stridesB[i] != length) {
                return false;
            }

            length *= shapeB[i];
        }

        if (length != b.length || length == 0) {
            return false;
        }

        // A scalar or a last-axis reduction supplies one value per contiguous row.
        int last = shapeA.length - 1;

        if (length == 1 || (shapeB[shapeB.length - 1] == 1 && length * (long) shapeA[last] == a.length)) {
            int width = a.length / length;

            for (int row = 0; row < length; row++) {
                applyRow(a, row * width, width, b[row]);
            }

            return true;
        }

        // Column scales in a batch of adjacency matrices repeat one row per graph.
        if (shapeA.length == 3 && shapeB.length == 3 && shapeB[0] == shapeA[0]
            && shapeB[1] == 1 && shapeB[2] == shapeA[2]) {
            int width = shapeA[2];
            int offset = 0;

            for (int batch = 0; batch < shapeA[0]; batch++) {
                int start = batch * width;

                for (int row = 0; row < shapeA[1]; row++) {
                    for (int col = 0; col < width; col++) {
                        a[offset] = scalar(a[offset], b[start + col]);
                        offset++;
                    }
                }
            }

            return true;
        }

        // Attention masks repeat a complete trailing matrix across batches and heads.
        int first = 0;

        while (shapeB[first] == 1) {
            first++;
        }

        int start = shapeA.length - shapeB.length + first;

        if (!Arrays.equals(shapeA, start, shapeA.length, shapeB, first, shapeB.length)) {
            return false;
        }

        if (vector) {
            rowWiseSimd(a, b, a.length / length, length);
        } else {
            rowWise(a, b, a.length / length, length);
        }

        return true;
    }

    /**
     * Applies the scalar op to one element pair.
     *
     * @return the combined value
     */
    protected abstract float scalar(float a, float b);
}
