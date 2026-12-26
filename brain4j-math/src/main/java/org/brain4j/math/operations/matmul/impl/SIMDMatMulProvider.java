package org.brain4j.math.operations.matmul.impl;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import org.brain4j.math.operations.ParallelTranspose;
import org.brain4j.math.operations.matmul.MatmulProvider;
import org.brain4j.math.tensor.Tensor;

/**
 * Multiplies dense CPU matrices with MatMulUltra's tiled SIMD kernels.
 */
public class SIMDMatMulProvider implements MatmulProvider {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int VL = SPECIES.length();
    private static final int TILE_ROWS = 32;
    private static final int TILE_COLS = 64;

    /**
     * {@inheritDoc}
     */
    @Override
    public void multiply(Tensor a, Tensor b, Tensor c) {
        boolean transposeLeft = a.transposed();
        boolean packed = isMatrixTranspose(b);

        if ((!transposeLeft && !isContiguous(a)) || (!packed && !isContiguous(b))) {
            new NormalMatMulProvider().multiply(a, b, c);
            return;
        }

        int m = a.shapeAt(-2);
        int n = a.shapeAt(-1);
        int p = b.shapeAt(-1);
        float[] left = transposeLeft
            ? ParallelTranspose.transposeMatrices(MatmulBatch.buffer(a), n, m)
            : a.data();
        float[] right = MatmulBatch.buffer(b);
        float[] output = c.data();
        MatmulBatch batch = new MatmulBatch(a, b, c);

        if (packed && m == 1) {
            int bound = SPECIES.loopBound(n);

            batch.forEachColumnBlock(32, (offsetA, offsetB, offsetC, start, end) -> {
                for (int j = start; j < end; j++) {
                    output[offsetC + j] = dot(left, right, offsetA, offsetB + j * n, n, bound);
                }
            });
            return;
        }

        if (!packed && (m < 16 || n < 64 || p < 2 || (long) m * n * p < MatmulBatch.PARALLEL_THRESHOLD)) {
            batch.forEachRowBlock(8, (offsetA, offsetB, offsetC, start, end) ->
                multiplyRows(left, right, output, offsetA, offsetB, offsetC, start, end, n, p));
            return;
        }

        float[] bt = packed ? right : ParallelTranspose.transposeMatrices(right, n, p);

        // Wide projections have too few row blocks to keep all workers busy.
        if ((m < 16 && p > TILE_COLS) || (m <= 128 && p >= 8 * TILE_COLS)) {
            batch.forEachColumnBlock(TILE_COLS, (offsetA, offsetB, offsetC, start, end) ->
                multiplyTiles(left, bt, output, offsetA, offsetB, offsetC, 0, m, start, end, n, p));
            return;
        }

        int blockRows = m < 128 ? 16 : TILE_ROWS;
        batch.forEachRowBlock(blockRows, (offsetA, offsetB, offsetC, start, end) ->
            multiplyTiles(left, bt, output, offsetA, offsetB, offsetC, start, end, 0, p, n, p));
    }

    private static boolean isMatrixTranspose(Tensor input) {
        int rank = input.rank();
        return input.strides()[rank - 2] == 1 && input.strides()[rank - 1] == input.shapeAt(-2);
    }

    private static boolean isContiguous(Tensor input) {
        int stride = 1;

        for (int i = input.rank() - 1; i >= 0; i--) {
            if (input.strides()[i] != stride) {
                return false;
            }

            stride *= input.shapeAt(i);
        }

        return true;
    }

    private static void multiplyRows(float[] a, float[] b, float[] c, int offsetA, int offsetB, int offsetC,
                                     int start, int end, int n, int p) {
        int bound = SPECIES.loopBound(p);

        for (int i = start; i < end; i++) {
            int dst = offsetC + i * p;

            for (int k = 0; k < n; k++) {
                float value = a[offsetA + i * n + k];
                int src = offsetB + k * p;
                int j = 0;

                for (; j < bound; j += VL) {
                    FloatVector vb = FloatVector.fromArray(SPECIES, b, src + j);
                    FloatVector vc = FloatVector.fromArray(SPECIES, c, dst + j);
                    vc.add(vb.mul(value)).intoArray(c, dst + j);
                }

                for (; j < p; j++) {
                    c[dst + j] += value * b[src + j];
                }
            }
        }
    }

    private static void multiplyTiles(float[] a, float[] bt, float[] c, int offsetA, int offsetB, int offsetC,
                                      int start, int end, int firstCol, int lastCol, int n, int p) {
        int bound = SPECIES.loopBound(n);
        int rowLimit = end & ~3;

        for (int col = firstCol; col < lastCol; col += TILE_COLS) {
            int colEnd = Math.min(col + TILE_COLS, lastCol);

            for (int i = start; i < rowLimit; i += 4) {
                int a0 = offsetA + i * n;
                int c0 = offsetC + i * p;
                int j = col;

                for (; j + 3 < colEnd; j += 4) {
                    computeKernel4x4(n, p, bound, a0, offsetB + j * n, c0 + j, a, bt, c);
                }

                if (j + 1 < colEnd) {
                    computeKernel4x2(n, p, bound, a0, offsetB + j * n, c0 + j, a, bt, c);
                    j += 2;
                }

                if (j < colEnd) {
                    for (int r = 0; r < 4; r++) {
                        c[c0 + r * p + j] = dot(a, bt, a0 + r * n, offsetB + j * n, n, bound);
                    }
                }
            }
        }

        for (int i = rowLimit; i < end; i++) {
            for (int j = firstCol; j < lastCol; j++) {
                c[offsetC + i * p + j] = dot(a, bt, offsetA + i * n, offsetB + j * n, n, bound);
            }
        }
    }

    /**
     * Computes a dot product of contiguous vector slices in the same order as packed matmul.
     *
     * @param length number of elements available at both offsets
     * @return the sum of pairwise products
     */
    public static float dot(float[] left, float[] right, int leftOffset, int rightOffset, int length) {
        return dot(left, right, leftOffset, rightOffset, length, SPECIES.loopBound(length));
    }

    private static float dot(float[] a, float[] bt, int row, int col, int n, int bound) {
        FloatVector acc = FloatVector.zero(SPECIES);

        for (int k = 0; k < bound; k += VL) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, row + k);
            FloatVector vb = FloatVector.fromArray(SPECIES, bt, col + k);
            acc = va.fma(vb, acc);
        }

        float sum = acc.reduceLanes(VectorOperators.ADD);

        for (int k = bound; k < n; k++) {
            sum += a[row + k] * bt[col + k];
        }

        return sum;
    }

    private static void computeKernel4x4(int n, int p, int bound, int a0, int b0, int c0,
                                         float[] a, float[] bt, float[] c) {
        int a1 = a0 + n;
        int a2 = a1 + n;
        int a3 = a2 + n;
        int c1 = c0 + p;
        int c2 = c1 + p;
        int c3 = c2 + p;
        int b1 = b0 + n;
        int b2 = b1 + n;
        int b3 = b2 + n;

        FloatVector acc00 = FloatVector.zero(SPECIES);
        FloatVector acc01 = FloatVector.zero(SPECIES);
        FloatVector acc02 = FloatVector.zero(SPECIES);
        FloatVector acc03 = FloatVector.zero(SPECIES);
        FloatVector acc10 = FloatVector.zero(SPECIES);
        FloatVector acc11 = FloatVector.zero(SPECIES);
        FloatVector acc12 = FloatVector.zero(SPECIES);
        FloatVector acc13 = FloatVector.zero(SPECIES);
        FloatVector acc20 = FloatVector.zero(SPECIES);
        FloatVector acc21 = FloatVector.zero(SPECIES);
        FloatVector acc22 = FloatVector.zero(SPECIES);
        FloatVector acc23 = FloatVector.zero(SPECIES);
        FloatVector acc30 = FloatVector.zero(SPECIES);
        FloatVector acc31 = FloatVector.zero(SPECIES);
        FloatVector acc32 = FloatVector.zero(SPECIES);
        FloatVector acc33 = FloatVector.zero(SPECIES);

        for (int k = 0; k < bound; k += VL) {
            FloatVector vb0 = FloatVector.fromArray(SPECIES, bt, b0 + k);
            FloatVector vb1 = FloatVector.fromArray(SPECIES, bt, b1 + k);
            FloatVector vb2 = FloatVector.fromArray(SPECIES, bt, b2 + k);
            FloatVector vb3 = FloatVector.fromArray(SPECIES, bt, b3 + k);

            FloatVector va0 = FloatVector.fromArray(SPECIES, a, a0 + k);
            FloatVector va1 = FloatVector.fromArray(SPECIES, a, a1 + k);
            FloatVector va2 = FloatVector.fromArray(SPECIES, a, a2 + k);
            FloatVector va3 = FloatVector.fromArray(SPECIES, a, a3 + k);

            acc00 = va0.fma(vb0, acc00);
            acc01 = va0.fma(vb1, acc01);
            acc02 = va0.fma(vb2, acc02);
            acc03 = va0.fma(vb3, acc03);

            acc10 = va1.fma(vb0, acc10);
            acc11 = va1.fma(vb1, acc11);
            acc12 = va1.fma(vb2, acc12);
            acc13 = va1.fma(vb3, acc13);

            acc20 = va2.fma(vb0, acc20);
            acc21 = va2.fma(vb1, acc21);
            acc22 = va2.fma(vb2, acc22);
            acc23 = va2.fma(vb3, acc23);

            acc30 = va3.fma(vb0, acc30);
            acc31 = va3.fma(vb1, acc31);
            acc32 = va3.fma(vb2, acc32);
            acc33 = va3.fma(vb3, acc33);
        }

        float s00 = acc00.reduceLanes(VectorOperators.ADD);
        float s01 = acc01.reduceLanes(VectorOperators.ADD);
        float s02 = acc02.reduceLanes(VectorOperators.ADD);
        float s03 = acc03.reduceLanes(VectorOperators.ADD);
        float s10 = acc10.reduceLanes(VectorOperators.ADD);
        float s11 = acc11.reduceLanes(VectorOperators.ADD);
        float s12 = acc12.reduceLanes(VectorOperators.ADD);
        float s13 = acc13.reduceLanes(VectorOperators.ADD);
        float s20 = acc20.reduceLanes(VectorOperators.ADD);
        float s21 = acc21.reduceLanes(VectorOperators.ADD);
        float s22 = acc22.reduceLanes(VectorOperators.ADD);
        float s23 = acc23.reduceLanes(VectorOperators.ADD);
        float s30 = acc30.reduceLanes(VectorOperators.ADD);
        float s31 = acc31.reduceLanes(VectorOperators.ADD);
        float s32 = acc32.reduceLanes(VectorOperators.ADD);
        float s33 = acc33.reduceLanes(VectorOperators.ADD);

        for (int k = bound; k < n; k++) {
            float b0v = bt[b0 + k];
            float b1v = bt[b1 + k];
            float b2v = bt[b2 + k];
            float b3v = bt[b3 + k];

            float a0v = a[a0 + k];
            float a1v = a[a1 + k];
            float a2v = a[a2 + k];
            float a3v = a[a3 + k];

            s00 += a0v * b0v;
            s01 += a0v * b1v;
            s02 += a0v * b2v;
            s03 += a0v * b3v;

            s10 += a1v * b0v;
            s11 += a1v * b1v;
            s12 += a1v * b2v;
            s13 += a1v * b3v;

            s20 += a2v * b0v;
            s21 += a2v * b1v;
            s22 += a2v * b2v;
            s23 += a2v * b3v;

            s30 += a3v * b0v;
            s31 += a3v * b1v;
            s32 += a3v * b2v;
            s33 += a3v * b3v;
        }

        c[c0] = s00;
        c[c0 + 1] = s01;
        c[c0 + 2] = s02;
        c[c0 + 3] = s03;
        c[c1] = s10;
        c[c1 + 1] = s11;
        c[c1 + 2] = s12;
        c[c1 + 3] = s13;
        c[c2] = s20;
        c[c2 + 1] = s21;
        c[c2 + 2] = s22;
        c[c2 + 3] = s23;
        c[c3] = s30;
        c[c3 + 1] = s31;
        c[c3 + 2] = s32;
        c[c3 + 3] = s33;
    }

    private static void computeKernel4x2(int n, int p, int bound, int a0, int b0, int c0,
                                         float[] a, float[] bt, float[] c) {
        int a1 = a0 + n;
        int a2 = a1 + n;
        int a3 = a2 + n;
        int c1 = c0 + p;
        int c2 = c1 + p;
        int c3 = c2 + p;
        int b1 = b0 + n;

        FloatVector acc00 = FloatVector.zero(SPECIES);
        FloatVector acc01 = FloatVector.zero(SPECIES);
        FloatVector acc10 = FloatVector.zero(SPECIES);
        FloatVector acc11 = FloatVector.zero(SPECIES);
        FloatVector acc20 = FloatVector.zero(SPECIES);
        FloatVector acc21 = FloatVector.zero(SPECIES);
        FloatVector acc30 = FloatVector.zero(SPECIES);
        FloatVector acc31 = FloatVector.zero(SPECIES);

        for (int k = 0; k < bound; k += VL) {
            FloatVector vb0 = FloatVector.fromArray(SPECIES, bt, b0 + k);
            FloatVector vb1 = FloatVector.fromArray(SPECIES, bt, b1 + k);

            FloatVector va0 = FloatVector.fromArray(SPECIES, a, a0 + k);
            FloatVector va1 = FloatVector.fromArray(SPECIES, a, a1 + k);
            FloatVector va2 = FloatVector.fromArray(SPECIES, a, a2 + k);
            FloatVector va3 = FloatVector.fromArray(SPECIES, a, a3 + k);

            acc00 = va0.fma(vb0, acc00);
            acc01 = va0.fma(vb1, acc01);

            acc10 = va1.fma(vb0, acc10);
            acc11 = va1.fma(vb1, acc11);

            acc20 = va2.fma(vb0, acc20);
            acc21 = va2.fma(vb1, acc21);

            acc30 = va3.fma(vb0, acc30);
            acc31 = va3.fma(vb1, acc31);
        }

        float s00 = acc00.reduceLanes(VectorOperators.ADD);
        float s01 = acc01.reduceLanes(VectorOperators.ADD);
        float s10 = acc10.reduceLanes(VectorOperators.ADD);
        float s11 = acc11.reduceLanes(VectorOperators.ADD);
        float s20 = acc20.reduceLanes(VectorOperators.ADD);
        float s21 = acc21.reduceLanes(VectorOperators.ADD);
        float s30 = acc30.reduceLanes(VectorOperators.ADD);
        float s31 = acc31.reduceLanes(VectorOperators.ADD);

        for (int k = bound; k < n; k++) {
            float b0v = bt[b0 + k];
            float b1v = bt[b1 + k];

            s00 += a[a0 + k] * b0v;
            s01 += a[a0 + k] * b1v;

            s10 += a[a1 + k] * b0v;
            s11 += a[a1 + k] * b1v;

            s20 += a[a2 + k] * b0v;
            s21 += a[a2 + k] * b1v;

            s30 += a[a3 + k] * b0v;
            s31 += a[a3 + k] * b1v;
        }

        c[c0] = s00;
        c[c0 + 1] = s01;
        c[c1] = s10;
        c[c1 + 1] = s11;
        c[c2] = s20;
        c[c2 + 1] = s21;
        c[c3] = s30;
        c[c3 + 1] = s31;
    }
}
