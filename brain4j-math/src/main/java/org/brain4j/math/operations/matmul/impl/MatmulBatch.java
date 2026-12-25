package org.brain4j.math.operations.matmul.impl;

import java.util.function.IntConsumer;
import java.util.stream.IntStream;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

/** Maps output row or column blocks to input matrices without expanding broadcast axes. */
final class MatmulBatch {

    static final long PARALLEL_THRESHOLD = 64L * 64 * 64;

    /** Computes a disjoint range of rows or columns within one output matrix. */
    @FunctionalInterface
    interface Block {

        /**
         * Processes the half-open interval {@code [start, end)} at the given matrix offsets.
         *
         * @param offsetA first element of the left matrix
         * @param offsetB first element of the right matrix
         * @param offsetC first element of the output matrix
         */
        void compute(int offsetA, int offsetB, int offsetC, int start, int end);
    }

    private final int[] shape;
    private final int[] stridesA;
    private final int[] stridesB;
    private final int rows;
    private final int matrixSize;
    private final int batches;
    private final long work;

    MatmulBatch(Tensor a, Tensor b, Tensor c) {
        shape = c.shape().dims();
        stridesA = batchStrides(a);
        stridesB = batchStrides(b);
        rows = shape[shape.length - 2];
        matrixSize = rows * shape[shape.length - 1];
        batches = matrixSize == 0 ? 0 : c.elements() / matrixSize;
        work = (long) c.elements() * a.shapeAt(-1);
    }

    static float[] buffer(Tensor input) {
        return input instanceof CpuTensor cpu ? cpu.matrixData() : input.data();
    }

    private int[] batchStrides(Tensor input) {
        int[] strides = new int[shape.length - 2];
        int shift = shape.length - input.rank();

        for (int i = shift; i < strides.length; i++) {
            int axis = i - shift;

            if (input.shapeAt(axis) != 1) {
                strides[i] = input.strides()[axis];
            }
        }

        return strides;
    }

    void forEachRowBlock(int blockRows, Block block) {
        forEachBlock(rows, blockRows, block);
    }

    void forEachColumnBlock(int blockCols, Block block) {
        forEachBlock(shape[shape.length - 1], blockCols, block);
    }

    private void forEachBlock(int extent, int blockSize, Block block) {
        int blocks = Math.ceilDiv(extent, blockSize);

        forEach(batches * blocks, work >= PARALLEL_THRESHOLD, index -> {
            int batch = index / blocks;
            int start = index % blocks * blockSize;
            int offsetA = 0;
            int offsetB = 0;

            for (int i = stridesA.length - 1, remaining = batch; i >= 0; i--) {
                int coordinate = remaining % shape[i];
                remaining /= shape[i];
                offsetA += coordinate * stridesA[i];
                offsetB += coordinate * stridesB[i];
            }

            block.compute(offsetA, offsetB, batch * matrixSize, start, start + Math.min(blockSize, extent - start));
        });
    }

    private static void forEach(int count, boolean parallel, IntConsumer action) {
        if (parallel && count > 1) {
            IntStream.range(0, count).parallel().forEach(action);
            return;
        }

        for (int i = 0; i < count; i++) {
            action.accept(i);
        }
    }
}
