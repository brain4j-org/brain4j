package org.brain4j.math.operations.matmul;

import java.util.Random;

import org.junit.jupiter.api.Test;

import org.brain4j.math.Tensors;
import org.brain4j.math.commons.Range;
import org.brain4j.math.operations.matmul.impl.NormalMatMulProvider;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Checks CPU matrix products, batch broadcasting and gradient reduction. */
class MatmulTest {

    @Test
    void broadcastsBothOperandsAcrossTilesAndVectorTails() {
        int m = 67;
        int n = 69;
        int p = 71;
        Tensor a = randomTensor(2, 1, m, n);
        Tensor b = randomTensor(1, 3, n, p);
        float[] expected = new float[2 * 3 * m * p];

        for (int x = 0; x < 2; x++) {
            for (int y = 0; y < 3; y++) {
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < p; j++) {
                        double sum = 0;

                        for (int k = 0; k < n; k++) {
                            sum += (double) a.data()[(x * m + i) * n + k] * b.data()[(y * n + k) * p + j];
                        }

                        expected[((x * 3 + y) * m + i) * p + j] = (float) sum;
                    }
                }
            }
        }

        checkProduct(a, b, new int[] {2, 3, m, p}, expected);
    }

    @Test
    void alignsDifferentBatchRanksFromTheRight() {
        Tensor a = Tensors.create(new int[] {2, 1, 2, 1, 1}, 2, 3, 5, 7);
        Tensor b = Tensors.create(new int[] {3, 1, 1, 1}, 10, 20, 30);
        float[] expected = {20, 30, 40, 60, 60, 90, 50, 70, 100, 140, 150, 210};
        int[] shape = {2, 3, 2, 1, 1};
        checkProduct(a, b, shape, expected);
        checkProduct(b, a, shape, expected);
    }

    @Test
    void repacksUpdatedWeightsForMatchingBatches() {
        Tensor a = Tensors.ones(2, 64, 64);
        Tensor b = Tensors.ones(2, 64, 64);
        Tensor first = a.matmul(b);
        b.set(4, 1, 0, 3);
        Tensor expected = Tensors.ones(2, 64, 64).mul(64);
        assertArrayEquals(expected.data(), first.data());

        for (int i = 0; i < 64; i++) {
            expected.set(67, 1, i, 3);
        }

        checkProduct(a, b, expected.shape().dims(), expected.data());
    }

    @Test
    void sharesMatrixAcrossAllBatches() {
        Tensor a = Tensors.create(new int[] {2, 1, 2}, 1, 2, 3, 4);
        Tensor b = Tensors.create(new int[] {2, 2}, 1, 2, 4, 8);
        checkProduct(a, b, new int[] {2, 1, 2}, new float[] {9, 18, 19, 38});
        checkProduct(b.transpose(), a.transpose(), new int[] {2, 2, 1}, new float[] {9, 18, 19, 38});
    }

    @Test
    void keepsTransposeLazyAcrossMatmulAndAutograd() {
        Tensor input = Tensors.create(new int[] {1, 3}, 2, 1, 3).withGrad();
        Tensor keys = Tensors.create(new int[] {2, 3}, 1, 2, 3, 4, 5, 6).withGrad();
        CpuTensor view = (CpuTensor) keys.transpose();
        Tensor output = input.matmul(view);
        assertArrayEquals(new float[] {13, 31}, output.data());
        assertSame(keys.data(), view.matrixData());
        assertArrayEquals(new int[] {1, 3}, view.strides());

        output.backward(Tensors.ones(1, 2));
        assertArrayEquals(new float[] {5, 7, 9}, input.grad().data());
        assertArrayEquals(new float[] {2, 1, 3, 2, 1, 3}, keys.grad().data());
        assertSame(keys.data(), view.matrixData());
    }

    @Test
    void materializesInLogicalOrderOnlyWhenNeeded() {
        Tensor source = Tensors.create(new int[] {2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor view = source.transpose();
        assertSame(source.data(), view.transpose().data());
        assertArrayEquals(new float[] {2, 5, 3, 6}, view.slice(Range.interval(1, 3)).data());
        float[] expected = {1, 4, 2, 5, 3, 6};
        assertArrayEquals(expected, view.copy().data());
        assertTrue(view.transposed());
        assertArrayEquals(expected, view.reshape(6).data());
        assertFalse(view.transposed());
        assertArrayEquals(new int[] {2, 1}, view.strides());
        assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, source.data());
    }

    @Test
    void splitsWideSingleRowProjectionsAcrossColumns() {
        Tensor a = randomTensor(3, 1, 257);
        Tensor b = randomTensor(521, 257).transpose();
        Tensor expected = Tensors.zeros(3, 1, 521);
        new NormalMatMulProvider().multiply(a, b, expected);
        assertArrayEquals(expected.data(), a.matmul(b).data(), 1e-5f);
        assertTrue(b.transposed());
    }

    @Test
    void partitionsWideBatchedProjectionsWithPartialRowsAndColumns() {
        Tensor a = randomTensor(2, 35, 91);
        Tensor b = randomTensor(519, 91).transpose();
        Tensor expected = Tensors.zeros(2, 35, 519);
        new NormalMatMulProvider().multiply(a, b, expected);
        assertArrayEquals(expected.data(), a.matmul(b).data(), 1e-5f);
        assertTrue(b.transposed());
    }

    @Test
    void respectsStridedViews() {
        Tensor a = Tensors.create(new int[] {2, 2}, new int[] {1, 2}, 1, 2, 3, 4);
        Tensor b = Tensors.create(new int[] {2, 2}, new int[] {1, 2}, 5, 6, 7, 8);
        checkProduct(a, b, new int[] {2, 2}, new float[] {23, 31, 34, 46});
    }

    @Test
    void reducesBroadcastGradients() {
        Tensor a = Tensors.ones(2, 1, 3, 4).withGrad();
        Tensor b = Tensors.ones(5, 4, 2).withGrad();
        Tensor result = a.matmul(b);
        result.backward(Tensors.ones(2, 5, 3, 2));
        assertArrayEquals(Tensors.ones(2, 1, 3, 4).mul(10).data(), a.grad().data());
        assertArrayEquals(Tensors.ones(5, 4, 2).mul(6).data(), b.grad().data());
    }

    @Test
    void handlesEmptyDimensions() {
        checkProduct(Tensors.zeros(0, 3, 2), Tensors.ones(1, 2, 3), new int[] {0, 3, 3}, new float[0]);
        checkProduct(Tensors.zeros(3, 0), Tensors.zeros(0, 2), new int[] {3, 2}, new float[6]);
    }

    @Test
    void rejectsIncompatibleOrOversizedProducts() {
        assertThrows(IllegalArgumentException.class, () -> Tensors.ones(3).matmul(Tensors.ones(3, 2)));
        assertThrows(IllegalArgumentException.class, () -> Tensors.ones(3, 2).matmul(Tensors.ones(3, 2)));
        assertThrows(IllegalArgumentException.class, () -> Tensors.ones(2, 3, 2).matmul(Tensors.ones(3, 2, 1)));
        assertThrows(IllegalArgumentException.class, () -> Tensors.ones(65536, 1).matmul(Tensors.ones(1, 65536)));
    }

    private static Tensor randomTensor(int... shape) {
        Tensor tensor = Tensors.zeros(shape);
        Random random = new Random(tensor.elements());

        for (int i = 0; i < tensor.elements(); i++) {
            tensor.data()[i] = random.nextFloat() - 0.5f;
        }

        return tensor;
    }

    private static void checkProduct(Tensor a, Tensor b, int[] shape, float[] expected) {
        Tensor result = a.matmul(b);
        assertArrayEquals(shape, result.shape().dims());
        assertArrayEquals(expected, result.data(), 1e-5f);

        Tensor scalar = Tensors.zeros(shape);
        new NormalMatMulProvider().multiply(a, b, scalar);
        assertArrayEquals(expected, scalar.data(), 1e-5f);
    }
}
