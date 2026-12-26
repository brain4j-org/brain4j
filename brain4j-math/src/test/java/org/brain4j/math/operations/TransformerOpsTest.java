package org.brain4j.math.operations;

import java.util.SplittableRandom;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.GELU;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Compares CPU training operations with scalar formulas and explicitly expanded operands.
 */
class TransformerOpsTest {

    @Test
    void decodingRequiresConsistentChunksAndAnOpenSession() {
        Object layer = new Object();
        Tensor qkv = values(2, 2, 24);

        assertThrows(IllegalArgumentException.class, () -> StatesCache.forDecoding(0));
        assertThrows(IllegalStateException.class, () -> StatesCache.withTraining().attend(layer, qkv, 2));
        StatesCache cache = StatesCache.forDecoding(4);

        try (cache) {
            cache.attend(layer, qkv, 2);
            assertThrows(IllegalArgumentException.class, () -> cache.attend(layer, qkv, 2));
            assertThrows(IllegalArgumentException.class, () -> cache.advance(1));
            cache.advance(2);
            assertThrows(IllegalArgumentException.class, () -> cache.attend(layer, qkv, 4));
            assertThrows(IllegalArgumentException.class, () -> cache.attend(layer, values(1, 2, 24), 2));
            cache.attend(layer, qkv, 2);
            cache.advance(2);
            assertThrows(IllegalArgumentException.class, () -> cache.attend(layer, qkv, 2));
        }

        assertThrows(IllegalStateException.class, () -> cache.attend(layer, qkv, 2));
    }

    @Test
    void smallTopKPreservesSortOrderAndTies() {
        float[] data = values(257).data();
        data[4] = Float.NaN;
        data[9] = Float.POSITIVE_INFINITY;
        data[10] = Float.POSITIVE_INFINITY;
        data[12] = data[11] = 42;

        for (int k : new int[] {1, 2, 5, 50, 64}) {
            int[] expected = IntStream.range(0, data.length)
                .boxed()
                .sorted((a, b) -> Float.compare(data[b], data[a]))
                .limit(k)
                .mapToInt(Integer::intValue)
                .toArray();
            assertArrayEquals(expected, Tensors.topK(k, data));
        }
    }

    @Test
    void inferenceLayerNormMatchesTheUnfusedOperations() {
        for (Tensor input : new Tensor[] {values(2, 3, 37), values(4, 17), Tensors.ones(1, 1, 5)}) {
            Tensor scale = values(input.shapeAt(-1));
            Tensor bias = values(input.shapeAt(-1));
            float[] original = input.data().clone();
            Tensor expected = input.layerNorm(1e-5).mul(scale).add(bias);
            Tensor actual = input.layerNorm(scale, bias, 1e-5);

            assertArrayEquals(expected.data(), actual.data(), 1e-6f);
            assertArrayEquals(original, input.data());
        }
    }

    @Test
    void geluMatchesOriginalFormulaAndWeightedGradient() {
        Tensor input = values(17, 513).withGrad();
        Tensor upstream = values(17, 513);
        float[] original = input.data().clone();
        float[] expected = new float[original.length];
        float[] gradient = new float[original.length];
        double scale = Math.sqrt(2 / Math.PI);

        for (int i = 0; i < original.length; i++) {
            double x = original[i];
            double t = Math.tanh(scale * (x + 0.044715 * Math.pow(x, 3)));
            double slope = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * scale * (1 + 3 * 0.044715 * x * x);
            expected[i] = (float) (0.5 * x * (1 + t));
            gradient[i] = (float) slope * upstream.data()[i];
        }

        Tensor output = input.activate(new GELU());
        output.backward(upstream);

        assertArrayEquals(original, input.data());
        assertArrayEquals(expected, output.data());
        assertArrayEquals(gradient, input.grad().data());
    }

    @Test
    void broadcastsRowsMasksAndScalarsWithVectorTails() {
        Tensor input = values(2, 3, 5, 37);
        checkBroadcast(input, Tensors.scalar(2));
        checkBroadcast(input, values(2, 3, 5, 1));
        checkBroadcast(input, values(5, 37));
        checkBroadcast(input, values(1, 1, 5, 37));
        checkBroadcast(input, values(1, 3, 1, 1));
        checkBroadcast(input, values(2, 1, 5, 1));
        checkBroadcast(input, values(1, 3, 1, 37));
        checkBroadcast(input, Tensors.create(new int[] {5, 37}, new int[] {1, 5}, values(37, 5).data()));
        assertThrows(IllegalArgumentException.class, () -> input.add(values(3, 1, 4)));
        assertEquals(0, Tensors.zeros(2, 3, 0).mul(Tensors.zeros(0)).elements());
    }

    @Test
    void channelBiasStillTakesPrecedenceOverLastAxisBroadcast() {
        Tensor input = values(2, 5, 3, 5);
        Tensor bias = values(5);
        Tensor expanded = bias.reshape(1, 5, 1, 1).broadcastLike(input);
        assertArrayEquals(input.add(expanded).data(), input.add(bias).data());
        assertArrayEquals(input.div(expanded).data(), input.div(bias).data());
    }

    @Test
    void reducesContiguousRowsInInputOrder() {
        Tensor input = Tensors.create(new int[] {2, 4, 1}, 1e9f, 1, -1e9f, 3, 2, 1, 0, -4);
        Tensor sum = input.sum(1, true);
        assertArrayEquals(new int[] {2, 1, 1}, sum.shape().dims());
        assertArrayEquals(new float[] {3, -1}, sum.data());
        assertArrayEquals(new float[] {0, 0}, Tensors.zeros(2, 0).sum(-1, false).data());
    }

    @Test
    void preservesHeadContentsWhenSwappingAttentionAxes() {
        Tensor input = values(2, 31, 4, 17);
        Tensor heads = input.transpose(1, 2);
        assertArrayEquals(new int[] {2, 4, 31, 17}, heads.shape().dims());

        for (int row = 0; row < 31; row++) {
            for (int head = 0; head < 4; head++) {
                for (int k = 0; k < 17; k++) {
                    assertEquals(input.get(1, row, head, k), heads.get(1, head, row, k));
                }
            }
        }

        assertArrayEquals(input.data(), heads.transpose(1, 2).data());
    }

    @Test
    void softmaxDoesNotMutateTransposedLogitsOrDetachTheirGradient() {
        Tensor source = values(3, 7).withGrad();
        float[] before = source.data().clone();
        CpuTensor view = (CpuTensor) source.transpose();
        Tensor expected = view.copy().softmax();
        Tensor output = view.activate(new Softmax());

        assertArrayEquals(expected.data(), output.data());
        assertSame(source.data(), view.matrixData());
        assertTrue(view.transposed());
        output.backward(values(7, 3));
        assertArrayEquals(before, source.data());
        assertArrayEquals(view.grad().transpose().data(), source.grad().data());
    }

    private static void checkBroadcast(Tensor input, Tensor other) {
        Tensor expanded = other.broadcastLike(input);
        assertArrayEquals(input.add(expanded).data(), input.add(other).data());
        assertArrayEquals(input.sub(expanded).data(), input.sub(other).data());
        assertArrayEquals(input.mul(expanded).data(), input.mul(other).data());
        assertArrayEquals(input.div(expanded).data(), input.div(other).data());
    }

    private static Tensor values(int... shape) {
        Tensor tensor = Tensors.zeros(shape);
        SplittableRandom random = new SplittableRandom(tensor.elements());
        float[] data = tensor.data();

        for (int i = 0; i < data.length; i++) {
            data[i] = (float) random.nextDouble(-6, 6);
        }

        return tensor;
    }
}
