package org.brain4j.math.operations;

import java.util.function.BinaryOperator;

import org.junit.jupiter.api.Test;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * Checks broadcast gradients when channel and spatial dimensions differ or coincide.
 */
class BroadcastGradientTest {

    @Test
    void reducesChannelBiasOverBatchAndSpatialAxes() {
        checkBias(Tensor::add, 5);
        checkBias(Tensor::sub, 5);
        checkBias(Tensor::mul, 5);
        checkBias(Tensor::div, 5);
        checkBias(Tensor::pow, 5);
    }

    @Test
    void preservesChannelPrecedenceWhenWidthMatchesChannels() {
        checkBias(Tensor::add, 3);
        checkBias(Tensor::mul, 3);
    }

    @Test
    void explicitBroadcastStillAlignsToTheLastAxis() {
        Tensor vector = Tensors.vector(1, 2, 3).withGrad();
        Tensor output = vector.broadcast(new int[] {1, 3, 1, 3});
        output.backward(Tensors.create(new int[] {1, 3, 1, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9));
        assertArrayEquals(new float[] {12, 15, 18}, vector.grad().data());
    }

    @Test
    void expandsOneAxisWithoutChangingStorageOrder() {
        Tensor rows = Tensors.create(new int[] {2, 1, 2}, 1, 2, 3, 4);
        Tensor repeated = rows.broadcast(new int[] {2, 3, 2});
        assertArrayEquals(new float[] {1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4}, repeated.data());

        Tensor columns = rows.transpose().broadcast(new int[] {2, 2, 3});
        assertArrayEquals(new float[] {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}, columns.data());
        assertArrayEquals(new float[] {1, 2, 3, 4, 1, 2, 3, 4}, rows.broadcast(new int[] {2, 2, 1, 2}).data());
    }

    @Test
    void repeatsUpstreamGradientsAcrossReducedRows() {
        Tensor input = Tensors.ones(2, 2, 3).withGrad();
        input.sum(-1, false).backward(Tensors.create(new int[] {2, 2}, 1, 2, 3, 4));
        assertArrayEquals(new float[] {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}, input.grad().data());
    }

    @Test
    void appliesColumnScalesWithinEachGraph() {
        Tensor batch = Tensors.ones(2, 2, 3).withGrad();
        Tensor scales = Tensors.create(new int[] {2, 1, 3}, 1, 2, 3, 4, 5, 6).withGrad();
        Tensor product = batch.mul(scales);
        float[] expected = {1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6};

        assertArrayEquals(expected, product.data());
        product.backward(Tensors.ones(2, 2, 3));
        assertArrayEquals(expected, batch.grad().data());
        assertArrayEquals(new float[] {2, 2, 2, 2, 2, 2}, scales.grad().data());
    }

    private void checkBias(BinaryOperator<Tensor> operation, int width) {
        Tensor input = Tensors.ones(2, 3, 2, width).mul(2);
        Tensor upstream = Tensors.zerosLike(input);

        for (int i = 0; i < upstream.elements(); i++) {
            upstream.data()[i] = i + 1;
        }

        Tensor bias = Tensors.vector(1, 2, 4).withGrad();
        Tensor explicit = Tensors.vector(1, 2, 4).reshape(1, 3, 1, 1).withGrad();
        Tensor actual = operation.apply(input, bias);
        Tensor expected = operation.apply(input, explicit);
        assertArrayEquals(expected.data(), actual.data());
        actual.backward(upstream);
        expected.backward(upstream);
        assertArrayEquals(explicit.grad().data(), bias.grad().data(), 1e-3f);
    }
}
