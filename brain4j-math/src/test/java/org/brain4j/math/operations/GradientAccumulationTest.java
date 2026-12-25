package org.brain4j.math.operations;

import org.junit.jupiter.api.Test;

import org.brain4j.math.Tensors;
import org.brain4j.math.commons.Range;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks ownership and accumulation when multiple branches share CPU tensors.
 */
class GradientAccumulationTest {

    @Test
    void keepsGradientsAlreadyReturnedToCallersUnchanged() {
        Tensor leaf = Tensors.zeros(2, 2).withGrad();
        Tensor upstream = Tensors.ones(2, 2);

        leaf.backward(upstream);
        leaf.backward(upstream);
        Tensor saved = leaf.grad();
        leaf.backward(upstream);
        leaf.backward(upstream);

        assertArrayEquals(new float[] {1, 1, 1, 1}, upstream.data());
        assertArrayEquals(new float[] {2, 2, 2, 2}, saved.data());
        assertArrayEquals(new float[] {4, 4, 4, 4}, leaf.grad().data());
    }

    @Test
    void accumulatesOverlappingSlicesOfALazyTranspose() {
        Tensor input = Tensors.create(new int[] {2, 3}, 1, 2, 3, 4, 5, 6).transpose().withGrad();
        Tensor first = input.slice(Range.interval(0, 2));
        Tensor second = input.slice(Range.interval(1, 3));
        Tensor output = first.add(second.mul(3));

        assertArrayEquals(new float[] {7, 19, 11, 23}, output.data());
        output.backward(Tensors.ones(2, 2));
        assertArrayEquals(new float[] {1, 1, 4, 4, 3, 3}, input.grad().data());
        first.fill(0);
        assertTrue(input.transposed());
        assertArrayEquals(new float[] {1, 4, 2, 5, 3, 6}, input.copy().data());
    }

    @Test
    void combinesBothGradientsOfASharedMatrixProduct() {
        Tensor weights = Tensors.create(new int[] {2, 2}, 1, 2, 3, 4).withGrad();
        Tensor product = weights.matmul(weights);
        product.backward(Tensors.ones(2, 2));
        assertArrayEquals(new float[] {7, 11, 9, 13}, weights.grad().data());
    }
}
