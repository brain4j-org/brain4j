package org.brain4j.core;

import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

import org.brain4j.core.training.optimizer.impl.Adam;
import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies the CPU Adam update against the individual FP32 tensor operations.
 */
class AdamStepTest {

    @Test
    void matchesTensorUpdatesAcrossBatchesAndRestarts() {
        double beta1 = 0.91;
        double beta2 = 0.9997;
        double epsilon = 1e-8;
        double rate = 0.0003;
        Adam adam = new Adam(rate, beta1, beta2, epsilon);
        Tensor weights = Tensors.zeros(7, 37).transpose().withGrad();
        SplittableRandom random = new SplittableRandom(42);

        for (int run = 0; run < 2; run++) {
            adam.initialize();
            Tensor first = Tensors.zeros(37, 7);
            Tensor second = Tensors.zeros(37, 7);
            double power1 = 1;
            double power2 = 1;

            for (int batch = 1; batch <= 8; batch++) {
                Tensor gradient = Tensors.zeros(7, 37);
                float[] data = gradient.data();

                for (int i = 1; i < data.length; i++) {
                    data[i] = (float) random.nextDouble(-5, 5);
                }

                float[] original = data.clone();
                Tensor normalized = gradient.transpose().div(batch);
                first.mulHere(beta1).addHere(normalized.mul(1 - beta1));
                second.mulHere(beta2).addHere(normalized.mul(normalized).mul(1 - beta2));
                power1 *= beta1;
                power2 *= beta2;
                Tensor denominator = second.div(1 - power2).sqrt().add(epsilon);
                Tensor expected = first.div(1 - power1).div(denominator).mul(rate);

                Tensor update = adam.step(weights, gradient.transpose(), batch);
                assertArrayEquals(expected.data(), update.data());
                assertArrayEquals(original, gradient.data());
                assertTrue(weights.transposed());
                update.fill(0);
                adam.postBatch();
            }
        }
    }

    @Test
    void trackedGradientProducesTheSameDetachedUpdate() {
        Adam adam = new Adam(0.001);
        Tensor gradient = Tensors.ones(3, 5).withGrad();
        Tensor update = adam.step(Tensors.zeros(3, 5), gradient, 2);
        Tensor reference = new Adam(0.001).step(Tensors.zeros(3, 5), gradient.copy(), 2);
        assertArrayEquals(reference.data(), update.data());
        assertFalse(update.usesGrad());
        assertTrue(gradient.usesGrad());
    }
}
