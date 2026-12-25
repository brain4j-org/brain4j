package org.brain4j.core;

import org.brain4j.math.commons.Range;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class TensorArithmeticAutogradTest {
    @Test
    void inplaceAndCopyHaveDistinctBehavior() {
        Tensor x = Tensors.vector(2, 4);
        Tensor result = x.add(3);
        assertArrayEquals(new float[] {2, 4}, x.data());
        assertArrayEquals(new float[] {5, 7}, result.data());
        assertSame(x, x.addHere(3));
        assertArrayEquals(new float[] {5, 7}, x.data());
    }

    @Test
    void rightOperandAndBroadcastGradientsAreTracked() {
        Tensor left = Tensors.create(new int[] {2, 2}, 1, 2, 3, 4);
        Tensor right = Tensors.vector(5, 6).withGrad();
        Tensor output = left.mul(right);
        output.backward(Tensors.ones(2, 2));
        assertArrayEquals(new float[] {4, 6}, right.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {1, 2, 3, 4}, left.data());
    }

    @Test
    void scalarArithmeticAndReductionPropagateGradients() {
        Tensor input = Tensors.create(new int[] {2, 2}, 1, 2, 3, 4).withGrad();
        Tensor output = input.mul(3).add(2).div(2).sum(1, false);
        output.backward(Tensors.ones(2));
        assertArrayEquals(new float[] {1.5f, 1.5f, 1.5f, 1.5f}, input.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {1, 2, 3, 4}, input.data());
    }

    @Test
    void divisionAndSubtractionReduceBroadcastGradients() {
        Tensor x = Tensors.create(new int[] {2, 2}, 4, 6, 8, 12).withGrad();
        Tensor y = Tensors.vector(2, 3).withGrad();
        Tensor result = x.div(y).sub(y);
        result.backward(Tensors.ones(2, 2));
        assertArrayEquals(new float[] {0.5f, 1f / 3, 0.5f, 1f / 3}, x.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {-5, -4}, y.grad().data(), 1e-5f);
    }

    @Test
    void powerOperationsPreserveInputAndDifferentiateBothOperands() {
        Tensor base = Tensors.vector(2, 3).withGrad();
        Tensor exponent = Tensors.vector(3, 2).withGrad();
        Tensor result = base.pow(exponent);
        assertArrayEquals(new float[] {2, 3}, base.data());
        result.backward(Tensors.ones(2));
        assertArrayEquals(new float[] {12, 6}, base.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {(float) (8 * Math.log(2)), (float) (9 * Math.log(3))},
            exponent.grad().data(), 1e-5f);
        Tensor x = Tensors.vector(2, 3);
        assertSame(x, x.powHere(2));
        assertArrayEquals(new float[] {4, 9}, x.data());
    }

    @Test
    void matmulTracksRightOperandWithoutInputGradients() {
        Tensor x = Tensors.create(new int[] {1, 2}, 2, 3);
        Tensor weights = Tensors.create(new int[] {2, 1}, 4, 5).withGrad();
        x.matmul(weights).backward(Tensors.ones(1, 1));
        assertArrayEquals(new float[] {2, 3}, weights.grad().data(), 1e-5f);
    }

    @Test
    void shapeTransformsAndBroadcastPropagateGradients() {
        Tensor x = Tensors.create(new int[] {1, 2}, 1, 2).withGrad();
        Tensor result = x.broadcast(new int[] {3, 2}).transpose().reshape(6);
        result.backward(Tensors.ones(6));
        assertArrayEquals(new float[] {3, 3}, x.grad().data(), 1e-5f);
    }

    @Test
    void softmaxAndVariancePropagateGradients() {
        Tensor x = Tensors.vector(1, 2, 3).withGrad();
        Tensor y = x.softmax();
        y.backward(Tensors.vector(1, 0, 0));
        float first = y.data()[0];
        assertArrayEquals(new float[] {first * (1 - first), -first * y.data()[1], -first * y.data()[2]},
            x.grad().data(), 1e-5f);
        Tensor v = Tensors.vector(1, 2, 3).withGrad();
        v.variance(0, false).backward();
        assertArrayEquals(new float[] {-2f / 3, 0, 2f / 3}, v.grad().data(), 1e-5f);
    }

    @Test
    void concatAndSliceTrackBothOperands() {
        Tensor first = Tensors.vector(1, 2).withGrad();
        Tensor second = Tensors.vector(3, 4).withGrad();
        Tensor result = first.concat(second, 0).slice(Range.interval(1, 3));
        result.backward(Tensors.ones(2));
        assertArrayEquals(new float[] {0, 1}, first.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {1, 0}, second.grad().data(), 1e-5f);
    }

    @Test
    void layerNormAndSqrtTrackGradients() {
        Tensor input = Tensors.vector(1, 4).withGrad();
        input.sqrt().backward(Tensors.ones(2));
        assertArrayEquals(new float[] {0.5f, 0.25f}, input.grad().data(), 1e-5f);
        Tensor normalizedInput = Tensors.vector(1, 2, 4).withGrad();
        Tensor result = normalizedInput.layerNorm(1e-5);
        result.backward(Tensors.ones(3));
        assertArrayEquals(new float[] {0, 0, 0}, normalizedInput.grad().data(), 1e-4f);
    }

    @Test
    void shapePreservingHereOperationsMutateTheReceiver() {
        Tensor x = Tensors.vector(-1, 0, 1);
        assertSame(x, x.reluHere());
        assertArrayEquals(new float[] {0, 0, 1}, x.data());
        assertSame(x, x.softmaxHere());
        assertEquals(1, x.sum().get(), 1e-5);
        Tensor reversed = Tensors.vector(1, 2, 3);
        assertSame(reversed, reversed.flipHere());
        assertArrayEquals(new float[] {3, 2, 1}, reversed.data());
    }

    @Test
    void flipAndSignTrackGradients() {
        Tensor x = Tensors.vector(1, 2, 3).withGrad();
        x.flip().backward(Tensors.vector(1, 2, 3));
        assertArrayEquals(new float[] {3, 2, 1}, x.grad().data());
        Tensor y = Tensors.vector(-2, 0, 2).withGrad();
        y.sign().backward(Tensors.ones(3));
        assertArrayEquals(new float[] {0, 0, 0}, y.grad().data());
    }

    @Test
    void convolutionTracksKernelWhenInputDoesNotTrackGradients() {
        Tensor x = Tensors.create(new int[] {1, 1, 2, 2}, 1, 2, 3, 4);
        Tensor kernel = Tensors.create(new int[] {1, 1, 1, 1}, 2).withGrad();
        x.convolve(kernel, 1).backward(Tensors.ones(1, 1, 2, 2));
        assertArrayEquals(new float[] {10}, kernel.grad().data(), 1e-5f);
    }

    @Test
    void globalReductionsProduceScalarTensorsAndGradients() {
        Tensor x = Tensors.vector(1, 3, 3).withGrad();
        x.max().backward();
        assertArrayEquals(new float[] {0, 0.5f, 0.5f}, x.grad().data());
        Tensor y = Tensors.vector(1, 2, 3).withGrad();
        y.variance().backward();
        assertArrayEquals(new float[] {-2f / 3, 0, 2f / 3}, y.grad().data(), 1e-5f);
        Tensor z = Tensors.vector(1, 2).withGrad();
        z.sum().backward();
        assertArrayEquals(new float[] {1, 1}, z.grad().data(), 1e-5f);
    }

    @Test
    void distanceReturnsDifferentiableScalar() {
        Tensor x = Tensors.vector(3, 4).withGrad();
        Tensor y = Tensors.vector(0, 0).withGrad();
        Tensor distance = x.distance(y);
        assertEquals(5, distance.get(), 1e-5);
        distance.backward();
        assertArrayEquals(new float[] {0.6f, 0.8f}, x.grad().data(), 1e-5f);
        assertArrayEquals(new float[] {-0.6f, -0.8f}, y.grad().data(), 1e-5f);
    }

    @Test
    void customMapRequiresAndUsesDerivative() {
        Tensor x = Tensors.vector(2, 3).withGrad();
        assertThrows(IllegalStateException.class, () -> x.map(v -> v * v));
        x.map(v -> v * v, v -> 2 * v).backward(Tensors.ones(2));
        assertArrayEquals(new float[] {4, 6}, x.grad().data());
        assertArrayEquals(new float[] {2, 3}, x.data());
    }

    @Test
    void powerDerivativeAtZeroWithZeroExponentIsZero() {
        Tensor x = Tensors.vector(0, 2).withGrad();
        x.pow(0).backward(Tensors.ones(2));
        assertArrayEquals(new float[] {0, 0}, x.grad().data(), 1e-5f);
    }
}
