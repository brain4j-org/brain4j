package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Differentiable softmax over the last dimension.
 *
 * @param temperature softmax temperature
 */
public record SoftmaxOperation(double temperature) implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return 1;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().softmax(temperature);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor y = output.copy();
        Tensor weighted = gradOutput.mul(y);
        Tensor total = weighted.sum(-1, true);

        return new Tensor[] { weighted.sub(y.mul(total)).div(temperature) };
    }
}
