package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;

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
        Tensor input = inputs[0] instanceof CpuTensor cpu ? cpu.detach() : inputs[0].copy();
        return input.softmax(temperature);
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
