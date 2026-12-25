package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Differentiable elementwise power with a constant exponent.
 *
 * @param exponent scalar exponent
 */
public record ScalarPowOperation(double exponent) implements Operation {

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
        return inputs[0].copy().powHere(exponent);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor derivative = exponent == 0 ? inputs[0].copy().mul(0)
            : inputs[0].copy().powHere(exponent - 1).mul(exponent);

        return new Tensor[] { gradOutput.mul(derivative) };
    }
}
