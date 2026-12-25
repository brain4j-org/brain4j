package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.commons.D2DFunction;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Differentiable scalar mapping with an explicit derivative.
 *
 * @param function scalar function to apply
 * @param derivative derivative of the scalar function
 */
public record MapOperation(D2DFunction function, D2DFunction derivative) implements Operation {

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
        return inputs[0].copy().mapHere(function);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        return new Tensor[] { gradOutput.mul(inputs[0].copy().mapHere(derivative)) };
    }
}
