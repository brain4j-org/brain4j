package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Differentiable reduction along one axis.
 *
 * @param dimension reduction axis
 * @param keepDim whether to retain the reduced dimension
 */
public record SumOperation(int dimension, boolean keepDim) implements Operation {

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
        return inputs[0].copy().sum(dimension, keepDim);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor input = inputs[0];
        int axis = Math.floorMod(dimension, input.rank());
        int[] shape = input.shape().dims().clone();
        shape[axis] = 1;

        Tensor expanded = keepDim ? gradOutput : gradOutput.reshape(shape);

        return new Tensor[] { expanded.broadcast(input.shape().dims()) };
    }
}
