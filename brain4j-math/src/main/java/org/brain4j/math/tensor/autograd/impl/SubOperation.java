package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Subtracts two tensors with autograd. Use it to record element-wise
 * subtraction in the computation graph.
 */
public class SubOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().subHere(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        return new Tensor[] {
            AddOperation.reduceTo(gradOutput, inputs[0]),
            AddOperation.reduceOperand(gradOutput.mul(-1.0f), inputs[1])
        };
    }
} 