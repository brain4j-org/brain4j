package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Multiplies two tensors with autograd. Use it to record element-wise products
 * in the computation graph.
 */
public class MulOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().mulHere(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor a = inputs[0].copy();
        Tensor b = inputs[1].copy();

        Tensor gradA = gradOutput.mul(b);
        Tensor gradB = gradOutput.mul(a);

        return new Tensor[] { AddOperation.reduceTo(gradA, a), AddOperation.reduceOperand(gradB, b) };
    }
} 