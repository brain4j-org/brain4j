package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Divides two tensors with autograd. Use it to record element-wise division
 * in the computation graph.
 */
public class DivOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().divHere(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor a = inputs[0].copy();
        Tensor b = inputs[1].copy();

        Tensor gradA = gradOutput.div(b);
        Tensor gradB = gradOutput.mul(a.div(b.mul(b)).mul(-1.0f));

        return new Tensor[] { AddOperation.reduceTo(gradA, a), AddOperation.reduceOperand(gradB, b) };
    }
} 