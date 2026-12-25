package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Swaps two axes and reverses the swap during backpropagation.
 *
 * @param dim1 first axis
 * @param dim2 second axis
 */
public record TransposeOperation(int dim1, int dim2) implements Operation {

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
        return input.transpose(dim1, dim2);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        return new Tensor[] { gradOutput.transpose(dim1, dim2) };
    }
}
