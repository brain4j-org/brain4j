package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Records a batched matrix product and reduces broadcast gradients to the operand shapes.
 */
public class MatMulOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return operand(inputs[0]).matmul(operand(inputs[1]));
    }

    private static Tensor operand(Tensor input) {
        return input instanceof CpuTensor cpu ? cpu.detach() : input.copy();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor a = operand(inputs[0]);
        Tensor b = operand(inputs[1]);

        Tensor aT = a.transpose();
        Tensor bT = b.transpose();

        Tensor gradA = AddOperation.reduceTo(gradOutput.matmul(bT), a);
        Tensor gradB = AddOperation.reduceTo(aT.matmul(gradOutput), b);

        return new Tensor[] { gradA, gradB };
    }
}
