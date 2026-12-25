package org.brain4j.math.tensor.autograd.impl;

import java.util.Arrays;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Adds two tensors with broadcasting and autograd. Use it to record
 * element-wise addition in the computation graph.
 */
public class AddOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().addHere(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        return new Tensor[] { reduceTo(gradOutput, inputs[0]), reduceOperand(gradOutput, inputs[1]) };
    }

    static Tensor reduceOperand(Tensor grad, Tensor operand) {
        // CPU arithmetic treats [C] as a channel bias on NCHW tensors, even when W equals C.
        if (grad instanceof CpuTensor && grad.rank() == 4 && operand.rank() == 1
            && grad.shapeAt(1) == operand.shapeAt(0)) {
            return grad.sum(0, true).sum(2, true).sum(3, true).reshape(operand.shape().dims());
        }

        return reduceTo(grad, operand);
    }

    /**
     * Reduce a gradient to a broadcasted shape.
     *
     * @param grad upstream gradient
     * @param like tensor defining the target shape
     * @return gradient reduced to the target shape
     */
    static Tensor reduceTo(Tensor grad, Tensor like) {
        if (grad.rank() == like.rank() && Arrays.equals(grad.shape().dims(), like.shape().dims())) {
            return grad.copy();
        }

        Tensor reduced = grad;

        while (reduced.rank() > like.rank()) {
            reduced = reduced.sum(0, false);
        }

        for (int dim = 0; dim < like.rank(); dim++) {
            if (like.shape().dims()[dim] == 1 && reduced.shape().dims()[dim] != 1) {
                reduced = reduced.sum(dim, true);
            }

        }

        return reduced.reshape(like.shape().dims());
    }
}
