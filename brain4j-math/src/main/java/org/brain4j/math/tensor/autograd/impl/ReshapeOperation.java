package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Reshapes a tensor with autograd. Use it to record shape changes in the
 * computation graph.
 *
 * @param newShape target dimensions, with 0 copying an input axis and -1 inferring one size
 */
public record ReshapeOperation(int[] newShape) implements Operation {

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
        Tensor input = inputs[0];
        // The usual training path already supplies concrete dimensions.
        boolean concrete = true;

        for (int dim : newShape) {
            if (dim <= 0) {
                concrete = false;
                break;
            }
        }

        if (concrete) {
            return input.copy().reshape(newShape);
        }

        int[] dims = newShape.clone();
        int inferred = -1;
        int knownSize = 1;

        for (int i = 0; i < dims.length; i++) {
            if (dims[i] == 0 && i < input.rank()) {
                dims[i] = input.shapeAt(i);
            }

            if (dims[i] == -1 && inferred == -1) {
                inferred = i;
            } else if (dims[i] > 0) {
                knownSize = Math.multiplyExact(knownSize, dims[i]);
            } else {
                throw new IllegalArgumentException("Invalid reshape dimension at axis " + i);
            }
        }

        if (inferred != -1) {
            dims[inferred] = input.elements() / knownSize;
        }

        return input.copy().reshape(dims);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor input = inputs[0];
        int[] oldShape = input.shape().dims();

        return new Tensor[] { gradOutput.reshape(oldShape) };
    }
}
