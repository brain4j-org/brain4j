package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Records an activation as a single operation in the computation graph.
 *
 * @param activation activation function
 */
public record ActivationOperation(Activation activation) implements Operation {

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
        // Tensor.softmax would otherwise register a second edge to the same logits.
        if (activation instanceof Softmax softmax) {
            return new SoftmaxOperation(softmax.temperature()).compute(inputs);
        }

        return activation.activate(inputs[0]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor gradInput = activation.derivative(inputs[0], output, gradOutput);
        return new Tensor[] { gradInput };
    }
}
