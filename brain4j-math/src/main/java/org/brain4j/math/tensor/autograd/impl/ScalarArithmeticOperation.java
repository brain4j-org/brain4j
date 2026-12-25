package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Differentiable arithmetic with a scalar constant.
 *
 * @param kind arithmetic operation to apply
 * @param value scalar operand
 */
public record ScalarArithmeticOperation(Kind kind, double value) implements Operation {

    /**
     * Selects the scalar arithmetic operation.
     */
    public enum Kind {
        ADD,
        SUBTRACT,
        MULTIPLY,
        DIVIDE
    }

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
        Tensor result = inputs[0].copy();

        return switch (kind) {
            case ADD -> result.addHere(value);
            case SUBTRACT -> result.subHere(value);
            case MULTIPLY -> result.mulHere(value);
            case DIVIDE -> result.divHere(value);
        };
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor grad = gradOutput.copy();

        switch (kind) {
            case ADD, SUBTRACT -> { }
            case MULTIPLY -> grad.mulHere(value);
            case DIVIDE -> grad.divHere(value);
        }

        return new Tensor[] { grad };
    }
}
