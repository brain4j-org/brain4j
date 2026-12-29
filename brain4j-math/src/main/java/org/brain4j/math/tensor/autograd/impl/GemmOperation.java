package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Computes alpha * op(A) * op(B) + beta * C with an optional broadcast addend.
 */
public class GemmOperation implements Operation {

    /** Each transpose applies before multiplication. The addend C is optional. */
    public record Config(boolean transA, boolean transB, float alpha, float beta, boolean hasBias) {}

    private final Config config;
    private final boolean inferTransB;

    /** Retains automatic weight orientation for existing three-input callers. */
    public GemmOperation() {
        this.config = new Config(false, false, 1, 1, true);
        this.inferTransB = true;
    }

    /** Uses the declared orientation even when both matrix dimensions are equal. */
    public GemmOperation(Config config) {
        this.config = config;
        this.inferTransB = false;
    }

    /** Returns the configured transpose flags and coefficients. */
    public Config config() {
        return config;
    }

    /** Resolve the legacy weight orientation before recording the operation. */
    public GemmOperation withExplicitOrientation(Tensor a, Tensor b) {
        if (!inferTransB) {
            return this;
        }
        return new GemmOperation(new Config(false, transposeB(a, b), 1, 1, true));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return config.hasBias ? 3 : 2;
    }

    private boolean transposeB(Tensor a, Tensor b) {
        return inferTransB ? a.shapeAt(-1) != b.shapeAt(-2) : config.transB;
    }

    // Only the enclosing Gemm should contribute gradients to its inputs.
    private static Tensor operand(Tensor input, boolean transpose) {
        if (input.usesGrad()) {
            input = input instanceof CpuTensor cpu ? cpu.detach() : input.copy();
        }
        return transpose ? input.transpose() : input;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        if (inputs.length != requiredInputs()) {
            throw new IllegalArgumentException("Gemm expects " + requiredInputs() + " inputs, got " + inputs.length);
        }

        if (inferTransB) {
            // Let linear() track gradients when compute() is called directly.
            Tensor b = inputs[1];
            return inputs[0].linear(transposeB(inputs[0], b) ? b.transpose() : b, inputs[2]);
        }

        Tensor a = operand(inputs[0], config.transA);
        Tensor b = operand(inputs[1], config.transB);
        Tensor result = a.matmul(b);
        if (config.alpha != 1) {
            result.mulHere(config.alpha);
        }
        if (config.hasBias && config.beta != 0) {
            Tensor c = operand(inputs[2], false);
            result.addHere(config.beta == 1 ? c : c.mul(config.beta));
        }
        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor a = operand(inputs[0], config.transA);
        boolean transB = transposeB(a, inputs[1]);
        Tensor b = operand(inputs[1], transB);
        Tensor grad = config.alpha == 1 ? gradOutput : gradOutput.mul(config.alpha);

        Tensor gradA = grad.matmul(b.transpose());
        Tensor gradB = a.transpose().matmul(grad);
        gradA = AddOperation.reduceTo(config.transA ? gradA.transpose() : gradA, inputs[0]);
        gradB = AddOperation.reduceTo(transB ? gradB.transpose() : gradB, inputs[1]);

        if (!config.hasBias) {
            return new Tensor[] { gradA, gradB };
        }
        Tensor gradC = AddOperation.reduceTo(gradOutput, inputs[2]);
        if (config.beta != 1) {
            gradC.mulHere(config.beta);
        }
        return new Tensor[] { gradA, gradB, gradC };
    }
}
