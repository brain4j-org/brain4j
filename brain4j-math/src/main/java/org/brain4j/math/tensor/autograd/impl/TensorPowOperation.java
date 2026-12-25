package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Differentiable elementwise power with tensor exponents.
 */
public class TensorPowOperation implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return inputs[0].copy().powHere(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor base = inputs[0].copy();
        Tensor exponent = inputs[1].copy();
        Tensor gradBase = gradOutput.mul(base.pow(exponent.sub(1)).mul(exponent));
        Tensor logBase = base.to(null).copy().map(Math::log);

        if (base instanceof GpuTensor gpu) {
            logBase = logBase.to(gpu.device());
        }

        Tensor gradExponent = gradOutput.mul(output.copy().mul(logBase));

        return new Tensor[] {
            AddOperation.reduceTo(gradBase, inputs[0]),
            AddOperation.reduceOperand(gradExponent, inputs[1])
        };
    }
}
