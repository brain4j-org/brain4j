package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Applies layer normalization with scale and bias. Use it to record normalized
 * affine transforms in the computation graph.
 *
 * @param epsilon stability term
 */
public record LayerNormOperation(double epsilon) implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return 3;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        Tensor normed = inputs[0].copy().layerNorm(epsilon);
        return normed.mul(inputs[1]).add(inputs[2]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor x = inputs[0];
        Tensor w = inputs[1];

        int features = x.shape().dims()[x.rank() - 1];

        Tensor go = gradOutput.copy();
        Tensor xx = x.copy();

        Tensor mu = xx.sum(-1, true).div(features);
        Tensor xc = xx.sub(mu);
        Tensor variance = xc.mul(xc).sum(-1, true).div(features);
        Tensor std = variance.add(epsilon).sqrt();
        Tensor xh = xc.div(std);

        Tensor gradW = AddOperation.reduceTo(go.mul(xh), w);
        Tensor gradB = AddOperation.reduceTo(go.copy(), inputs[2]);

        Tensor meanGo = go.sum(-1, true).div(features);
        Tensor meanGoXh = go.mul(xh).sum(-1, true).div(features);
        Tensor dx = go.sub(meanGo).sub(xh.mul(meanGoXh)).mul(w).div(std);

        return new Tensor[] { dx, gradW, gradB };
    }
}
