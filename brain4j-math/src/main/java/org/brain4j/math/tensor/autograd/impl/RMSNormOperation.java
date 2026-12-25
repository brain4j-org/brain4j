package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Applies RMS normalization with a scale weight. Use it to record normalized
 * transforms in the computation graph.
 *
 * @param epsilon stability term
 */
public record RMSNormOperation(double epsilon) implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        Tensor rms = rmsOf(inputs[0].copy());
        return inputs[0].copy().div(rms).mul(inputs[1]);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor x = inputs[0];
        Tensor w = inputs[1];

        Tensor go = gradOutput.copy();
        Tensor rms = rmsOf(x.copy());
        Tensor xh = x.copy().div(rms);

        Tensor gradW = AddOperation.reduceTo(go.mul(xh), w);

        int features = x.shape().dims()[x.rank() - 1];
        Tensor meanGoXh = go.mul(xh).sum(-1, true).div(features);
        Tensor dx = go.sub(xh.mul(meanGoXh)).mul(w).div(rms);

        return new Tensor[] { dx, gradW };
    }

    private Tensor rmsOf(Tensor owned) {
        int features = owned.shape().dims()[owned.rank() - 1];
        Tensor meanSq = owned.mul(owned).sum(-1, true).div(features);
        return meanSq.add(epsilon).sqrt();
    }
}
