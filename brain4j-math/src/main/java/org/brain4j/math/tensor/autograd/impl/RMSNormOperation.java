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
        Tensor input = inputs[0].copy();
        return input.divHere(rmsOf(input)).mulHere(alignScale(input, inputs[1]));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor input = inputs[0];
        Tensor weight = inputs[1];

        Tensor upstream = gradOutput.copy();
        Tensor rms = rmsOf(input.copy());
        Tensor normalized = input.copy().div(rms);

        Tensor gradWeight = AddOperation.reduceTo(upstream.mul(normalized), weight);
        // Scale the copy without recording another dependency on the learned weight
        Tensor weightedUpstream = upstream.mulHere(alignScale(input, weight));
        Tensor correction = weightedUpstream.mul(normalized).mean(-1, true);
        Tensor gradInput = weightedUpstream.sub(normalized.mul(correction)).div(rms);

        return new Tensor[] {gradInput, gradWeight};
    }

    private static Tensor alignScale(Tensor input, Tensor weight) {
        if (input.rank() == 4 && weight.rank() == 1) {
            // A plain vector can also broadcast as an NCHW channel scale
            return weight.copy().reshape(1, 1, 1, weight.shapeAt(0));
        }

        return weight;
    }

    private Tensor rmsOf(Tensor owned) {
        int features = owned.shape().dims()[owned.rank() - 1];
        Tensor meanSq = owned.mul(owned).sum(-1, true).div(features);
        return meanSq.add(epsilon).sqrt();
    }
}
