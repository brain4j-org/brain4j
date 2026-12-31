package org.brain4j.math.loss.impl;

import org.brain4j.math.loss.LossFunction;
import org.brain4j.math.tensor.Tensor;

/**
 * Binary cross-entropy with optional class weights. Use it for binary or multi-label classification.
 */
public record BinaryCrossEntropy(Tensor classWeights) implements LossFunction {

    /**
     * Creates an unweighted binary cross-entropy.
     */
    public BinaryCrossEntropy() {
        this(null);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double calculate(Tensor actual, Tensor predicted) {
        double loss = 0.0;
        int numClasses = actual.shapeAt(actual.rank() - 1);

        for (int i = 0; i < actual.elements(); i++) {
            double y = actual.get(i);
            double p = predicted.get(i);
            double w = 1.0;

            if (classWeights != null) {
                int cls = numClasses == 1 ? (y >= 0.5 ? 1 : 0) : i % numClasses;
                w = classWeights.get(cls);
            }

            loss -= w * (y * Math.log(p + 1e-15) + (1 - y) * Math.log(1 - p + 1e-15));
        }

        return loss / actual.shapeAt(0);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor delta(Tensor output, Tensor target, Tensor derivative) {
        Tensor error = output.sub(target);

        if (classWeights == null) {
            return error;
        }

        float w0 = classWeights.get(0);
        float w1 = classWeights.get(1);

        Tensor oneMinusTarget = target.mul(-1).add(1);
        Tensor weightOne = target.mul(w1);
        Tensor weightZero = oneMinusTarget.mul(w0);
        Tensor W = weightOne.add(weightZero);

        return error.mul(W);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public boolean isRegression() {
        return false;
    }
}
