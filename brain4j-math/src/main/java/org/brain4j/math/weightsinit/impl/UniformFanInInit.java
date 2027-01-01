package org.brain4j.math.weightsinit.impl;

import java.util.random.RandomGenerator;

import org.brain4j.math.weightsinit.WeightInit;

/**
 * Samples uniformly with a symmetric bound of {@code 1 / sqrt(fanIn)}.
 */
public final class UniformFanInInit implements WeightInit {

    /**
     * {@inheritDoc}
     */
    @Override
    public double bound(int input, int output) {
        return 1 / Math.sqrt(input);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double generate(RandomGenerator generator, int input, int output) {
        double bound = bound(input, output);
        return generator.nextDouble(-bound, bound);
    }
}
