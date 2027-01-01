package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Scales inputs by root-mean-square with learnable weights.
 * Use it as a lighter normalization in transformer blocks.
 *
 * <p>Accepts one input of shape {@code [batch, ..., features]}.
 * Normalization is applied over the last axis.
 */
public class RMSNorm extends Layer {

    /**
     * Holds the numerical stability term.
     */
    public record Config(double epsilon) {}

    protected final Config config;

    /**
     * Create a layer with default epsilon.
     */
    public RMSNorm() {
        this(new Config(1e-6));
    }

    /**
     * Create a layer with the given epsilon.
     */
    public RMSNorm(double epsilon) {
        this(new Config(epsilon));
    }

    /**
     * Create a layer with the given config.
     */
    public RMSNorm(Config config) {
        this.config = config;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void build(List<Shape> inputShapes) {
        Shape inputShape = inputShapes.getFirst();
        Tensor weights = Tensors.ones(inputShape.last());
        registerParam("weights", weights);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 1);
        requireRank("input shape (without batch)", inputShapes.getFirst(), 1, Integer.MAX_VALUE);

        return List.of(inputShapes.getFirst());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);
        requireRank("input", inputs[0].shape(), 2, Integer.MAX_VALUE);
        Tensor input = inputs[0];
        Tensor weights = param("weights");

        Tensor norm = input.rmsNorm(weights, config.epsilon);

        return tensors(norm);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        RMSNorm copy = new RMSNorm(config);
        copyParameters(copy);

        return copy;
    }

    /**
     * Return the layer config.
     *
     * @return the config
     */
    public Config config() {
        return config;
    }
}
