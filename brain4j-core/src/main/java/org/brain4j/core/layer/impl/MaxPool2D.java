package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Downsamples spatial inputs with max pooling.
 * Use it after convolutions to reduce size while keeping strong activations.
 *
 * <p>Accepts one input of shape {@code [batch, channels, height, width]}.
 */
public class MaxPool2D extends Layer {

    /**
     * Holds stride and pooling window size.
     */
    public record Config(int stride, int windowHeight, int windowWidth) {}

    protected final Config config;

    /**
     * Create a layer with the given stride and window.
     */
    public MaxPool2D(int stride, int windowHeight, int windowWidth) {
        this(new Config(stride, windowHeight, windowWidth));
    }

    /**
     * Create a layer with the given config.
     */
    public MaxPool2D(Config config) {
        this.config = config;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void build(List<Shape> inputShapes) {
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

        Shape input = inputShapes.getFirst();
        requireRank("input shape (without batch)", input, 3, 3);

        int channels = input.dim(0);
        int height = input.dim(1);
        int width = input.dim(2);

        int outHeight = (height - config.windowHeight) / config.stride + 1;
        int outWidth = (width - config.windowWidth) / config.stride + 1;

        if (outHeight <= 0 || outWidth <= 0) {
            throw Commons.illegalArgument("Negative output dims: outHeight=%s outWidth=%s", outHeight, outWidth);
        }

        return List.of(Shape.of(channels, outHeight, outWidth));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);
        requireRank("input", inputs[0].shape(), 4, 4);
        return tensors(inputs[0].maxPool(config.stride, config.windowHeight, config.windowWidth));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        return new MaxPool2D(config);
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
