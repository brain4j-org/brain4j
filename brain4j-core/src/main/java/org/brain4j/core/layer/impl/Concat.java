package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Concatenates inputs along one dimension.
 * Use it to merge parallel branches before downstream layers.
 *
 * <p>Accepts one or more batched inputs of the same rank. Shapes must match
 * on every axis other than the configured concatenation axis.
 */
public class Concat extends Layer {

    /**
     * Holds the concat dimension.
     */
    public record Config(int dimension) {}

    protected final Config config;

    /**
     * Create a layer concatenating on the last dimension.
     */
    public Concat() {
        this(new Config(-1));
    }

    /**
     * Create a layer concatenating on the given dimension.
     */
    public Concat(int dimension) {
        this(new Config(dimension));
    }

    /**
     * Create a layer with the given config.
     */
    public Concat(Config config) {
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
        requireInputCount(inputShapes.size(), 1, Integer.MAX_VALUE);
        Shape first = inputShapes.getFirst();
        int runtimeRank = first.rank() + 1;
        int dimension = config.dimension < 0 ? config.dimension + runtimeRank : config.dimension;
        if (dimension < 0 || dimension >= runtimeRank) {
            throw new IllegalArgumentException("Concat: dimension is out of bounds, got " + config.dimension);
        }
        Shape result = first;
        for (int i = 1; i < inputShapes.size(); i++) {
            Shape next = inputShapes.get(i);
            requireRank("input " + i + " shape (without batch)", next, first.rank(), first.rank());
            for (int axis = 0; axis < first.rank(); axis++) {
                if (axis != dimension - 1 && first.dim(axis) != next.dim(axis)) {
                    throw new IllegalArgumentException("Concat: input " + i + " differs on axis " + (axis + 1));
                }
            }
            if (dimension != 0) {
                result = result.concat(next, dimension - 1);
            }
        }
        return List.of(result);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, Integer.MAX_VALUE);
        Shape first = inputs[0].shape();
        requireRank("input 0", first, 1, Integer.MAX_VALUE);
        int dimension = config.dimension < 0 ? config.dimension + first.rank() : config.dimension;
        if (dimension < 0 || dimension >= first.rank()) {
            throw new IllegalArgumentException("Concat: dimension is out of bounds, got " + config.dimension);
        }
        for (int i = 1; i < inputs.length; i++) {
            Shape next = inputs[i].shape();
            requireRank("input " + i, next, first.rank(), first.rank());
            for (int axis = 0; axis < first.rank(); axis++) {
                if (axis != dimension && first.dim(axis) != next.dim(axis)) {
                    throw new IllegalArgumentException("Concat: input " + i + " differs on axis " + axis);
                }
            }
        }
        return new Tensor[] { Tensors.concat(List.of(inputs), config.dimension) };
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        return new Concat(config);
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
