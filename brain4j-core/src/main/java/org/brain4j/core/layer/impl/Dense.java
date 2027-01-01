package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.Linear;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Applies an affine projection with bias and activation.
 * Use it as the standard fully connected block in MLPs and heads.
 *
 * <p>Accepts one input of shape {@code [batch, ..., features]}. The optional
 * intermediate axes are preserved and the projection acts on the last axis.
 */
public class Dense extends Layer {

    /**
     * Configures the dense projection.
     *
     * @param outDimension number of output features
     * @param activation function applied after adding the bias
     */
    public record Config(int outDimension, Activation activation) {}

    protected final Config config;

    /**
     * Create a layer with linear activation.
     */
    public Dense(int outDimension) {
        this(new Config(outDimension, new Linear()));
    }

    /**
     * Create a layer with the given activation.
     */
    public Dense(int outDimension, Activation activation) {
        this(new Config(outDimension, activation));
    }

    /**
     * Create a layer with the given config.
     */
    public Dense(Config config) {
        super(config.activation);
        this.config = config;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void build(List<Shape> inputShapes) {
        Shape inputShape = inputShapes.getFirst();

        Tensor weights = projectionWeights(inputShape.last(), config.outDimension);
        Tensor bias = Tensors.zeros(config.outDimension);

        registerParam("weights", weights);
        registerParam("bias", bias);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        generateWeights("weights", rng, inputShapes.getFirst().last(), config.outDimension);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 1);

        Shape inputShape = inputShapes.getFirst();
        requireRank("input shape (without batch)", inputShape, 1, Integer.MAX_VALUE);

        int[] outShape = inputShape.dims().clone();
        outShape[outShape.length - 1] = config.outDimension;

        return List.of(Shape.of(outShape));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);

        Tensor input = inputs[0];
        requireRank("input", input.shape(), 2, Integer.MAX_VALUE);

        Tensor projection = input.linear(param("weights"), param("bias"));

        if (activation.getClass() == Linear.class && !projection.usesGrad()) {
            return tensors(projection);
        }

        return tensors(projection.activate(activation));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Dense copy() {
        Dense copy = new Dense(config);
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
