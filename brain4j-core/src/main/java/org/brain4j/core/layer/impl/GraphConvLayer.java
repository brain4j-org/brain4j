package org.brain4j.core.layer.impl;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.Linear;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

import java.util.List;
import java.util.random.RandomGenerator;

/**
 * Aggregates neighboring node features with a normalized graph convolution.
 * Accepts features {@code [batch, nodes, features]} and adjacency matrices
 * {@code [batch, nodes, nodes]}, and returns the projected features followed
 * by the unchanged adjacency tensor.
 * <p>
 * Adds self-loops and applies symmetric degree normalization before projecting
 * the features with learnable weights, bias and an activation function.
 */
public class GraphConvLayer extends Layer {

    /**
     * Holds the output feature count and activation function.
     *
     * @param outDimension number of output features per node
     * @param activation activation applied to the projected features
     */
    public record Config(int outDimension, Activation activation) {}

    protected final Config config;

    /**
     * Create a layer with linear activation.
     *
     * @param outDimension number of output features per node
     */
    public GraphConvLayer(int outDimension) {
        this(new Config(outDimension, new Linear()));
    }

    /**
     * Create a layer with the given activation.
     *
     * @param outDimension number of output features per node
     * @param activation activation applied to the projected features
     */
    public GraphConvLayer(int outDimension, Activation activation) {
        this(new Config(outDimension, activation));
    }

    /**
     * Create a layer with the given config.
     */
    public GraphConvLayer(Config config) {
        super(config.activation);
        this.config = config;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void build(List<Shape> inputShapes) {
        var inputShape = inputShapes.getFirst();

        var weights = Tensors.zeros(inputShape.last(), config.outDimension);
        var bias = Tensors.zeros(config.outDimension);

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
        requireInputCount(inputShapes.size(), 2, 2);

        // Inputs are composed by the features (nodes) and the connections (adjacency)
        var features = inputShapes.get(0);
        var adjacency = inputShapes.get(1);

        requireRank("features shape (without batch)", features, 2, 2);
        requireRank("adjacency shape (without batch)", adjacency, 2, 2);

        if (adjacency.dim(0) != adjacency.dim(1)
            || features.dim(0) != adjacency.dim(0)) {
            throw new IllegalArgumentException("GraphConvLayer: adjacency must be square and match the number of nodes");
        }

        return List.of(Shape.of(features.dim(0), config.outDimension), adjacency);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 2, 2);

        var features = inputs[0];
        var adjacency = inputs[1];

        requireRank("features", features.shape(), 3, 3);
        requireRank("adjacency", adjacency.shape(), 3, 3);

        if (features.shapeAt(0) != adjacency.shapeAt(0)
            || features.shapeAt(1) != adjacency.shapeAt(1)
            || adjacency.shapeAt(1) != adjacency.shapeAt(2)) {
            throw new IllegalArgumentException("GraphConvLayer: adjacency must match the feature batch and nodes and be square");
        }

        // Add a connection between each node and itself
        Tensor identity = Tensors.eye(adjacency.shapeAt(1));

        if (adjacency instanceof GpuTensor gpu) {
            identity = identity.to(gpu.device());
        }

        Tensor adjusted = adjacency.add(identity);

        // Calculate the degree of each node by summing every value for each row
        Tensor degrees = adjusted.sum(2, false); // [batch, nodes]

        for (float degree : degrees.data()) {
            if (!Float.isFinite(degree) || degree <= 0) {
                throw new IllegalArgumentException("GraphConvLayer: node degrees after self-loops must be finite and positive");
            }
        }

        int batch = adjacency.shapeAt(0);
        int nodes = adjacency.shapeAt(1);

        Tensor inverse = degrees.pow(-0.5); // Normalization: 1/sqrt(d)

        // We don't need to create the diagonal matrix, broadcasting handles it
        Tensor rowScale = inverse.reshape(batch, nodes, 1);
        Tensor columnScale = inverse.reshape(batch, 1, nodes);
        Tensor normalized = adjusted.mul(rowScale).mul(columnScale);

        Tensor weights = param("weights");
        Tensor bias = param("bias");

        Tensor output = normalized
            .matmul(features)
            .matmul(weights)
            .add(bias);

        return tensors(output.activate(activation), adjacency);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        GraphConvLayer copy = new GraphConvLayer(config.outDimension, activation);
        copyParameters(copy);
        return copy;
    }

    /**
     * Return the layer config.
     *
     * @return the output feature count and current activation
     */
    public Config config() {
        return new Config(config.outDimension, activation);
    }
}
