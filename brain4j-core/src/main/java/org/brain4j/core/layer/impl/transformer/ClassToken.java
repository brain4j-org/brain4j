package org.brain4j.core.layer.impl.transformer;

import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Prepends a shared trainable classification token to every input sequence.
 *
 * <p>Accepts one input of shape {@code [batch, sequence, embedding]} and
 * returns shape {@code [batch, sequence + 1, embedding]}.
 */
public final class ClassToken extends Layer {

    @Override
    public void build(List<Shape> inputShapes) {
        int width = inputShapes.getFirst().last();
        registerParam("token", Tensors.zeros(1, 1, width));
    }

    @Override
    public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        int width = inputShapes.getFirst().last();
        generateWeights("token", rng, width, width);
    }

    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 1);

        Shape inputShape = inputShapes.getFirst();
        requireRank("input shape (without batch)", inputShape, 2, 2);

        return List.of(Shape.of(inputShape.dim(0) + 1, inputShape.last()));
    }

    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);

        Tensor input = inputs[0];
        requireRank("input", input.shape(), 3, 3);

        Tensor token = param("token").broadcast(new int[] {input.shapeAt(0), 1, input.shapeAt(2)});
        return tensors(token.concat(input, 1));
    }

    @Override
    public ClassToken copy() {
        ClassToken copy = new ClassToken();
        copyParameters(copy);
        return copy;
    }
}
