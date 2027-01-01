package org.brain4j.core.layer.impl.utility;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

/**
 * Removes size-one dimensions from inputs.
 * Use it to drop dummy axes before dense or loss layers.
 *
 * <p>Accepts one or more batched inputs. A specific squeeze axis must have
 * size one in each input. A configuration of {@code -1} removes all
 * size-one sample axes.
 */
public class Squeeze extends Layer {

    /**
     * Holds the dimension to squeeze, or -1 for all.
     */
    public record Config(int dimension) {}

    protected final Config config;

    /**
     * Create a layer squeezing the given dimension.
     */
    public Squeeze(int dimension) {
        this(new Config(dimension));
    }

    /**
     * Create a layer with the given config.
     */
    public Squeeze(Config config) {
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
        if (inputShapes.isEmpty()) {
            throw Commons.illegalArgument("Layer requires at least 1 input but 0 were given!");
        }

        return inputShapes.stream().map(this::squeezeShape).toList();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        Tensor[] results = new Tensor[inputs.length];

        for (int i = 0; i < inputs.length; i++) {
            Tensor input = inputs[i];

            if (config.dimension == -1) {
                int[] shape = input.shape().dims();
                int[] newShape = new int[shape.length];
                int count = 0;

                for (int d = 0; d < shape.length; d++) {
                    if (d == 0 || shape[d] != 1) {
                        newShape[count++] = shape[d];
                    }
                }

                if (count == shape.length) {
                    results[i] = input;
                } else {
                    int[] compact = new int[count];
                    System.arraycopy(newShape, 0, compact, 0, count);
                    results[i] = input.reshape(compact);
                }
            } else {
                int dim = config.dimension;

                if (config.dimension >= 0 && input.rank() > 1) {
                    dim = config.dimension + 1;
                }

                results[i] = input.squeeze(dim);
            }
        }

        return results;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        return new Squeeze(config);
    }

    /**
     * Return the layer config.
     *
     * @return the config
     */
    public Config config() {
        return config;
    }

    private Shape squeezeShape(Shape inputShape) {
        if (config.dimension == -1) {
            List<Integer> kept = new ArrayList<>();

            for (int dim : inputShape.dims()) {
                if (dim != 1) {
                    kept.add(dim);
                }
            }

            int[] out = new int[kept.size()];

            for (int i = 0; i < kept.size(); i++) {
                out[i] = kept.get(i);
            }

            return Shape.of(out);
        }

        int rank = inputShape.rank();
        int dimIndex = config.dimension < 0 ? Math.floorMod(config.dimension, rank) : config.dimension;

        if (dimIndex < 0 || dimIndex >= rank) {
            throw Commons.illegalArgument("Squeeze dimension %s is out of range for rank %s", config.dimension, rank);
        }

        if (inputShape.dim(dimIndex) != 1) {
            throw Commons.illegalArgument("Dimension %s is not 1 and cannot be squeezed", dimIndex);
        }

        int[] dims = inputShape.dims();
        int[] out = new int[dims.length - 1];

        for (int i = 0, j = 0; i < dims.length; i++) {
            if (i == dimIndex) {
                continue;
            }

            out[j++] = dims[i];
        }

        return Shape.of(out);
    }
}
