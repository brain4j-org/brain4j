package org.brain4j.core;

import java.util.List;

import org.brain4j.core.layer.Node;
import org.brain4j.core.layer.impl.GraphConvLayer;
import org.brain4j.core.layer.impl.utility.SelectLayer;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.core.training.optimizer.impl.GradientDescent;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.ListDataSource;
import org.brain4j.math.data.Sample;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.loss.impl.MeanSquaredError;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GraphConvLayerTest {
    private static GraphConvLayer layer() {
        GraphConvLayer layer = new GraphConvLayer(1);
        layer.build(List.of(Shape.of(2, 1), Shape.of(2, 2)));
        layer.param("weights").set(1, 0, 0);
        layer.param("bias").set(0, 0);
        return layer;
    }

    private static Tensor features() {
        return Tensors.create(new int[] {1, 2, 1}, 2, 4);
    }

    private static Tensor adjacency(float[] data) {
        return Tensors.create(new int[] {1, 2, 2}, data);
    }

    @Test
    void returnsNormalizedFeaturesAndCorrectShapes() {
        GraphConvLayer layer = layer();
        var shapes = layer.inferOutputShapes(List.of(Shape.of(2, 1), Shape.of(2, 2)));
        assertArrayEquals(new int[] {2, 1}, shapes.get(0).dims());
        assertArrayEquals(new int[] {2, 2}, shapes.get(1).dims());
        Tensor adj = adjacency(new float[] {0, 1, 1, 0});
        Tensor[] outputs = layer.forward(null, features(), adj);
        assertArrayEquals(new float[] {3, 3}, outputs[0].data(), 1e-5f);
        assertSame(adj, outputs[1]);
    }

    @Test
    void supportsNonContiguousAdjacency() {
        Tensor adj = adjacency(new float[] {0.2f, 0.6f, 0.3f, 0.1f}).transpose();
        float[] actual = layer().forward(null, features(), adj)[0].data();
        float[] expected = layer().forward(null, features(),
            adjacency(new float[] {0.2f, 0.3f, 0.6f, 0.1f}))[0].data();
        assertArrayEquals(expected, actual, 1e-5f);
        assertArrayEquals(new int[] {2, 5}, new GraphConvLayer(5).inferOutputShapes(
            List.of(Shape.of(2, 1), Shape.of(2, 2))).getFirst().dims());
    }

    @Test
    void rejectsInvalidDegrees() {
        assertThrows(IllegalArgumentException.class, () -> layer().forward(null, features(),
            adjacency(new float[] {-1, 0, 0, 0})));
    }

    @Test
    void adjacencyGradientMatchesFiniteDifferences() {
        float[] values = {0.2f, 0.6f, 0.3f, 0.1f};
        GraphConvLayer layer = layer();
        Tensor adj = adjacency(values.clone()).withGrad();
        Tensor output = layer.forward(null, features(), adj)[0];
        output.backward(Tensors.create(new int[] {1, 2, 1}, 0.7f, -0.4f));
        float[] gradient = adj.grad().data();
        float step = 0.001f;

        for (int i = 0; i < values.length; i++) {
            float original = values[i];
            values[i] = original + step;
            float plus = objective(values);
            values[i] = original - step;
            float minus = objective(values);
            values[i] = original;

            assertEquals((plus - minus) / (2 * step), gradient[i], 0.002f, "edge " + i);
        }
    }

    private static float objective(float[] values) {
        float[] output = layer().forward(null, features(), adjacency(values))[0].data();
        return 0.7f * output[0] - 0.4f * output[1];
    }

    @Test
    void parameterGradientsDoNotRequireInputGradients() {
        GraphConvLayer layer = layer();
        layer.initAutoGrad();
        Tensor output = layer.forward(null, features(), adjacency(new float[] {0, 1, 1, 0}))[0];
        output.backward(Tensors.ones(1, 2, 1));
        assertEquals(6, layer.param("weights").grad().get(0, 0), 1e-5);
        assertEquals(2, layer.param("bias").grad().get(0), 1e-5);
    }
    @Test
    void learnsNodeRegressionAndProducesFiniteGradients() {
        GraphConvLayer layer = layer();
        layer.param("weights").set(0, 0, 0);
        layer.param("bias").set(0, 0);
        layer.initAutoGrad();

        Tensor input = Tensors.create(new int[] {1, 2, 1}, -1, 1);
        Tensor adjacency = adjacency(new float[] {0, 0.25f, 0.25f, 0});
        Tensor target = Tensors.create(new int[] {1, 2, 1}, -0.2f, 2.2f);
        float firstLoss = Float.NaN;
        float lastLoss = Float.NaN;

        for (int step = 0; step < 150; step++) {
            layer.resetGrad();

            Tensor output = layer.forward(null, input, adjacency)[0];
            Tensor loss = output.sub(target).pow(2).mean();
            float value = loss.get();

            assertTrue(Float.isFinite(value), "loss at step " + step);

            if (step == 0) {
                firstLoss = value;
            }

            lastLoss = value;
            loss.backward();

            Tensor weightGradient = layer.param("weights").grad();
            Tensor biasGradient = layer.param("bias").grad();
            assertNotNull(weightGradient);
            assertNotNull(biasGradient);
            assertTrue(Float.isFinite(weightGradient.get(0, 0)));
            assertTrue(Float.isFinite(biasGradient.get(0)));

            if (step == 0) {
                assertNotEquals(0, weightGradient.get(0, 0));
                assertNotEquals(0, biasGradient.get(0));
            }

            layer.param("weights").subHere(weightGradient.mul(0.05));
            layer.param("bias").subHere(biasGradient.mul(0.05));
        }

        assertTrue(lastLoss < firstLoss * 0.01f,
            "loss should decrease: " + firstLoss + " -> " + lastLoss);
    }

    @Test
    void featureGradientMatchesFiniteDifferences() {
        GraphConvLayer layer = layer();
        Tensor input = features().withGrad();
        Tensor adj = adjacency(new float[] {0.2f, 0.6f, 0.3f, 0.1f});
        Tensor output = layer.forward(null, input, adj)[0];
        output.backward(Tensors.create(new int[] {1, 2, 1}, 0.7f, -0.4f));

        float[] gradient = input.grad().data();
        float[] values = {2, 4};
        float step = 0.001f;

        for (int i = 0; i < values.length; i++) {
            float original = values[i];
            values[i] = original + step;
            float plus = featureObjective(values, adj);
            values[i] = original - step;
            float minus = featureObjective(values, adj);
            values[i] = original;

            assertEquals((plus - minus) / (2 * step), gradient[i], 0.002f, "feature " + i);
        }
    }

    private static float featureObjective(float[] values, Tensor adjacency) {
        Tensor input = Tensors.create(new int[] {1, 2, 1}, values.clone());
        float[] output = layer().forward(null, input, adjacency)[0].data();

        return 0.7f * output[0] - 0.4f * output[1];
    }

    @Test
    void trainerReducesLossForGraphModel() {
        Node features = Node.input(Shape.of(2, 1));
        Node adjacency = Node.input(Shape.of(2, 2));
        GraphConvLayer layer = new GraphConvLayer(1);
        Node convolution = layer.apply(features, adjacency);
        Graph graph = Graph.of(new SelectLayer(0).apply(convolution));

        layer.param("weights").set(0, 0, 0);
        layer.param("bias").set(0, 0);

        Tensor input = Tensors.create(new int[] {2, 1}, -1, 1);
        Tensor edges = Tensors.create(new int[] {2, 2}, 0, 0.25f, 0.25f, 0);
        Tensor target = Tensors.create(new int[] {2, 1}, -0.2f, 2.2f);
        Sample sample = new Sample(new Tensor[] {input, edges}, new Tensor[] {target});
        ListDataSource data = new ListDataSource(List.of(sample), false, 1);
        Trainer trainer = Trainer.of(graph, TrainingConfig.of(new MeanSquaredError(), new GradientDescent(0.05)));

        Tensor batchInput = input.reshape(1, 2, 1);
        Tensor batchEdges = edges.reshape(1, 2, 2);
        Tensor batchTarget = target.reshape(1, 2, 1);
        float initial = graph.predict(new StatesCache(false), batchInput, batchEdges)[0]
            .sub(batchTarget).pow(2).mean().get();

        trainer.fit(data, 150);

        float result = graph.predict(new StatesCache(false), batchInput, batchEdges)[0]
            .sub(batchTarget).pow(2).mean().get();
        assertTrue(Float.isFinite(result));
        assertTrue(result < initial * 0.01f, "loss should decrease: " + initial + " -> " + result);
    }

}
