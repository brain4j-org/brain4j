package org.brain4j.core;

import java.io.File;
import java.nio.file.Path;
import java.util.List;
import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.BrainFormat;
import org.brain4j.core.layer.impl.DenseLayer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.core.training.updater.impl.StochasticUpdater;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * Checks scalar and SIMD weight layouts throughout training and persistence.
 */
class ProjectionWeightsTest {

    @Test
    void preservesSeededValuesAndUpdatesTheSameStorage() {
        List<Shape> shapes = List.of(Shape.of(67));
        DenseLayer layer = new DenseLayer(11);
        layer.build(shapes);
        layer.initWeights(shapes, new SplittableRandom(123));
        layer.initAutoGrad();
        CpuTensor weights = (CpuTensor) layer.param("weights");
        float[] storage = weights.matrixData();
        DenseLayer reference = new DenseLayer(11);
        reference.registerParam("weights", Tensors.zeros(67, 11));
        reference.initWeights(shapes, new SplittableRandom(123));
        Tensor expected = reference.param("weights");
        assertArrayEquals(expected.data(), weights.copy().data());

        Tensor input = Tensors.ones(3, 67).withGrad();
        Tensor result = layer.forward(StatesCache.withTraining(), input);
        result.backward(Tensors.ones(3, 11));
        assertArrayEquals(Tensors.ones(67, 11).mul(3).data(), weights.grad().data());

        StochasticUpdater updater = new StochasticUpdater();
        Tensor update = Tensors.zeros(67, 11).set(1, 31, 4);
        updater.change(weights, update);
        updater.postBatch();
        expected.subHere(update);
        assertSame(storage, weights.matrixData());
        assertEquals(DeviceUtils.isSimdAvailable(), weights.transposed());
        assertArrayEquals(expected.data(), weights.copy().data());
        assertArrayEquals(Tensors.ones(3, 67).matmul(expected).data(),
            layer.forward(new StatesCache(), input).data(), 1e-5f);
    }

    @Test
    void preservesWeightLayoutAcrossCopiesAndCheckpoints(@TempDir Path directory) {
        Sequential model = ModelLayout.of(Shape.of(67), new DenseLayer(11)).compile(42);
        Tensor weights = model.layers().getFirst().param("weights");
        Tensor copy = model.layers().getFirst().copy().param("weights");
        assertEquals(DeviceUtils.isSimdAvailable(), copy.transposed());
        assertArrayEquals(weights.copy().data(), copy.data());

        File file = directory.resolve("projection.brain").toFile();
        BrainFormat format = new BrainFormat();
        format.serialize(model, file);
        Sequential restored = format.deserialize(file);
        assertEquals(DeviceUtils.isSimdAvailable(), weights.transposed());
        assertEquals(DeviceUtils.isSimdAvailable(), restored.layers().getFirst().param("weights").transposed());
        Tensor input = Tensors.ones(5, 67);
        assertArrayEquals(model.predict(input).data(), restored.predict(input).data());
    }
}
