package org.brain4j.core;

import java.io.File;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.BrainFormat;
import org.brain4j.core.importing.format.impl.OnnxFormat;
import org.brain4j.core.layer.Layer;
import org.brain4j.core.layer.impl.ConvLayer;
import org.brain4j.core.layer.impl.DenseLayer;
import org.brain4j.core.layer.impl.RMSNormLayer;
import org.brain4j.core.layer.impl.transformer.ClassTokenLayer;
import org.brain4j.core.layer.impl.transformer.PosEncodeLayer;
import org.brain4j.core.layer.impl.transformer.Transformer;
import org.brain4j.core.layer.impl.utility.SliceLayer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Swish;
import org.brain4j.math.commons.Range;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks the saved parameter values and configuration of native checkpoints.
 */
class CheckpointPersistenceTest {

    @TempDir
    Path directory;

    @Test
    void transformerRestoresAllParameterOwnersAndNormalizationSettings() {
        Transformer.Config config = new Transformer.Config(4, 8, 2, 0.2, true, new Swish(),
            () -> new RMSNormLayer(0.002));
        Transformer.Decoder decoder = new Transformer.Decoder(config);
        Transformer.Encoder encoder = new Transformer.Encoder(4, 2, 0);
        Sequential model = ModelLayout.of(Shape.of(3, 4), encoder, decoder).compile(735);
        encoder.sublayers().get("attention").freeze();
        decoder.sublayers().get("gate_proj").param("bias").fill(0.4f);
        decoder.freeze();

        Sequential restored = roundTrip(model);
        Tensor x = Tensors.create(new int[] {1, 3, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        assertArrayEquals(model.predict(new StatesCache(), x)[0].data(),
            restored.predict(new StatesCache(), x)[0].data(), 1e-5f);

        Transformer.Encoder first = assertInstanceOf(Transformer.Encoder.class, restored.layers().getFirst());
        assertTrue(first.sublayers().get("attention").frozen());
        assertFalse(first.sublayers().get("up_proj").frozen());
        Transformer.Decoder loaded = assertInstanceOf(Transformer.Decoder.class, restored.layers().getLast());
        RMSNormLayer norm = assertInstanceOf(RMSNormLayer.class, loaded.sublayers().get("norm1"));
        assertEquals(0.002, norm.config().epsilon());
        assertTrue(loaded.frozen());

        decoder.sublayers().forEach((key, original) -> {
            Layer owner = loaded.sublayers().get(key);
            assertTrue(owner.frozen());
            original.parameters().forEach((name, value) -> {
                assertFalse(owner.param(name).usesGrad());
                assertArrayEquals(value.data(), owner.param(name).data());
            });
        });
    }

    @Test
    void positionalRowsSurviveCompilationAndReload() {
        Tensor rows = Tensors.create(new int[] {2, 2}, 3, 7, -1, 5);
        Sequential model = ModelLayout.of(Shape.of(2, 2), new PosEncodeLayer(2, 2, rows).freeze()).compile(42);
        Sequential restored = roundTrip(model);
        assertTrue(restored.layers().getFirst().frozen());
        assertArrayEquals(rows.data(), restored.predict(new StatesCache(), Tensors.zeros(1, 2, 2))[0].data());
    }

    @Test
    void classificationTokenIsSharedTrainableAndSaved() {
        ClassTokenLayer layer = new ClassTokenLayer();
        Sequential model = ModelLayout.of(Shape.of(2, 2), layer).compile(42);
        Tensor token = layer.param("token");
        token.set(7, 0, 0, 0);
        token.set(9, 0, 0, 1);
        Tensor inputs = Tensors.create(new int[] {2, 2, 2}, 1, 2, 3, 4, 5, 6, 8, 10);

        Tensor output = model.predict(new StatesCache(true), inputs)[0];
        float[] expected = {7, 9, 1, 2, 3, 4, 7, 9, 5, 6, 8, 10};
        assertArrayEquals(expected, output.data());
        output.backward(Tensors.ones(2, 3, 2));
        assertArrayEquals(new float[] {2, 2}, token.grad().data());

        Sequential restored = roundTrip(model);
        assertArrayEquals(expected, restored.predict(inputs).data());
    }

    @Test
    void serializationPreservesDenseLayoutAndCopiedActivation() {
        DenseLayer layer = new DenseLayer(32, new ReLU());
        Sequential model = ModelLayout.of(Shape.of(128), layer).compile(735);
        layer.freeze();
        CpuTensor weights = (CpuTensor) layer.param("weights");
        boolean packed = weights.transposed();
        Sequential loaded = roundTrip(model);
        new OnnxFormat().serialize(model.graph(), directory.resolve("dense.onnx").toFile());
        assertEquals(packed, weights.transposed());
        Layer copy = loaded.graph().copy().layers().getFirst();
        assertTrue(copy.frozen());
        assertInstanceOf(ReLU.class, copy.activation());
        assertEquals(packed, ((CpuTensor) copy.param("weights")).transposed());
    }

    @Test
    void convolutionAndSliceKeepTheirConfiguration() {
        Sequential model = ModelLayout.of(Shape.of(1, 6, 6),
            new ConvLayer(2, 3, 3, 1, 1, new ReLU()),
            new SliceLayer(Range.all(), Range.all(), new Range(0, 4, 2))).compile(735);
        Sequential loaded = roundTrip(model);
        assertEquals(1, ((ConvLayer) loaded.layers().getFirst()).config().padding());
        assertEquals(2, ((SliceLayer) loaded.layers().getLast()).ranges()[2].step());
        Tensor x = Tensors.ones(1, 1, 6, 6);
        assertArrayEquals(model.predict(new StatesCache(), x)[0].data(), loaded.predict(new StatesCache(), x)[0].data());
    }

    private Sequential roundTrip(Sequential model) {
        File file = directory.resolve("model.brain").toFile();
        BrainFormat format = new BrainFormat();
        format.serialize(model, file);
        return format.deserialize(file);
    }
}
