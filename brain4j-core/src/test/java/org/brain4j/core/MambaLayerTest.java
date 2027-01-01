package org.brain4j.core;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.codec.layer.MambaCodec;
import org.brain4j.core.importing.format.impl.BrainFormat;
import org.brain4j.core.importing.io.LayerIO;
import org.brain4j.core.layer.Node;
import org.brain4j.core.layer.impl.Dense;
import org.brain4j.core.layer.impl.mamba.Mamba1;
import org.brain4j.core.layer.impl.mamba.Mamba2;
import org.brain4j.core.layer.impl.mamba.Mamba3;
import org.brain4j.core.layer.impl.mamba.MambaLayer;
import org.brain4j.core.layer.impl.transformer.Embedding;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.core.training.optimizer.impl.Adam;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.data.ListDataSource;
import org.brain4j.math.data.Sample;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.loss.impl.CrossEntropy;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.weightsinit.impl.UniformXavierInit;

import static org.brain4j.math.commons.Range.all;
import static org.brain4j.math.commons.Range.interval;
import static org.junit.jupiter.api.Assertions.*;

class MambaLayerTest {

    private static List<MambaLayer> mixers() {
        return List.of(new Mamba1(4), new Mamba2(4, 2), new Mamba3(4, 2, 1), new Mamba3(4, 2, 2));
    }

    @Test
    void matchesPyTorchOutputsAndGradients() {
        // FP64 PyTorch, depthwise conv1d and a dense causal SSD matrix for v2/v3.
        // Three tokens exercise both endpoints of the v3 update and the gradient through the previous drive.
        check(new Mamba1(4),
            new float[] {-0.016640343f, -0.010850704f, 0.024423672f, 0.009127248f, -0.022774759f, -0.012156044f},
            new float[] {0.004392091f, -0.007617639f, 0.005832292f, -0.011139537f, -0.005005146f, 0.010008543f},
            new float[] {2.140885e-5f, 1.853152e-5f, -1.059697e-5f, -4.664668e-6f});
        check(new Mamba2(4, 2),
            new float[] {0.859663117f, 0.564300162f, -0.74466652f, -1.2321183f, 0.623795864f, 0.536557804f},
            new float[] {-0.092283773f, -0.114993888f, -0.184082581f, -0.149382654f, -0.413862876f, -0.106378894f},
            new float[] {-0.011876114f, 0.011540806f});
        check(new Mamba3(4, 2, 1),
            new float[] {-0.18978427f, -0.152795662f, -0.027108556f, -0.030337026f, -0.080903685f, -0.072681123f},
            new float[] {-0.088598726f, -0.091866317f, -0.03367512f, -0.034004131f, 0.08479903f, 0.08141708f},
            new float[] {-0.003314245f, -0.011303204f});
        check(new Mamba3(4, 2, 2),
            new float[] {-0.004892119f, -0.004182839f, -0.000514767f, -0.002390848f, -0.004869199f, -0.005179861f},
            new float[] {-0.000158939f, -0.003643231f, 0.002547408f, -0.000101547f, -0.002038512f, 0.004155291f},
            new float[] {1.661055e-5f, -0.001534257f});
    }

    private static void check(MambaLayer layer, float[] y, float[] dx, float[] dBias) {
        var model = ModelLayout.of(Shape.of(3, 2), layer).compile(0);
        layer.parameters().forEach((key, w) -> fill(w, key.length(), key.contains("norm") || key.equals("D") ? 1 : 0));
        Tensor input = fill(Tensors.zeros(1, 3, 2), 0.4, 0.1);
        Tensor output = model.predict(StatesCache.withTraining(), input)[0];
        output.backward(fill(Tensors.zerosLike(input), -0.2, 0));
        assertArrayEquals(y, output.data(), 1e-6f);
        assertArrayEquals(dx, input.grad().data(), 1e-6f);
        assertArrayEquals(dBias, layer.param("dt_bias").grad().data(), 1e-7f);
        // A missing parameter update can leave the output and the input gradient unchanged.
        if (layer.config().version() == 1) {
            assertEquals(-8.771722e-6f, layer.param("A_log").grad().data()[1], 1e-9f);
            assertEquals(-0.002741333f, layer.param("conv_weight").grad().data()[12], 1e-7f);
            assertEquals(0.03737082f, layer.param("conv_bias").grad().data()[0], 1e-7f);
        } else if (layer.config().version() == 2) {
            assertEquals(0.004357426f, layer.param("A_log").grad().data()[0], 1e-7f);
            assertEquals(-0.20367463f, layer.param("conv_weight").grad().data()[39], 1e-6f);
            assertEquals(1.1710828f, layer.param("conv_bias").grad().data()[3], 1e-6f);
        } else if (layer.config().mimoRank() == 2) {
            assertEquals(0.002593352f, layer.param("mimo_x").grad().data()[0], 1e-7f);
            assertEquals(-0.001583188f, layer.param("mimo_z").grad().data()[0], 1e-7f);
            assertEquals(-0.001560442f, layer.param("mimo_o").grad().data()[0], 1e-7f);
        }
        layer.parameters().forEach((key, w) -> {
            assertNotNull(w.grad(), key);
            assertArrayEquals(w.shape().dims(), w.grad().shape().dims(), key);
        });
    }

    private static Tensor fill(Tensor tensor, double phase, double shift) {
        float[] x = tensor.data();
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) (shift + 0.51 * Math.sin(1.37 * i + phase));
        }
        return tensor;
    }

    @Test
    void promptAndUnevenChunksMatchOneCausalPass() {
        for (MambaLayer layer : mixers()) {
            var model = ModelLayout.of(Shape.of(7, 4), layer).compile(42);
            layer.param("dt_bias").fill(0.1f);
            Tensor x = fill(Tensors.zeros(2, 7, 4), 0, 0);
            Tensor full = model.predict(x);
            assertArrayEquals(x.shape().dims(), full.shape().dims());

            try (var cache = StatesCache.forDecoding(7)) {
                for (int rows : new int[] {2, 1, 4}) {
                    var range = interval(cache.position(), cache.position() + rows);
                    Tensor chunk = model.predict(cache, x.slice(all(), range))[0];
                    assertFalse(chunk.usesGrad());
                    assertArrayEquals(full.slice(all(), range).data(), chunk.data(), 1e-6f);
                    cache.advance(rows);
                }
                assertThrows(IllegalArgumentException.class, () -> model.predict(cache, x));
            }
            try (var fresh = StatesCache.forDecoding(7)) {
                assertArrayEquals(full.data(), model.predict(fresh, x)[0].data(), 1e-6f);
            }
        }
    }

    @Test
    void trainingUpdatesTheMixerAndTokenEmbeddings() {
        for (MambaLayer layer : mixers()) {
            var embedding = new Embedding(4, 4);
            var model = ModelLayout.of(Shape.of(3), embedding, layer, new Dense(4, new Softmax())).compile(42);
            float[] tokens = embedding.param("weights").copy().data();
            float[] steps = layer.param("dt_bias").copy().data();
            Tensor target = Tensors.zeros(3, 4).set(1, 0, 1).set(1, 1, 2).set(1, 2, 3);
            Sample sample = new Sample(Tensors.vector(0, 1, 2), target);
            Trainer trainer = Trainer.of(model, TrainingConfig.of(new CrossEntropy(), new Adam(0.001)));
            trainer.fit(new ListDataSource(List.of(sample), false, 1), 2);
            assertFalse(Arrays.equals(tokens, embedding.param("weights").data()));
            assertFalse(Arrays.equals(steps, layer.param("dt_bias").data()));
            for (float value : model.predict(Tensors.create(new int[] {1, 3}, 0, 1, 2)).data()) {
                assertTrue(Float.isFinite(value));
            }
        }
    }

    @Test
    void copyAndCheckpointPreserveTheMixer(@TempDir Path directory) {
        File file = directory.resolve("mamba.brain").toFile();
        var format = new BrainFormat();
        for (MambaLayer layer : mixers()) {
            var model = ModelLayout.of(Shape.of(5, 4), layer).compile(7);
            layer.param("dt_bias").fill(-0.5f);
            layer.freeze();
            format.serialize(model, file);
            var loaded = format.deserialize(file);
            Tensor x = fill(Tensors.zeros(2, 5, 4), 0, 0);
            Tensor expected = model.predict(x);
            for (var other : List.of(layer.copy(), (MambaLayer) loaded.layers().getFirst())) {
                assertEquals(layer.getClass(), other.getClass());
                assertEquals(layer.config(), other.config());
                assertEquals(layer.weightInit().getClass(), other.weightInit().getClass());
                assertTrue(other.frozen());
                assertArrayEquals(expected.data(), other.forward(new StatesCache(), x).data(), 1e-6f);
                assertNotSame(layer.param("in_proj").data(), other.param("in_proj").data());
            }
        }
    }

    @Test
    void sharedMixerKeepsSeparateStateAtEachGraphNode() {
        var layer = new Mamba3(4, 2, 2);
        Shape shape = Shape.of(5, 4);
        ModelLayout.of(shape, layer).compile(42);
        layer.freeze();

        Node inputNode = Node.input(shape);
        Graph graph = Graph.of(layer.apply(layer.apply(inputNode)));
        Tensor input = fill(Tensors.zeros(1, 5, 4), 0.4, 0.1);
        Tensor full = graph.predict(new StatesCache(), input)[0];

        try (var cache = StatesCache.forDecoding(5)) {
            for (int length : new int[] {2, 3}) {
                var range = interval(cache.position(), cache.position() + length);
                Tensor chunk = graph.predict(cache, input.slice(all(), range))[0];
                assertArrayEquals(full.slice(all(), range).data(), chunk.data(), 1e-6f);
                cache.advance(length);
            }
        }
    }

    @Test
    void duplicateOrSkippedChunksCannotSilentlyChangeState() {
        for (var layer : mixers()) {
            var model = ModelLayout.of(Shape.of(3, 4), layer).compile(42);
            layer.freeze();
            Tensor token = Tensors.ones(1, 1, 4);
            var cache = StatesCache.forDecoding(3);
            model.predict(cache, token);
            assertThrows(IllegalStateException.class, () -> model.predict(cache, token));
            cache.advance(1);
            cache.advance(1);
            assertThrows(IllegalStateException.class, () -> model.predict(cache, token));
            cache.close();
            assertThrows(IllegalStateException.class, () -> model.predict(cache, token));
        }
    }

    @Test
    void invalidBatchLeavesTheNextChunkUntouched() {
        var model = ModelLayout.of(Shape.of(3, 4), new Mamba1(8), new Mamba2(8, 2), new Mamba3(8, 2, 2)).compile(7);
        Tensor x = fill(Tensors.zeros(1, 3, 4), 0.2, 0.1);
        Tensor full = model.predict(x);
        try (var cache = StatesCache.forDecoding(3)) {
            model.predict(cache, x.slice(all(), interval(0, 1)));
            cache.advance(1);
            assertThrows(IllegalArgumentException.class, () -> model.predict(cache, Tensors.ones(2, 2, 4)));
            Tensor next = model.predict(cache, x.slice(all(), interval(1, 2)))[0];
            assertArrayEquals(full.slice(all(), interval(1, 2)).data(), next.data(), 1e-6f);
            cache.advance(1);
        }
    }

    @Test
    void constantInputKeepsTheSameRelativeRotationAtLongOffsets() {
        int time = 32768;
        for (int rank : new int[] {1, 2}) {
            var layer = new Mamba3(8, 4, rank);
            var model = ModelLayout.of(Shape.of(time, 2), layer).compile(17);
            layer.freeze();
            layer.param("dt_bias").fill(1.2f);
            layer.param("in_proj").fill(0.47f);
            layer.param("out_proj").fill(0.5f);
            float[] y = model.predict(Tensors.ones(1, time, 2)).data();
            // After the initial transient only the angle difference between tokens matters.
            for (int i = 128; i < y.length; i++) {
                assertEquals(y[128], y[i], 4e-5f);
            }
        }
    }

    @Test
    void seededProjectionsUseTheReferenceFanInBound() {
        for (var layer : mixers()) {
            ModelLayout.of(Shape.of(3, 64), layer).compile(42);
            for (String key : List.of("in_proj", "out_proj", "x_proj")) {
                Tensor w = layer.param(key);
                if (key.equals("x_proj") && !(layer instanceof Mamba1)) {
                    assertNull(w);
                    continue;
                }
                assertNotNull(w, key);
                double bound = 1 / Math.sqrt(w.shapeAt(0));
                boolean nonzero = false;
                for (float value : w.copy().data()) {
                    assertTrue(Math.abs(value) <= bound, key);
                    nonzero |= value != 0;
                }
                assertTrue(nonzero, key);
            }
        }
    }

    @Test
    void usesExplicitXavierInitializationForPackedProjections() {
        var mixer = new Mamba1(4);
        var initializer = new UniformXavierInit();
        mixer.weightInit(initializer);
        var shapes = List.of(Shape.of(3, 64));
        mixer.build(shapes);
        mixer.initWeights(shapes, new Random(42));

        Tensor weights = mixer.param("in_proj");
        var expectedRng = new Random(42);
        for (int row = 0; row < weights.shapeAt(0); row++) {
            for (int column = 0; column < weights.shapeAt(1); column++) {
                float expected = (float) initializer.generate(expectedRng, weights.shapeAt(0), weights.shapeAt(1));
                assertEquals(expected, weights.get(row, column));
            }
        }
    }

    @Test
    void readsMambaCheckpointWithCustomConfig() throws IOException {
        var node = BrainFormat.MAPPER.readTree("""
            {
                "type": "mamba",
                "config": {
                    "version": 2,
                    "state_size": 6,
                    "expand": 1,
                    "head_dim": 4,
                    "conv_width": 1,
                    "mimo_rank": 1
                }
            }
            """);
        var mixer = assertInstanceOf(Mamba2.class, LayerIO.parse(node));
        assertEquals(new MambaLayer.Config(2, 6, 1, 4, 1, 1), mixer.config());
    }

    @Test
    void missingRequiredProjectionNamesTheParameter() {
        var layer = new Mamba1(4);
        var shapes = List.of(Shape.of(3, 8));
        layer.build(shapes);
        layer.parameters().remove("x_proj");
        var error = assertThrows(IllegalStateException.class, () -> layer.initWeights(shapes, new Random(42)));
        assertTrue(error.getMessage().contains("x_proj"));
    }

    @Test
    void concreteMixersShareTheCheckpointFormat() {
        for (var mixer : mixers()) {
            assertEquals("mamba", LayerIO.type(mixer));
        }
        assertThrows(IllegalArgumentException.class, () -> new Mamba1(new Mamba2(4, 2).config()));
        assertThrows(IllegalArgumentException.class, () -> new Mamba2(new Mamba3(4, 2, 1).config()));
        assertThrows(IllegalArgumentException.class, () -> new Mamba3(new Mamba1(4).config()));
    }

    @Test
    void rejectsLossyCheckpointConversions() {
        var codec = new MambaCodec();
        var valid = BrainFormat.MAPPER.createObjectNode();
        codec.write(new Mamba3(8, 4, 1), valid);
        for (var invalid : List.of(valid.deepCopy().put("version", 3.9), valid.deepCopy().put("version", 4),
            valid.deepCopy().put("state_size", 4294967304L), valid.deepCopy().putNull("conv_width"),
            valid.deepCopy().put("mimo_rank", "1"), valid.deepCopy().without("head_dim"))) {
            assertThrows(IllegalArgumentException.class, () -> codec.parse(invalid));
        }
    }

    @Test
    void oneLayoutAcceptsDifferentSequenceLengths() {
        for (var mixer : mixers()) {
            var model = ModelLayout.of(Shape.of(-1), new Embedding(4, 4), mixer, new Dense(4)).compile(42);
            Tensor tokens = Tensors.create(new int[] {1, 5}, 0, 2, 1, 3, 0);
            Tensor full = model.predict(tokens);
            assertArrayEquals(new int[] {1, 5, 4}, full.shape().dims());
            for (int n : new int[] {1, 3}) {
                var range = interval(0, n);
                Tensor prefix = model.predict(tokens.slice(all(), range));
                assertArrayEquals(full.slice(all(), range).data(), prefix.data(), 1e-6f);
            }
        }
    }

    @Test
    void futureTokensAndOtherSequencesCannotChangeThePrefix() {
        for (var mixer : mixers()) {
            var model = ModelLayout.of(Shape.of(9, 4), mixer).compile(42);
            mixer.param("dt_bias").fill(0.3f);
            Tensor x = fill(Tensors.zeros(2, 9, 4), 0.5, 0.2);
            float[] prefix = Arrays.copyOf(model.predict(x).data(), 4 * 5);
            Arrays.fill(x.data(), prefix.length, x.elements(), -7.0f);
            assertArrayEquals(prefix, Arrays.copyOf(model.predict(x).data(), prefix.length), 1e-6f);
        }
    }

    @Test
    void rejectsIncompatibleShapes() {
        assertThrows(NullPointerException.class, () -> new Mamba1(null));
        assertThrows(IllegalArgumentException.class, () -> new Mamba1(4).inferOutputShapes(List.of(Shape.of(0, 8))));
        assertThrows(IllegalArgumentException.class, () -> new Mamba3(8, 2, Integer.MAX_VALUE).build(List.of(Shape.of(3, 8))));
        assertThrows(IllegalArgumentException.class, () -> new Mamba1(Integer.MAX_VALUE).build(List.of(Shape.of(3, 8))));
        assertThrows(IllegalArgumentException.class, () -> new Mamba1(4).inferOutputShapes(List.of(Shape.of(4))));
        assertThrows(IllegalArgumentException.class, () -> new Mamba2(4, 3).inferOutputShapes(List.of(Shape.of(4, 4))));
        assertThrows(IllegalArgumentException.class, () -> new Mamba3(2, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> new Mamba3(8, 2, 0));
        assertThrows(IllegalArgumentException.class, () -> new Mamba1(4).forward(null, Tensors.ones(3, 4)));
    }
}
