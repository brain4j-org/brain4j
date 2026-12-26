package org.brain4j.transformers.core.architecture.impl;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import org.brain4j.core.Brain4J;
import org.brain4j.core.model.Model;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.GELU;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exercises the tied GPT-2 vocabulary projection without downloading a checkpoint.
 */
class GPT2AdapterTest {

    @Test
    void cachedLogitsMatchFullPredictionsAcrossBatchesAndChunks() {
        Model model = buildDecoder();
        StatesCache cache = StatesCache.forDecoding(6);
        Tensor prefix = Tensors.matrix(2, 3, 0, 1, 2, 3, 4, 5);

        assertPrediction(model, cache, prefix, prefix);

        Tensor token = Tensors.matrix(2, 1, 6, 7);
        prefix = prefix.concat(token, 1);
        assertPrediction(model, cache, prefix, token);

        Tensor chunk = Tensors.matrix(2, 2, 4, 1, 2, 0);
        prefix = prefix.concat(chunk, 1);
        assertPrediction(model, cache, prefix, chunk);
        assertThrows(IllegalArgumentException.class, () -> cache.advance(1));
        assertPrediction(model, StatesCache.forDecoding(1), token, token);
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "BRAIN4J_TEST_GPU", matches = "true")
    void gpuMatchesFullCpuPredictionsAcrossPooledBufferLifetimes() {
        Device device = Brain4J.firstDevice().orElseThrow();

        try {
            Model cpu = buildDecoder();
            Model gpu = cpu.fork(device);
            Tensor batch = Tensors.matrix(2, 3, 0, 1, 2, 3, 4, 5);
            assertArrayEquals(cpu.predict(batch).data(), gpu.predict(batch).cpu().data(), 1e-4f);

            for (int pass = 0; pass < 2; pass++) {
                try (StatesCache cache = StatesCache.forDecoding(6)) {
                    Tensor prefix = Tensors.matrix(1, 3, 0, 1, 2);
                    assertGpuPrediction(cpu, gpu, cache, prefix, prefix);
                    Tensor token = Tensors.matrix(1, 1, 6);
                    prefix = prefix.concat(token, 1);
                    assertGpuPrediction(cpu, gpu, cache, prefix, token);
                    Tensor chunk = Tensors.matrix(1, 2, 4, 1);
                    assertGpuPrediction(cpu, gpu, cache, prefix.concat(chunk, 1), chunk);
                }
            }

            checkGpuAttentionTiles(device);
            checkGpuProjection(device);
            Tensor extremes = Tensors.vector(-32, -14.27f, 0, 14.27f, 32);
            assertArrayEquals(extremes.activate(new GELU()).data(), extremes.to(device).activate(new GELU()).cpu().data(), 1e-5f);
        } finally {
            device.closeResources();
            device.free();
        }
    }

    private void assertGpuPrediction(Model cpu, Model gpu, StatesCache cache, Tensor prefix, Tensor chunk) {
        Tensor expected = cpu.predict(prefix);
        Tensor actual = gpu.predict(cache, chunk)[0];
        assertInstanceOf(GpuTensor.class, actual);
        assertArrayEquals(expected.data(), actual.cpu().data(), 1e-4f);
        cache.advance(chunk.shapeAt(1));
    }

    private void checkGpuProjection(Device device) {
        Random random = new Random(12);
        Tensor weights = randomTensor(random, 67, 101);
        Tensor bias = randomTensor(random, 101);
        Tensor input = randomTensor(random, 1, 1, 67);
        Tensor prepared = new GPT2Adapter().prepareWeight("h.0.mlp.c_fc.weight", weights, device);
        assertTrue(assertInstanceOf(GpuTensor.class, prepared).isPersistent());
        device.createResources();
        Tensor vector = input.to(device);
        Tensor projected = vector.linear(prepared, bias.to(device));
        assertArrayEquals(input.matmul(weights).add(bias).data(), projected.cpu().data(), 1e-5f);
        assertArrayEquals(input.matmul(weights).data(), vector.matmul(prepared).cpu().data(), 1e-5f);

        Tensor x = randomTensor(random, 2, 5, 1, 9);
        Tensor y = randomTensor(random, 3, 7, 9);
        Tensor expected = x.transpose(1, 2).matmul(y.transpose());
        Tensor actual = x.to(device).transpose(1, 2).matmul(y.to(device).transpose());
        assertArrayEquals(expected.data(), actual.cpu().data(), 1e-5f);
    }

    private void checkGpuAttentionTiles(Device device) {
        Object layer = new Object();
        Random random = new Random(17);

        try (StatesCache cpu = StatesCache.forDecoding(130); StatesCache gpu = StatesCache.forDecoding(130)) {
            for (int rows : new int[] {64, 1, 65}) {
                device.createResources();
                Tensor qkv = randomTensor(random, 2, rows, 3 * 2 * 69);
                Tensor expected = cpu.attend(layer, qkv, 2);
                Tensor actual = gpu.attend(layer, qkv.to(device), 2);
                assertArrayEquals(expected.data(), actual.cpu().data(), 1e-5f);
                cpu.advance(rows);
                gpu.advance(rows);
                device.closeResources();
            }
        }
    }

    @Test
    void preparesOnlyProjectionWeightsAndKeepsTheirLogicalValues() {
        GPT2Adapter adapter = new GPT2Adapter();
        Tensor matrix = randomTensor(new Random(25), 16, 48);
        Tensor packed = adapter.prepareWeight("h.0.attn.c_attn.weight", matrix, null);

        assertEquals(DeviceUtils.isSimdAvailable(), packed.transposed());
        assertArrayEquals(matrix.data(), packed.copy().data());
        assertFalse(adapter.prepareWeight("wte.weight", matrix, null).transposed());
    }

    private void assertPrediction(Model model, StatesCache cache, Tensor prefix, Tensor chunk) {
        Tensor expected = model.predict(prefix);
        Tensor actual = model.predict(cache, chunk)[0];

        assertArrayEquals(expected.shape().dims(), actual.shape().dims());
        assertArrayEquals(expected.data(), actual.data(), 1e-5f);
        cache.advance(chunk.shapeAt(1));
        assertEquals(prefix.shapeAt(1), cache.position());
    }

    private Model buildDecoder() {
        GPT2Adapter adapter = new GPT2Adapter();
        JsonNode config = new ObjectMapper().createObjectNode()
            .put("n_layer", 2)
            .put("n_head", 4)
            .put("n_embd", 16)
            .put("n_ctx", 6)
            .put("vocab_size", 8);

        Random random = new Random(17);
        Map<String, Tensor> weights = new HashMap<>();
        weights.put("wte.weight", randomTensor(random, 8, 16));
        weights.put("wpe.weight", randomTensor(random, 6, 16));
        weights.put("ln_f.weight", Tensors.ones(16));
        weights.put("ln_f.bias", Tensors.zeros(16));

        for (int i = 0; i < 2; i++) {
            String prefix = "h." + i + ".";
            weights.put(prefix + "ln_1.weight", Tensors.ones(16));
            weights.put(prefix + "ln_1.bias", Tensors.zeros(16));
            weights.put(prefix + "ln_2.weight", Tensors.ones(16));
            weights.put(prefix + "ln_2.bias", Tensors.zeros(16));
            weights.put(prefix + "attn.c_attn.weight", randomTensor(random, 16, 48));
            weights.put(prefix + "attn.c_attn.bias", randomTensor(random, 48));
            weights.put(prefix + "attn.c_proj.weight", randomTensor(random, 16, 16));
            weights.put(prefix + "attn.c_proj.bias", randomTensor(random, 16));
            weights.put(prefix + "mlp.c_fc.weight", randomTensor(random, 16, 64));
            weights.put(prefix + "mlp.c_fc.bias", randomTensor(random, 64));
            weights.put(prefix + "mlp.c_proj.weight", randomTensor(random, 64, 16));
            weights.put(prefix + "mlp.c_proj.bias", randomTensor(random, 16));
        }

        weights.replaceAll((name, tensor) -> adapter.prepareWeight(name, tensor, null));
        return adapter.buildModel(config, weights);
    }

    private Tensor randomTensor(Random random, int... shape) {
        Tensor tensor = Tensors.zeros(shape);

        for (int i = 0; i < tensor.elements(); i++) {
            tensor.data()[i] = random.nextFloat() * 0.4f - 0.2f;
        }

        return tensor;
    }

    @Test
    void projectsOneTokenOntoTheVocabulary() {
        Model model = buildModel();
        Tensor logits = model.predict(Tensors.create(new int[]{1, 1}, 0));

        assertArrayEquals(new int[]{1, 5}, logits.shape().dims());
        assertArrayEquals(new float[]{2, -2, 0, 4, -4}, logits.data(), 1e-4f);
        assertFalse(model.layers().getFirst().parameters().containsKey("bias"));
    }

    @Test
    void selectsTheLastTokenOfEachSequenceOnlyDuringInference() {
        Model model = buildModel();
        Tensor tokens = Tensors.create(new int[]{2, 2}, 0, 1, 1, 0);
        Tensor logits = model.predict(tokens);
        Tensor training = model.predict(StatesCache.withTraining(), tokens)[0];

        assertArrayEquals(new int[]{2, 5}, logits.shape().dims());
        assertArrayEquals(new float[]{-2, 2, 0, -4, 4, 2, -2, 0, 4, -4}, logits.data(), 1e-4f);
        assertArrayEquals(new int[]{2, 2, 5}, training.shape().dims());
    }

    private Model buildModel() {
        JsonNode config = new ObjectMapper().createObjectNode()
            .put("n_layer", 0)
            .put("n_head", 1)
            .put("n_embd", 2)
            .put("n_ctx", 2)
            .put("vocab_size", 5);

        Map<String, Tensor> weights = Map.of(
            "wte.weight", Tensors.create(new int[]{5, 2}, 1, -1, -1, 1, 0, 0, 2, -2, -2, 2),
            "wpe.weight", Tensors.zeros(2, 2),
            "ln_f.weight", Tensors.ones(2),
            "ln_f.bias", Tensors.zeros(2)
        );

        return new GPT2Adapter().buildModel(config, weights);
    }
}
