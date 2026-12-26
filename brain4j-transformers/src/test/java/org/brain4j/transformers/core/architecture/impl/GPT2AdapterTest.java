package org.brain4j.transformers.core.architecture.impl;

import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.brain4j.core.model.Model;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Exercises the tied GPT-2 vocabulary projection without downloading a checkpoint.
 */
class GPT2AdapterTest {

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
