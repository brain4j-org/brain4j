package org.brain4j.transformers.core.model;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.SafeTensors;
import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.transformers.api.ModelFile;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks token selection for greedy decoding and top-k sampling.
 */
class LanguageModelTest {

    @Test
    void chatUsesAbsolutePositionsAndStartsFreshForEachPrompt(@TempDir Path directory) throws IOException {
        Files.writeString(directory.resolve("config.json"), """
            {"model_type":"gpt2","n_layer":0,"n_head":1,"n_embd":2,"n_ctx":4,
             "vocab_size":3,"bos_token_id":2,"eos_token_id":2}
            """);
        Files.writeString(directory.resolve("tokenizer.json"), """
            {"model":{"vocab":{"x":0,"y":1,"z":2}}}
            """);
        Files.write(directory.resolve("model.safetensors"), SafeTensors.create(Map.of(
            "wte.weight", Tensors.matrix(3, 2, 1, -1, -1, 1, 0, 0),
            "wpe.weight", Tensors.matrix(4, 2, 0, 0, -2, 2, 2, -2, -2, 2),
            "ln_f.weight", Tensors.ones(2),
            "ln_f.bias", Tensors.zeros(2)
        )));
        List<ModelFile> files = new ArrayList<>();

        for (String name : List.of("config.json", "model.safetensors", "tokenizer.json")) {
            Path file = directory.resolve(name);
            files.add(new ModelFile(name, file, Files.size(file), name.substring(name.lastIndexOf('.') + 1)));
        }

        LanguageModel model = new LanguageModel("test-gpt2", null, files, Map.of()).compile();
        SamplingConfig config = SamplingConfig.builder().maxLength(4).setTemperature(0).build();
        List<String> tokens = new ArrayList<>();

        assertEquals("xxyxy", model.chat("x", config, tokens::add));
        assertEquals(List.of("x", "y", "x", "y"), tokens);
        assertEquals("yyyxy", model.chat("y", config));
    }

    @Test
    void zeroTemperatureSelectsTheHighestLogitWithoutConsumingRandomness() {
        Random random = new Random(42);
        SamplingConfig config = SamplingConfig.builder()
            .setRandom(random)
            .setTemperature(0.0)
            .build();
        Tensor logits = Tensors.vector(-5, -2, -3);

        assertEquals(1, LanguageModel.selectToken(logits, config));
        assertEquals(new Random(42).nextLong(), random.nextLong());
    }

    @Test
    void positiveTemperatureStillSamplesFromTopK() {
        SamplingConfig config = SamplingConfig.builder()
            .setRandom(new Random(42))
            .setTopK(2)
            .setTemperature(0.8)
            .build();
        Tensor logits = Tensors.vector(-5, -2, -3);

        assertEquals(2, LanguageModel.selectToken(logits, config));
    }
}
