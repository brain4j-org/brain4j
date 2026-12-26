package org.brain4j.transformers.core.model;

import java.util.Random;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks token selection for greedy decoding and top-k sampling.
 */
class LanguageModelTest {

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
